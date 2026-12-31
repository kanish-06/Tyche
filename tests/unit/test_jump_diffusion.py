"""Tests for the Merton jump-diffusion sampler with common arrivals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.correlation import cholesky
from engine.kernel import (
    GaussianReturnSampler,
    JumpDiffusionReturnSampler,
)
from engine.models import Distribution, JumpParams
from engine.noise import (
    BLOCK_SIZE,
    draw_jump_counts,
    draw_jump_sizes,
    draw_normals,
)
from engine.run import run_simulation, simulate
from engine.types import MarketModel, SimConfig

TRADING_DAYS = 252.0
MAX_LOG_RETURN = 5.0


def _market(
    *,
    mu: tuple[float, ...] = (0.07, 0.04, 0.02),
    sigma: tuple[float, ...] = (0.2, 0.15, 0.25),
    weights: tuple[float, ...] = (0.5, 0.3, 0.2),
    corr: list[list[float]] | None = None,
) -> MarketModel:
    n_assets = len(mu)
    if corr is None:
        if n_assets == 3:
            correlation = np.array(
                [
                    [1.0, 0.4, -0.2],
                    [0.4, 1.0, 0.3],
                    [-0.2, 0.3, 1.0],
                ],
                dtype=np.float64,
            )
        else:
            correlation = np.eye(n_assets, dtype=np.float64)
    else:
        correlation = np.array(corr, dtype=np.float64)
    return MarketModel(
        tickers=tuple(f"A{i}" for i in range(n_assets)),
        weights=np.array(weights, dtype=np.float64),
        mu=np.array(mu, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        corr=correlation,
    )


def _jump_config(
    *,
    lam: float = 0.5,
    mu_j: float = -0.10,
    sigma_j: float = 0.08,
    n_paths: int = 1024,
    n_steps: int = 1,
    dtype: str = "float64",
    seed: int = 42,
) -> SimConfig:
    return SimConfig(
        n_paths=n_paths,
        n_steps=n_steps,
        dtype=dtype,
        device="cpu",
        seed=seed,
        distribution=Distribution(
            kind="jump",
            jump=JumpParams(lam=lam, mu_j=mu_j, sigma_j=sigma_j),
        ),
    )


def _sample_skew(values: np.ndarray) -> float:
    centered = values - float(np.mean(values))
    variance = float(np.mean(centered**2))
    return float(np.mean(centered**3) / variance**1.5)


def test_jump_with_zero_lambda_equals_gaussian_exactly_with_shared_noise() -> None:
    market = _market()
    batch_size = 1024
    n_steps = 4
    jump_config = _jump_config(lam=0.0, n_paths=batch_size, n_steps=n_steps, seed=314)
    gaussian_config = SimConfig(
        n_paths=batch_size,
        n_steps=n_steps,
        dtype="float64",
        device="cpu",
        seed=jump_config.seed,
    )

    gaussian = GaussianReturnSampler(
        np,
        gaussian_config,
        market,
        block_id=0,
        batch_size=batch_size,
    )
    jump = JumpDiffusionReturnSampler(
        np,
        jump_config,
        market,
        block_id=0,
        batch_size=batch_size,
    )

    for step in range(n_steps):
        gaussian_returns = gaussian.log_returns(step)
        jump_returns = jump.log_returns(step)
        assert jump_returns.dtype == gaussian_returns.dtype
        np.testing.assert_array_equal(jump_returns, gaussian_returns)

    gaussian_output = run_simulation(gaussian_config, market)
    jump_output = run_simulation(jump_config, market)
    np.testing.assert_array_equal(jump_output.terminal_value, gaussian_output.terminal_value)
    np.testing.assert_array_equal(jump_output.max_drawdown, gaussian_output.max_drawdown)
    assert jump.clipped_returns == 0


def test_jump_defaults_produce_negative_skew_in_one_day_log_returns() -> None:
    market = _market()
    config = _jump_config(n_paths=BLOCK_SIZE, n_steps=1, seed=123)
    blocks = 4
    returns = np.concatenate(
        [
            JumpDiffusionReturnSampler(
                np,
                config,
                market,
                block_id=block_id,
                batch_size=BLOCK_SIZE,
            ).log_returns(0)
            for block_id in range(blocks)
        ],
        axis=0,
    )

    assert returns.shape == (blocks * BLOCK_SIZE, market.n_assets)
    for asset in range(market.n_assets):
        skew = _sample_skew(returns[:, asset])
        assert math.isfinite(skew)
        assert skew < 0.0


def test_common_arrival_counts_are_shared_across_assets() -> None:
    market = _market(
        mu=(0.0, 0.0, 0.0),
        sigma=(0.0, 0.0, 0.0),
        weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        corr=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    config = _jump_config(
        lam=0.5,
        mu_j=-0.10,
        sigma_j=0.0,
        n_paths=BLOCK_SIZE,
        n_steps=2,
        seed=21,
    )
    sampler = JumpDiffusionReturnSampler(
        np,
        config,
        market,
        block_id=0,
        batch_size=BLOCK_SIZE,
    )
    drift = -0.5 * (math.exp(-0.10) - 1.0) / TRADING_DAYS
    saw_jump = False
    for step in range(2):
        returns = sampler.log_returns(step)
        np.testing.assert_array_equal(returns, np.broadcast_to(returns[:, :1], returns.shape))
        if np.any(returns[:, 0] != drift):
            saw_jump = True
    assert saw_jump


def test_jump_formula_uses_common_counts_and_per_asset_sizes() -> None:
    market = _market()
    batch_size = 1024
    config = _jump_config(n_paths=batch_size, n_steps=1, seed=271)
    jump = config.distribution.jump
    dt = 1.0 / TRADING_DAYS
    kappa = math.exp(jump.mu_j + 0.5 * jump.sigma_j**2) - 1.0

    sampler = JumpDiffusionReturnSampler(
        np,
        config,
        market,
        block_id=0,
        batch_size=batch_size,
    )
    actual = sampler.log_returns(0)

    normals = draw_normals(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        n_assets=market.n_assets,
        dtype=config.dtype,
    )
    counts = draw_jump_counts(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        lam=jump.lam * dt,
    )
    eta = draw_jump_sizes(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        n_assets=market.n_assets,
        dtype=config.dtype,
    )
    factor_t = cholesky(market.corr).T
    correlated = normals @ factor_t
    drift = (market.mu - 0.5 * market.sigma**2 - jump.lam * kappa) * dt
    vol = market.sigma * np.sqrt(dt)
    expected = (
        drift
        + vol * correlated
        + counts[:, None] * jump.mu_j
        + np.sqrt(counts)[:, None] * jump.sigma_j * eta
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_jump_sizes_are_independent_across_assets() -> None:
    market = _market(
        mu=(0.0, 0.0, 0.0),
        sigma=(0.0, 0.0, 0.0),
        weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        corr=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    lam = 0.5
    sigma_j = 0.08
    dt = 1.0 / TRADING_DAYS
    config = _jump_config(
        lam=lam,
        mu_j=0.0,
        sigma_j=sigma_j,
        n_paths=BLOCK_SIZE,
        n_steps=1,
        seed=77,
    )
    drift = -lam * (math.exp(0.5 * sigma_j**2) - 1.0) * dt
    recovered: list[np.ndarray] = []
    for block_id in range(4):
        sampler = JumpDiffusionReturnSampler(
            np,
            config,
            market,
            block_id=block_id,
            batch_size=BLOCK_SIZE,
        )
        returns = sampler.log_returns(0)
        counts = draw_jump_counts(
            np,
            seed=config.seed,
            block_id=block_id,
            n_paths=BLOCK_SIZE,
            lam=lam * dt,
        )
        eta = draw_jump_sizes(
            np,
            seed=config.seed,
            block_id=block_id,
            n_paths=BLOCK_SIZE,
            n_assets=market.n_assets,
            dtype=config.dtype,
        )
        expected = drift + np.sqrt(counts)[:, None] * sigma_j * eta
        np.testing.assert_allclose(returns, expected, rtol=1e-12, atol=1e-12)
        jumped = counts > 0
        recovered.append((returns[jumped] - drift) / (np.sqrt(counts[jumped])[:, None] * sigma_j))

    etas = np.concatenate(recovered, axis=0)
    assert etas.shape[0] > 100
    correlations = np.corrcoef(etas, rowvar=False)
    off_diagonal = correlations[~np.eye(correlations.shape[0], dtype=bool)]
    assert np.all(np.abs(off_diagonal) < 0.2)
    assert not np.allclose(etas[:, 0], etas[:, 1])


def test_jump_log_return_clipping_and_clip_count_match_telemetry() -> None:
    sigma = 30.0
    market = _market(
        mu=(0.5 * sigma**2, 0.5 * sigma**2),
        sigma=(sigma, sigma),
        weights=(0.5, 0.5),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    batch_size = 4096
    config = _jump_config(n_paths=batch_size, n_steps=1, seed=17)
    jump = config.distribution.jump
    dt = 1.0 / TRADING_DAYS
    kappa = math.exp(jump.mu_j + 0.5 * jump.sigma_j**2) - 1.0

    sampler = JumpDiffusionReturnSampler(
        np,
        config,
        market,
        block_id=0,
        batch_size=batch_size,
    )
    returns = sampler.log_returns(0)

    normals = draw_normals(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        n_assets=market.n_assets,
        dtype=config.dtype,
    )
    counts = draw_jump_counts(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        lam=jump.lam * dt,
    )
    eta = draw_jump_sizes(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        n_assets=market.n_assets,
        dtype=config.dtype,
    )
    correlated = normals @ cholesky(market.corr).T
    drift = (market.mu - 0.5 * market.sigma**2 - jump.lam * kappa) * dt
    vol = market.sigma * np.sqrt(dt)
    unclipped = (
        drift
        + vol * correlated
        + counts[:, None] * jump.mu_j
        + np.sqrt(counts)[:, None] * jump.sigma_j * eta
    )
    expected = np.clip(unclipped, -MAX_LOG_RETURN, MAX_LOG_RETURN)
    expected_count = int(
        np.count_nonzero((unclipped < -MAX_LOG_RETURN) | (unclipped > MAX_LOG_RETURN))
    )

    assert np.all(returns >= -MAX_LOG_RETURN)
    assert np.all(returns <= MAX_LOG_RETURN)
    assert sampler.clipped_returns > 0
    assert sampler.clipped_returns == expected_count
    np.testing.assert_allclose(returns, expected, rtol=1e-12, atol=1e-12)

    result = simulate(config, market)
    assert result.metrics.mean_terminal is not None
    assert result.telemetry.clipped_returns == expected_count
    assert result.telemetry.clipped_returns == sampler.clipped_returns


def test_jump_simulation_is_deterministic_and_computes_mean_terminal() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    config = _jump_config(n_paths=1024, n_steps=5, seed=7)
    first = run_simulation(config, market)
    second = run_simulation(config, market)

    assert first.terminal_value.shape == (1024,)
    assert first.max_drawdown.shape == (1024,)
    assert first.min_value_ratio.shape == (1024,)
    assert first.pnl.shape == (1024, 2)
    assert np.all(np.isfinite(first.terminal_value))
    assert np.all(first.terminal_value > 0.0)
    np.testing.assert_array_equal(first.terminal_value, second.terminal_value)
    np.testing.assert_array_equal(first.max_drawdown, second.max_drawdown)
    np.testing.assert_array_equal(first.min_value_ratio, second.min_value_ratio)
    assert first.clipped_returns == second.clipped_returns

    result = simulate(config, market)
    assert result.metrics.mean_terminal is not None
    assert math.isfinite(result.metrics.mean_terminal)
    assert result.telemetry.clipped_returns == first.clipped_returns
    assert int(result.histogram.counts.sum()) == config.n_paths


def test_jump_sampler_validation() -> None:
    market = _market()
    gaussian_config = SimConfig(n_paths=64, n_steps=2, dtype="float64", device="cpu")
    with pytest.raises(ValueError, match="jump"):
        JumpDiffusionReturnSampler(np, gaussian_config, market, batch_size=64)

    jump_config = _jump_config(n_paths=64, n_steps=2)
    with pytest.raises(ValueError, match="batch_size"):
        JumpDiffusionReturnSampler(np, jump_config, market, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        JumpDiffusionReturnSampler(np, jump_config, market, batch_size=BLOCK_SIZE + 1)
