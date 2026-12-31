"""Tests for the variance-matched Student-t return sampler and engine wiring."""

from __future__ import annotations

import numpy as np
import pytest

from engine.kernel import (
    GaussianReturnSampler,
    StudentTReturnSampler,
)
from engine.models import Distribution
from engine.noise import BLOCK_SIZE, draw_chi_square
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


def _student_t_config(
    *,
    df: float,
    tail_mixing: str = "path",
    n_paths: int = 1024,
    n_steps: int = 4,
    dtype: str = "float64",
    seed: int = 42,
) -> SimConfig:
    return SimConfig(
        n_paths=n_paths,
        n_steps=n_steps,
        dtype=dtype,
        device="cpu",
        seed=seed,
        distribution=Distribution(kind="student_t", df=df, tail_mixing=tail_mixing),
    )


def test_student_t_df8_log_return_covariance_matches_target_within_3_percent() -> None:
    market = _market()
    config = _student_t_config(df=8.0, n_steps=1, seed=123)
    blocks = 8
    returns = np.concatenate(
        [
            StudentTReturnSampler(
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
    sample_cov = np.cov(returns, rowvar=False, ddof=1)
    dt = 1.0 / TRADING_DAYS
    target_cov = market.cov * dt
    np.testing.assert_allclose(sample_cov, target_cov, rtol=0.03, atol=0.0)


def test_student_t_df4_one_day_cvar99_exceeds_gaussian() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    student_config = _student_t_config(df=4.0, n_paths=100_000, n_steps=1, seed=42)
    gaussian_config = SimConfig(
        n_paths=100_000,
        n_steps=1,
        dtype="float64",
        device="cpu",
        seed=42,
    )

    student = simulate(student_config, market)
    gaussian = simulate(gaussian_config, market)

    assert student.metrics.cvar_99 > gaussian.metrics.cvar_99


def test_student_t_df100_closely_matches_gaussian() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    student_config = _student_t_config(df=100.0, n_paths=131_072, n_steps=1, seed=2024)
    gaussian_config = SimConfig(
        n_paths=131_072,
        n_steps=1,
        dtype="float64",
        device="cpu",
        seed=2024,
    )

    student = simulate(student_config, market)
    gaussian = simulate(gaussian_config, market)

    for field in ("p10", "p50", "p90"):
        student_value = float(getattr(student.metrics, field))
        gaussian_value = float(getattr(gaussian.metrics, field))
        assert abs(student_value / gaussian_value - 1.0) < 0.05
    for field in ("var_95", "var_99", "cvar_95", "cvar_99"):
        student_value = float(getattr(student.metrics, field))
        gaussian_value = float(getattr(gaussian.metrics, field))
        assert gaussian_value > 0.0
        assert abs(student_value / gaussian_value - 1.0) < 0.10


def test_tail_mixing_modes_share_chi_square_factor_correctly_across_assets_and_steps() -> None:
    market = _market()
    batch_size = 256
    n_steps = 4
    base_config = _student_t_config(df=8.0, n_steps=n_steps, seed=314)
    path_config = SimConfig(
        n_paths=base_config.n_paths,
        n_steps=base_config.n_steps,
        dtype=base_config.dtype,
        device="cpu",
        seed=base_config.seed,
        distribution=Distribution(kind="student_t", df=8.0, tail_mixing="path"),
    )
    daily_config = SimConfig(
        n_paths=base_config.n_paths,
        n_steps=base_config.n_steps,
        dtype=base_config.dtype,
        device="cpu",
        seed=base_config.seed,
        distribution=Distribution(kind="student_t", df=8.0, tail_mixing="daily"),
    )
    gaussian = GaussianReturnSampler(np, base_config, market, batch_size=batch_size)
    path_sampler = StudentTReturnSampler(np, path_config, market, batch_size=batch_size)
    daily_sampler = StudentTReturnSampler(np, daily_config, market, batch_size=batch_size)

    drift = (market.mu - 0.5 * market.sigma**2) / TRADING_DAYS
    path_scales: list[np.ndarray] = []
    daily_scales: list[np.ndarray] = []
    for step in range(n_steps):
        gaussian_returns = gaussian.log_returns(step)
        path_returns = path_sampler.log_returns(step)
        daily_returns = daily_sampler.log_returns(step)
        if step == 0:
            np.testing.assert_array_equal(path_returns, daily_returns)

        gauss_centered = gaussian_returns - drift
        path_centered = path_returns - drift
        daily_centered = daily_returns - drift
        valid = np.all(np.abs(gauss_centered) > 1e-8, axis=1)
        assert int(valid.sum()) > 0

        path_ratio = path_centered[valid] / gauss_centered[valid]
        daily_ratio = daily_centered[valid] / gauss_centered[valid]
        np.testing.assert_allclose(
            path_ratio,
            np.broadcast_to(path_ratio[:, :1], path_ratio.shape),
            rtol=1e-9,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            daily_ratio,
            np.broadcast_to(daily_ratio[:, :1], daily_ratio.shape),
            rtol=1e-9,
            atol=1e-12,
        )
        path_scales.append(path_ratio[:, 0])
        daily_scales.append(daily_ratio[:, 0])

    for step in range(1, n_steps):
        np.testing.assert_allclose(path_scales[step], path_scales[0], rtol=1e-9, atol=1e-12)
    assert not np.allclose(daily_scales[1], daily_scales[0], rtol=1e-6, atol=1e-9)


def test_both_tail_mixing_modes_run_and_differ_over_multi_step_horizon() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    path_config = _student_t_config(
        df=5.0,
        tail_mixing="path",
        n_paths=65_536,
        n_steps=20,
        seed=99,
    )
    daily_config = _student_t_config(
        df=5.0,
        tail_mixing="daily",
        n_paths=65_536,
        n_steps=20,
        seed=99,
    )

    path_result = simulate(path_config, market)
    daily_result = simulate(daily_config, market)

    assert path_result.metrics.mean_terminal is None
    assert daily_result.metrics.mean_terminal is None
    assert np.isfinite(path_result.metrics.cvar_99)
    assert np.isfinite(daily_result.metrics.cvar_99)
    assert path_result.metrics.cvar_99 > daily_result.metrics.cvar_99
    assert path_result.telemetry.clipped_returns >= 0
    assert daily_result.telemetry.clipped_returns >= 0


@pytest.mark.parametrize("tail_mixing", ["path", "daily"])
def test_log_return_clipping_is_applied_and_counted(tail_mixing: str) -> None:
    sigma = 30.0
    market = _market(
        mu=(0.5 * sigma**2, 0.5 * sigma**2),
        sigma=(sigma, sigma),
        weights=(0.5, 0.5),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    batch_size = 1024
    config = _student_t_config(
        df=8.0,
        tail_mixing=tail_mixing,
        n_paths=batch_size,
        n_steps=1,
        seed=17,
    )
    sampler = StudentTReturnSampler(np, config, market, block_id=0, batch_size=batch_size)
    returns = sampler.log_returns(0)

    assert np.all(returns >= -MAX_LOG_RETURN)
    assert np.all(returns <= MAX_LOG_RETURN)
    assert sampler.clipped_returns > 0

    gaussian = GaussianReturnSampler(np, config, market, block_id=0, batch_size=batch_size)
    gauss_returns = gaussian.log_returns(0)
    w = draw_chi_square(
        np,
        seed=config.seed,
        block_id=0,
        n_paths=batch_size,
        df=config.distribution.df,
        dtype=config.dtype,
    )
    scale = np.sqrt((config.distribution.df - 2.0) / w)
    unclipped = gauss_returns * scale[:, None]
    expected = np.clip(unclipped, -MAX_LOG_RETURN, MAX_LOG_RETURN)
    expected_count = int(
        np.count_nonzero((unclipped < -MAX_LOG_RETURN) | (unclipped > MAX_LOG_RETURN))
    )

    np.testing.assert_allclose(returns, expected, rtol=1e-12, atol=1e-12)
    assert sampler.clipped_returns == expected_count

    result = simulate(config, market)
    assert result.telemetry.clipped_returns > 0
    if tail_mixing == "path" and config.n_steps == 1:
        assert result.telemetry.clipped_returns == sampler.clipped_returns


def test_student_t_mean_terminal_is_none_and_gaussian_is_not() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    student = simulate(_student_t_config(df=8.0, n_paths=2048, n_steps=4), market)
    gaussian = simulate(
        SimConfig(n_paths=2048, n_steps=4, dtype="float64", device="cpu", seed=42),
        market,
    )

    assert student.metrics.mean_terminal is None
    assert gaussian.metrics.mean_terminal is not None


def test_student_t_run_simulation_finite_shapes_and_deterministic() -> None:
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )
    config = _student_t_config(df=8.0, tail_mixing="daily", n_paths=512, n_steps=5, seed=7)
    first = run_simulation(config, market)
    second = run_simulation(config, market)

    assert first.terminal_value.shape == (512,)
    assert first.max_drawdown.shape == (512,)
    assert first.min_value_ratio.shape == (512,)
    assert first.pnl.shape == (512, 2)
    assert np.all(np.isfinite(first.terminal_value))
    assert np.all(first.terminal_value > 0.0)
    np.testing.assert_array_equal(first.terminal_value, second.terminal_value)
    np.testing.assert_array_equal(first.max_drawdown, second.max_drawdown)
    np.testing.assert_array_equal(first.min_value_ratio, second.min_value_ratio)
    assert first.clipped_returns == second.clipped_returns


def test_student_t_sampler_validation_and_jump_not_implemented() -> None:
    market = _market()
    gaussian_config = SimConfig(n_paths=64, n_steps=2, dtype="float64", device="cpu")
    with pytest.raises(ValueError, match="student_t"):
        StudentTReturnSampler(np, gaussian_config, market, batch_size=64)
    student_config = _student_t_config(df=8.0, n_paths=64, n_steps=2)
    with pytest.raises(ValueError, match="batch_size"):
        StudentTReturnSampler(np, student_config, market, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        StudentTReturnSampler(np, student_config, market, batch_size=BLOCK_SIZE + 1)

    jump_config = SimConfig(
        n_paths=64,
        n_steps=2,
        dtype="float64",
        device="cpu",
        distribution=Distribution(kind="jump"),
    )
    with pytest.raises(NotImplementedError, match="jump"):
        run_simulation(jump_config, market)
