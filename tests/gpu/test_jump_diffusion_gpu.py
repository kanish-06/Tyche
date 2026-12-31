"""GPU marker tests for the Merton jump-diffusion sampler."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.kernel import (  # noqa: E402
    GaussianReturnSampler,
    JumpDiffusionReturnSampler,
)
from engine.models import Distribution, JumpParams  # noqa: E402
from engine.noise import BLOCK_SIZE  # noqa: E402
from engine.run import simulate  # noqa: E402
from engine.types import MarketModel, SimConfig, SimResult  # noqa: E402

pytestmark = pytest.mark.gpu


def _market(
    *,
    sigma: tuple[float, ...] = (0.2, 0.15, 0.14),
    mu: tuple[float, ...] = (0.07, 0.04, 0.03),
) -> MarketModel:
    return MarketModel(
        tickers=("A0", "A1", "A2"),
        weights=np.array([0.5, 0.3, 0.2], dtype=np.float64),
        mu=np.array(mu, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        corr=np.array(
            [
                [1.0, 0.4, -0.2],
                [0.4, 1.0, 0.3],
                [-0.2, 0.3, 1.0],
            ],
            dtype=np.float64,
        ),
    )


def _config(
    *,
    lam: float = 0.5,
    mu_j: float = -0.10,
    sigma_j: float = 0.08,
    n_paths: int = 4096,
    n_steps: int = 4,
    dtype: str = "float32",
    seed: int = 42,
) -> SimConfig:
    return SimConfig(
        n_paths=n_paths,
        n_steps=n_steps,
        dtype=dtype,
        device="gpu",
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


def test_gpu_jump_zero_lambda_equals_gaussian_exactly() -> None:
    market = _market()
    batch_size = 1024
    n_steps = 4
    jump_config = _config(lam=0.0, n_paths=batch_size, n_steps=n_steps, dtype="float64", seed=31)
    gaussian_config = SimConfig(
        n_paths=batch_size,
        n_steps=n_steps,
        dtype="float64",
        device="gpu",
        seed=jump_config.seed,
    )
    gaussian = GaussianReturnSampler(
        cp,
        gaussian_config,
        market,
        block_id=0,
        batch_size=batch_size,
    )
    jump = JumpDiffusionReturnSampler(
        cp,
        jump_config,
        market,
        block_id=0,
        batch_size=batch_size,
    )

    for step in range(n_steps):
        gaussian_returns = cp.asnumpy(gaussian.log_returns(step))
        jump_returns = cp.asnumpy(jump.log_returns(step))
        np.testing.assert_array_equal(jump_returns, gaussian_returns)
    assert jump.clipped_returns == 0


def test_gpu_jump_defaults_produce_negative_skew() -> None:
    market = _market()
    config = _config(n_paths=BLOCK_SIZE, n_steps=1, dtype="float64", seed=123)
    blocks = 4
    returns = np.concatenate(
        [
            cp.asnumpy(
                JumpDiffusionReturnSampler(
                    cp,
                    config,
                    market,
                    block_id=block_id,
                    batch_size=BLOCK_SIZE,
                ).log_returns(0)
            )
            for block_id in range(blocks)
        ],
        axis=0,
    )

    for asset in range(market.n_assets):
        skew = _sample_skew(returns[:, asset])
        assert np.isfinite(skew)
        assert skew < 0.0


def test_gpu_jump_counts_shared_across_assets() -> None:
    market = MarketModel(
        tickers=("A0", "A1", "A2"),
        weights=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
        mu=np.zeros(3, dtype=np.float64),
        sigma=np.zeros(3, dtype=np.float64),
        corr=np.eye(3, dtype=np.float64),
    )
    config = _config(
        lam=0.5,
        mu_j=-0.10,
        sigma_j=0.0,
        n_paths=4096,
        n_steps=1,
        dtype="float64",
        seed=21,
    )
    returns = cp.asnumpy(
        JumpDiffusionReturnSampler(
            cp,
            config,
            market,
            block_id=0,
            batch_size=4096,
        ).log_returns(0)
    )

    np.testing.assert_array_equal(returns, np.broadcast_to(returns[:, :1], returns.shape))
    assert np.any(returns[:, 0] != returns[0, 0])


def test_gpu_jump_simulation_is_deterministic_and_mean_terminal_is_computed() -> None:
    market = _market()
    config = _config(n_paths=2048, n_steps=4, seed=77)

    first = simulate(config, market)
    second = simulate(config, market)

    assert isinstance(first, SimResult)
    assert first.telemetry.device == "gpu"
    assert first.metrics.mean_terminal is not None
    assert np.isfinite(first.metrics.mean_terminal)
    assert first.telemetry.clipped_returns == second.telemetry.clipped_returns
    assert first.metrics == second.metrics
    assert int(first.histogram.counts.sum()) == config.n_paths
    assert first.metrics.cvar_99 >= first.metrics.var_99
    assert np.all(np.isfinite(np.asarray(first.fan.p50, dtype=np.float64)))


def test_gpu_jump_clipping_is_applied_and_counted() -> None:
    sigma = 30.0
    market = _market(
        sigma=(sigma, sigma, sigma),
        mu=(0.5 * sigma**2, 0.5 * sigma**2, 0.5 * sigma**2),
    )
    config = _config(
        n_paths=2048,
        n_steps=2,
        dtype="float64",
        seed=17,
    )

    result = simulate(config, market)

    assert result.metrics.mean_terminal is not None
    assert result.telemetry.clipped_returns > 0
    assert np.all(np.isfinite(np.asarray(result.fan.p50, dtype=np.float64)))
    assert int(result.histogram.counts.sum()) == config.n_paths
