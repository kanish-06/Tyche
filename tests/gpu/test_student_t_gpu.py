"""GPU marker tests for the variance-matched Student-t sampler."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.kernel import StudentTReturnSampler  # noqa: E402
from engine.models import Distribution  # noqa: E402
from engine.noise import BLOCK_SIZE  # noqa: E402
from engine.run import simulate  # noqa: E402
from engine.types import MarketModel, SimConfig, SimResult  # noqa: E402

pytestmark = pytest.mark.gpu

TRADING_DAYS = 252.0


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
    tail_mixing: str,
    df: float = 8.0,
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
        distribution=Distribution(kind="student_t", df=df, tail_mixing=tail_mixing),
    )


def test_gpu_student_t_df8_covariance_matches_target_within_3_percent() -> None:
    market = _market()
    config = _config(tail_mixing="path", n_steps=1, dtype="float64", seed=123)
    blocks = 4
    returns = cp.concatenate(
        [
            StudentTReturnSampler(
                cp,
                config,
                market,
                block_id=block_id,
                batch_size=BLOCK_SIZE,
            ).log_returns(0)
            for block_id in range(blocks)
        ],
        axis=0,
    )
    sample_cov = np.cov(cp.asnumpy(returns), rowvar=False, ddof=1)
    target_cov = market.cov * (1.0 / TRADING_DAYS)
    np.testing.assert_allclose(sample_cov, target_cov, rtol=0.03, atol=0.0)


@pytest.mark.parametrize("tail_mixing", ["path", "daily"])
def test_gpu_student_t_modes_run_deterministically_and_mean_is_none(
    tail_mixing: str,
) -> None:
    market = _market()
    config = _config(tail_mixing=tail_mixing, n_paths=2048, n_steps=4, seed=77)

    first = simulate(config, market)
    second = simulate(config, market)

    assert isinstance(first, SimResult)
    assert first.telemetry.device == "gpu"
    assert first.metrics.mean_terminal is None
    assert first.telemetry.clipped_returns >= 0
    assert int(first.histogram.counts.sum()) == config.n_paths
    assert np.all(np.isfinite(np.asarray(first.fan.p50, dtype=np.float64)))
    assert first.metrics.cvar_99 >= first.metrics.var_99
    assert first.metrics == second.metrics
    assert first.telemetry.clipped_returns == second.telemetry.clipped_returns


def test_gpu_student_t_clipping_applied_and_counted() -> None:
    sigma = 30.0
    market = _market(
        sigma=(sigma, sigma, sigma),
        mu=(0.5 * sigma**2, 0.5 * sigma**2, 0.5 * sigma**2),
    )
    config = _config(
        tail_mixing="daily",
        df=8.0,
        n_paths=2048,
        n_steps=2,
        dtype="float64",
        seed=17,
    )

    result = simulate(config, market)

    assert result.metrics.mean_terminal is None
    assert result.telemetry.clipped_returns > 0
    assert np.all(np.isfinite(np.asarray(result.fan.p50, dtype=np.float64)))
    assert int(result.histogram.counts.sum()) == config.n_paths
