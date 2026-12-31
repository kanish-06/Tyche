"""GPU marker tests for multi-block chunking and the 10M-path run."""

from __future__ import annotations

import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.memory import BLOCK_SIZE, MAX_BLOCKS_PER_CHUNK  # noqa: E402
from engine.run import _run_prepared, simulate  # noqa: E402
from engine.types import MarketModel, SimConfig  # noqa: E402

pytestmark = pytest.mark.gpu


def _market(*, n_assets: int = 2) -> MarketModel:
    if n_assets == 2:
        return MarketModel(
            tickers=("A0", "A1"),
            weights=np.array([0.6, 0.4], dtype=np.float64),
            mu=np.array([0.07, 0.04], dtype=np.float64),
            sigma=np.array([0.2, 0.15], dtype=np.float64),
            corr=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64),
        )
    assert n_assets == 4
    return MarketModel(
        tickers=("AAPL", "MSFT", "TLT", "GLD"),
        weights=np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float64),
        mu=np.array([0.09, 0.08, 0.04, 0.03], dtype=np.float64),
        sigma=np.array([0.25, 0.22, 0.12, 0.15], dtype=np.float64),
        corr=np.array(
            [
                [1.0, 0.55, 0.05, 0.10],
                [0.55, 1.0, 0.10, 0.05],
                [0.05, 0.10, 1.0, 0.25],
                [0.10, 0.05, 0.25, 1.0],
            ],
            dtype=np.float64,
        ),
    )


def test_gpu_chunk_size_invariance_for_1_4_and_16_blocks() -> None:
    config = SimConfig(
        n_paths=5 * BLOCK_SIZE + 123,
        n_steps=2,
        dtype="float32",
        device="gpu",
        seed=2025,
    )
    market = _market(n_assets=2)

    outputs = [_run_prepared(config, market, blocks_per_chunk=blocks) for blocks in (1, 4, 16)]

    assert [output.chunk_size for output in outputs] == [
        BLOCK_SIZE,
        4 * BLOCK_SIZE,
        16 * BLOCK_SIZE,
    ]
    baseline = cp.asnumpy(outputs[0].terminal_value)
    baseline_pnl = np.asarray(outputs[0].pnl, dtype=np.float64)
    baseline_dd = cp.asnumpy(outputs[0].max_drawdown)
    for output in outputs[1:]:
        np.testing.assert_allclose(
            cp.asnumpy(output.terminal_value),
            baseline,
            rtol=1e-6,
            atol=0.0,
        )
        np.testing.assert_allclose(
            cp.asnumpy(output.max_drawdown),
            baseline_dd,
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            output.pnl,
            baseline_pnl,
            rtol=1e-6,
            atol=1e-8,
        )


def test_gpu_first_100k_paths_of_200k_match_standalone_100k() -> None:
    market = _market(n_assets=2)
    full_config = SimConfig(
        n_paths=200_000,
        n_steps=4,
        dtype="float64",
        device="gpu",
        seed=99,
    )
    prefix_config = SimConfig(
        n_paths=100_000,
        n_steps=4,
        dtype="float64",
        device="gpu",
        seed=99,
    )

    full = _run_prepared(full_config, market)
    prefix = _run_prepared(prefix_config, market)

    np.testing.assert_array_equal(
        cp.asnumpy(full.terminal_value)[:100_000],
        cp.asnumpy(prefix.terminal_value),
    )
    np.testing.assert_array_equal(full.pnl[:100_000], prefix.pnl)


def test_gpu_10m_252x4_float32_completes_and_records_peak_vram(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = SimConfig(
        n_paths=10_000_000,
        n_steps=252,
        initial_value=100_000.0,
        dtype="float32",
        device="gpu",
        seed=42,
    )
    market = _market(n_assets=4)

    result = simulate(config, market)
    telemetry = result.telemetry

    assert telemetry.device == "gpu"
    assert telemetry.device_name
    assert telemetry.chunk_size > 0
    assert telemetry.chunk_size % BLOCK_SIZE == 0
    assert telemetry.chunk_size <= MAX_BLOCKS_PER_CHUNK * BLOCK_SIZE
    assert telemetry.n_chunks == math.ceil(config.n_paths / telemetry.chunk_size)
    assert telemetry.elapsed_ms > 0.0
    assert telemetry.paths_per_sec > 0.0
    assert telemetry.peak_vram_mb > 0.0
    total_vram_mb = float(cp.cuda.Device().mem_info[1]) / (1024.0 * 1024.0)
    assert telemetry.peak_vram_mb < total_vram_mb
    assert int(result.histogram.counts.sum()) == config.n_paths
    assert int(result.drawdown_histogram.counts.sum()) == config.n_paths
    assert result.metrics.cvar_95 >= result.metrics.var_95
    assert result.metrics.cvar_99 >= result.metrics.var_99

    with capsys.disabled():
        print(
            "\n[stage4 10M x 252 x 4 float32] "
            f"device={telemetry.device_name} "
            f"elapsed_ms={telemetry.elapsed_ms:.1f} "
            f"paths_per_sec={telemetry.paths_per_sec:,.0f} "
            f"peak_vram_mb={telemetry.peak_vram_mb:.1f} "
            f"chunk_size={telemetry.chunk_size} "
            f"n_chunks={telemetry.n_chunks}"
        )
