"""GPU marker tests for engine.metrics and simulate metric aggregation."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.metrics import (  # noqa: E402
    compute_risk_metrics,
    drawdown_histogram,
    loss_histogram,
    summarize_fan,
    var_cvar,
)
from engine.run import simulate  # noqa: E402
from engine.types import MarketModel, SimConfig, SimResult  # noqa: E402

pytestmark = pytest.mark.gpu


def _market() -> MarketModel:
    return MarketModel(
        tickers=("A0", "A1"),
        weights=np.array([0.6, 0.4], dtype=np.float64),
        mu=np.array([0.07, 0.04], dtype=np.float64),
        sigma=np.array([0.2, 0.15], dtype=np.float64),
        corr=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64),
    )


def _sample_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2024)
    terminal = rng.lognormal(mean=0.05, sigma=0.25, size=20_000) * 100_000.0
    drawdown = rng.random(20_000)
    min_ratio = rng.uniform(0.3, 1.0, size=20_000)
    return terminal, drawdown, min_ratio


def test_gpu_metrics_match_cpu_on_identical_float64_arrays() -> None:
    terminal, drawdown, min_ratio = _sample_arrays()
    cpu = compute_risk_metrics(
        terminal,
        drawdown,
        min_ratio,
        initial_value=100_000.0,
        ruin_threshold=0.5,
    )
    gpu = compute_risk_metrics(
        cp.asarray(terminal),
        cp.asarray(drawdown),
        cp.asarray(min_ratio),
        initial_value=100_000.0,
        ruin_threshold=0.5,
        xp=cp,
    )
    for field in (
        "p10",
        "p50",
        "p90",
        "mean_terminal",
        "var_95",
        "var_99",
        "cvar_95",
        "cvar_99",
        "prob_loss",
        "prob_ruin",
        "mdd_p50",
        "mdd_p95",
        "mdd_p99",
    ):
        np.testing.assert_allclose(
            getattr(gpu, field),
            getattr(cpu, field),
            rtol=1e-12,
            atol=1e-12,
        )


def test_gpu_histograms_match_cpu() -> None:
    terminal, drawdown, _ = _sample_arrays()
    losses = 100_000.0 - terminal
    cpu_loss_hist = loss_histogram(losses)
    gpu_loss_hist = loss_histogram(cp.asarray(losses), xp=cp)
    np.testing.assert_allclose(gpu_loss_hist.edges, cpu_loss_hist.edges, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(gpu_loss_hist.counts, cpu_loss_hist.counts)
    assert int(gpu_loss_hist.counts.sum()) == terminal.size

    cpu_dd_hist = drawdown_histogram(drawdown)
    gpu_dd_hist = drawdown_histogram(cp.asarray(drawdown), xp=cp)
    np.testing.assert_allclose(gpu_dd_hist.edges, cpu_dd_hist.edges, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(gpu_dd_hist.counts, cpu_dd_hist.counts)
    assert int(gpu_dd_hist.counts.sum()) == drawdown.size


def test_gpu_float32_reductions_match_float64_reference() -> None:
    rng = np.random.default_rng(55)
    losses = rng.lognormal(mean=0.0, sigma=0.4, size=50_000).astype(np.float32) * np.float32(1000.0)
    cpu_var, cpu_cvar = var_cvar(losses.astype(np.float64), 0.99)
    gpu_var, gpu_cvar = var_cvar(cp.asarray(losses), 0.99, xp=cp)
    assert gpu_var == pytest.approx(cpu_var, rel=1e-12)
    assert gpu_cvar == pytest.approx(cpu_cvar, rel=1e-12)

    base = float(2**24)
    edge = np.ones(100_000, dtype=np.float32)
    edge[-1] = np.float32(base)
    gpu_edge_var, gpu_edge_cvar = var_cvar(cp.asarray(edge), 0.5, xp=cp)
    assert gpu_edge_var == pytest.approx(1.0)
    assert gpu_edge_cvar == pytest.approx((base + 49_999.0) / 50_000.0, rel=1e-12)


def test_gpu_fan_summary_matches_cpu() -> None:
    rng = np.random.default_rng(7)
    buffer = rng.lognormal(mean=0.0, sigma=0.2, size=(10, 1_000)) * 100.0
    cpu_fan = summarize_fan(np, buffer, initial_value=100.0, n_steps=10)
    gpu_fan = summarize_fan(cp, cp.asarray(buffer), initial_value=100.0, n_steps=10)
    assert gpu_fan.days == cpu_fan.days
    assert gpu_fan.paths_used == cpu_fan.paths_used
    np.testing.assert_allclose(gpu_fan.p5, cpu_fan.p5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gpu_fan.p50, cpu_fan.p50, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gpu_fan.p95, cpu_fan.p95, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gpu_fan.sample_paths, cpu_fan.sample_paths, rtol=1e-12, atol=1e-12)


def test_gpu_simulate_returns_full_sim_result() -> None:
    config = SimConfig(
        n_paths=4_096,
        n_steps=4,
        initial_value=100_000.0,
        dtype="float32",
        device="gpu",
        seed=42,
    )
    result = simulate(config, _market())

    assert isinstance(result, SimResult)
    assert result.telemetry.device == "gpu"
    assert result.metrics.cvar_95 >= result.metrics.var_95
    assert result.metrics.cvar_99 >= result.metrics.var_99
    assert int(result.histogram.counts.sum()) == config.n_paths
    assert int(result.drawdown_histogram.counts.sum()) == config.n_paths
    assert result.fan.paths_used == config.n_paths
    assert result.fan.days == [0, 1, 2, 3, 4]
    assert np.all(np.isfinite(np.asarray(result.fan.p50, dtype=np.float64)))
    assert len(result.fan.sample_paths) == 50
