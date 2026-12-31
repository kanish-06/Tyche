"""Tests for engine.metrics and analytical/convergence acceptance checks."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pytest

from engine.analytic import (
    gaussian_multi_asset_moments,
    gaussian_single_asset_var_cvar,
)
from engine.metrics import (
    HISTOGRAM_BINS,
    compute_risk_metrics,
    drawdown_histogram,
    loss_histogram,
    max_drawdown_percentiles,
    order_statistic_index,
    prob_loss,
    prob_ruin,
    summarize_fan,
    terminal_percentiles,
    var_cvar,
)
from engine.run import run_simulation, simulate
from engine.types import MarketModel, SimConfig, SimResult

V0 = 100_000.0
_NORMAL = NormalDist()


def _single_asset_market(mu: float = 0.07, sigma: float = 0.2) -> MarketModel:
    return MarketModel(
        tickers=("A",),
        weights=np.array([1.0], dtype=np.float64),
        mu=np.array([mu], dtype=np.float64),
        sigma=np.array([sigma], dtype=np.float64),
        corr=np.eye(1, dtype=np.float64),
    )


def _four_asset_market() -> MarketModel:
    return MarketModel(
        tickers=("A", "B", "C", "D"),
        weights=np.array([0.3, 0.3, 0.2, 0.2], dtype=np.float64),
        mu=np.array([0.07, 0.05, 0.03, 0.04], dtype=np.float64),
        sigma=np.array([0.2, 0.15, 0.25, 0.1], dtype=np.float64),
        corr=np.array(
            [
                [1.0, 0.3, 0.1, 0.2],
                [0.3, 1.0, 0.2, 0.15],
                [0.1, 0.2, 1.0, 0.25],
                [0.2, 0.15, 0.25, 1.0],
            ],
            dtype=np.float64,
        ),
    )


def test_order_statistic_index_formula_and_edges() -> None:
    assert order_statistic_index(1, 0.95) == 1
    assert order_statistic_index(20, 0.95) == 1
    assert order_statistic_index(21, 0.95) == 2
    assert order_statistic_index(100, 0.95) == 5
    assert order_statistic_index(100, 0.99) == 1
    assert order_statistic_index(1000, 0.99) == 10
    assert order_statistic_index(2_000_000, 0.95) == 100_000
    assert order_statistic_index(2_000_000, 0.99) == 20_000

    with pytest.raises(ValueError, match="n_paths"):
        order_statistic_index(0, 0.95)
    with pytest.raises(ValueError, match="alpha"):
        order_statistic_index(10, 0.0)
    with pytest.raises(ValueError, match="alpha"):
        order_statistic_index(10, 1.0)


def test_var_cvar_small_hand_example_and_single_paths() -> None:
    losses = np.array([-10.0, 0.0, 5.0, 10.0], dtype=np.float64)
    var_95, cvar_95 = var_cvar(losses, 0.95)
    assert var_95 == pytest.approx(10.0)
    assert cvar_95 == pytest.approx(10.0)

    var_50, cvar_50 = var_cvar(losses, 0.50)
    assert var_50 == pytest.approx(5.0)
    assert cvar_50 == pytest.approx(7.5)

    var_one, cvar_one = var_cvar(np.array([7.0]), 0.95)
    assert var_one == pytest.approx(7.0)
    assert cvar_one == pytest.approx(7.0)


@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_cvar_is_always_at_least_var(alpha: float) -> None:
    rng = np.random.default_rng(123)
    for losses in (
        rng.standard_normal(10_000),
        np.full(10_000, -3.5),
        np.linspace(-1e6, 1e6, 10_001),
        np.array([0.0]),
    ):
        var, cvar = var_cvar(losses, alpha)
        assert cvar >= var - 1e-12


def test_loss_and_probability_metrics() -> None:
    terminal = np.array([99.0, 100.0, 101.0, 90.0], dtype=np.float64)
    assert prob_loss(terminal, 100.0) == pytest.approx(0.5)

    min_ratio = np.array([0.5, 0.51, 0.49, 1.0], dtype=np.float64)
    assert prob_ruin(min_ratio, 0.5) == pytest.approx(0.5)
    assert prob_ruin(min_ratio, 0.4) == pytest.approx(0.0)
    assert prob_ruin(min_ratio, 1.0) == pytest.approx(1.0)


def test_percentiles_and_histograms() -> None:
    terminal = np.linspace(80_000.0, 120_000.0, 10_000)
    p10, p50, p90 = terminal_percentiles(terminal)
    expected = np.quantile(terminal, [0.10, 0.50, 0.90])
    np.testing.assert_allclose([p10, p50, p90], expected, rtol=1e-12, atol=1e-9)

    drawdowns = np.linspace(0.0, 0.8, 10_000)
    mdd = max_drawdown_percentiles(drawdowns)
    expected_mdd = np.quantile(drawdowns, [0.50, 0.95, 0.99])
    np.testing.assert_allclose(mdd, expected_mdd, rtol=1e-12, atol=1e-12)

    loss_hist = loss_histogram(V0 - terminal)
    assert HISTOGRAM_BINS == 100
    assert loss_hist.edges.shape == (101,)
    assert loss_hist.counts.shape == (100,)
    assert int(loss_hist.counts.sum()) == terminal.size

    dd_hist = drawdown_histogram(drawdowns)
    assert dd_hist.edges.shape == (101,)
    assert dd_hist.counts.shape == (100,)
    assert int(dd_hist.counts.sum()) == drawdowns.size

    constant_hist = drawdown_histogram(np.zeros(1_000, dtype=np.float32))
    assert int(constant_hist.counts.sum()) == 1_000


def test_fan_summary_days_percentiles_and_sample_paths() -> None:
    buffer = np.array(
        [
            [90.0, 100.0, 110.0, 120.0],
            [80.0, 101.0, 115.0, 130.0],
        ],
        dtype=np.float64,
    )
    fan = summarize_fan(np, buffer, initial_value=100.0, n_steps=2)

    assert fan.days == [0, 1, 2]
    assert fan.paths_used == 4
    assert fan.p5[0] == pytest.approx(100.0)
    assert fan.p95[0] == pytest.approx(100.0)
    for series_name in ("p5", "p10", "p25", "p50", "p75", "p90", "p95"):
        series = getattr(fan, series_name)
        assert len(series) == 3
        assert all(math.isfinite(value) for value in series)
    assert fan.p50[1] == pytest.approx(np.quantile(buffer[0], 0.5))
    assert fan.p50[2] == pytest.approx(np.quantile(buffer[1], 0.5))
    assert len(fan.sample_paths) == 4
    assert fan.sample_paths[0] == [100.0, 90.0, 80.0]
    assert fan.sample_paths[3] == [100.0, 120.0, 130.0]


def test_fan_summary_caps_sample_paths_and_long_horizon_points() -> None:
    buffer = np.tile(
        np.arange(80, dtype=np.float64)[:, None],
        (1, 200),
    )
    fan = summarize_fan(np, buffer, initial_value=1.0, n_steps=80)
    assert len(fan.sample_paths) == 50
    assert len(fan.sample_paths[0]) == 81
    assert len(fan.days) == 81
    assert len(fan.days) <= 253

    long_buffer = np.ones((252, 10), dtype=np.float64)
    long_fan = summarize_fan(np, long_buffer, initial_value=5.0, n_steps=2520)
    assert len(long_fan.days) == 253


def test_reductions_accumulate_in_float64_for_float32_inputs() -> None:
    base = float(2**24)
    losses = np.ones(100_000, dtype=np.float32)
    losses[-1] = np.float32(base)
    var, cvar = var_cvar(losses, 0.5)
    expected_cvar = (base + 49_999.0) / 50_000.0
    assert var == pytest.approx(1.0)
    assert cvar == pytest.approx(expected_cvar, rel=1e-12)
    float32_sum = float(np.sum(losses[np.argpartition(losses, 50_000)[50_000:]], dtype=np.float32))
    assert abs(cvar - float32_sum / 50_000.0) > 1e-6

    terminal = np.ones(100_000, dtype=np.float32)
    terminal[-1] = np.float32(base)
    max_drawdown = np.full(100_000, 0.1, dtype=np.float32)
    min_ratio = np.full(100_000, 1.0, dtype=np.float32)
    metrics = compute_risk_metrics(
        terminal,
        max_drawdown,
        min_ratio,
        initial_value=float(terminal[0]),
        ruin_threshold=0.5,
    )
    expected_mean = (base + 99_999.0) / 100_000.0
    assert metrics.mean_terminal == pytest.approx(expected_mean, rel=1e-12)

    percentiles = terminal_percentiles(terminal)
    expected_percentiles = np.quantile(terminal.astype(np.float64), [0.1, 0.5, 0.9])
    np.testing.assert_allclose(percentiles, expected_percentiles, rtol=1e-12)


def test_compute_risk_metrics_packages_all_fields() -> None:
    full_terminal = np.linspace(70_000.0, 130_000.0, 10_001)
    drawdowns = np.linspace(0.0, 0.6, 10_001)
    min_ratios = np.linspace(0.4, 1.0, 10_001)
    metrics = compute_risk_metrics(
        full_terminal,
        drawdowns,
        min_ratios,
        initial_value=V0,
        ruin_threshold=0.5,
    )
    losses = V0 - full_terminal
    expected_var95, expected_cvar95 = var_cvar(losses, 0.95)
    expected_var99, expected_cvar99 = var_cvar(losses, 0.99)
    assert metrics.var_95 == pytest.approx(expected_var95)
    assert metrics.var_99 == pytest.approx(expected_var99)
    assert metrics.cvar_95 == pytest.approx(expected_cvar95)
    assert metrics.cvar_99 == pytest.approx(expected_cvar99)
    assert metrics.p10 == pytest.approx(np.quantile(full_terminal, 0.10))
    assert metrics.p50 == pytest.approx(np.quantile(full_terminal, 0.50))
    assert metrics.p90 == pytest.approx(np.quantile(full_terminal, 0.90))
    assert metrics.prob_loss == pytest.approx(np.mean(full_terminal < V0))
    assert metrics.prob_ruin == pytest.approx(np.mean(min_ratios <= 0.5))
    assert metrics.mdd_p50 == pytest.approx(np.quantile(drawdowns, 0.50))
    assert metrics.mdd_p95 == pytest.approx(np.quantile(drawdowns, 0.95))
    assert metrics.mdd_p99 == pytest.approx(np.quantile(drawdowns, 0.99))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: var_cvar(np.array([]), 0.95), "non-empty"),
        (lambda: var_cvar(np.zeros((2, 2)), 0.95), "one-dimensional"),
        (lambda: terminal_percentiles(np.array([])), "non-empty"),
        (lambda: max_drawdown_percentiles(np.array([])), "non-empty"),
        (lambda: loss_histogram(np.array([])), "non-empty"),
        (lambda: drawdown_histogram(np.array([])), "non-empty"),
        (lambda: summarize_fan(np, np.empty((0, 2)), initial_value=1.0, n_steps=1), "empty"),
        (
            lambda: compute_risk_metrics(
                np.ones(4),
                np.ones(3),
                np.ones(4),
                initial_value=1.0,
            ),
            "same length",
        ),
    ],
)
def test_metric_validation_errors(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


@pytest.mark.slow
def test_single_asset_closed_form_var_cvar_vs_monte_carlo() -> None:
    n_paths = 2_000_000
    mu = 0.07
    sigma = 0.2
    tau = 1.0
    rng = np.random.default_rng(20240101)
    z = rng.standard_normal(n_paths)
    terminal = V0 * np.exp((mu - 0.5 * sigma**2) * tau + sigma * math.sqrt(tau) * z)
    losses = V0 - terminal

    for alpha in (0.95, 0.99):
        var_mc, cvar_mc = var_cvar(losses, alpha)
        var_exact, cvar_exact = gaussian_single_asset_var_cvar(V0, mu, sigma, tau, alpha)
        tolerance = 0.0015 * V0
        assert abs(var_mc - var_exact) < tolerance
        assert abs(cvar_mc - cvar_exact) < tolerance


@pytest.mark.slow
def test_multi_asset_exact_moments_within_four_standard_errors() -> None:
    market = _four_asset_market()
    config = SimConfig(
        n_paths=2_000_000,
        n_steps=1,
        initial_value=V0,
        dtype="float64",
        device="cpu",
        seed=1234,
    )
    output = run_simulation(config, market)
    terminal = np.asarray(output.terminal_value, dtype=np.float64)
    tau = config.n_steps / 252.0
    expected_mean, expected_variance = gaussian_multi_asset_moments(
        V0,
        market.weights,
        market.mu,
        market.cov,
        tau,
    )

    sample_mean = float(np.mean(terminal))
    sample_variance = float(np.var(terminal, ddof=1))
    se_mean = math.sqrt(expected_variance / config.n_paths)
    centered = terminal - sample_mean
    fourth_moment = float(np.mean(centered**4))
    variance_of_variance = max(fourth_moment - sample_variance**2, 0.0) / config.n_paths
    se_variance = math.sqrt(variance_of_variance)

    assert abs(sample_mean - expected_mean) <= 4.0 * se_mean
    assert abs(sample_variance - expected_variance) <= 4.0 * se_variance


@pytest.mark.slow
def test_step_invariance_one_step_analytic_vs_252_step_engine() -> None:
    mu = 0.07
    sigma = 0.2
    tau = 1.0
    n_paths = 300_000
    rng = np.random.default_rng(777)
    z = rng.standard_normal(n_paths)
    terminal_one = V0 * np.exp((mu - 0.5 * sigma**2) * tau + sigma * math.sqrt(tau) * z)
    losses_one = V0 - terminal_one

    config = SimConfig(
        n_paths=n_paths,
        n_steps=252,
        initial_value=V0,
        dtype="float64",
        device="cpu",
        seed=99,
    )
    output = run_simulation(config, _single_asset_market(mu, sigma))
    terminal_252 = np.asarray(output.terminal_value, dtype=np.float64)
    losses_252 = V0 - terminal_252

    log_drift = mu - 0.5 * sigma**2
    for loss_quantile in (0.05, 0.10, 0.50, 0.90, 0.95, 0.99):
        terminal_prob = 1.0 - loss_quantile
        z_q = _NORMAL.inv_cdf(terminal_prob)
        q_terminal = V0 * math.exp(log_drift * tau + sigma * math.sqrt(tau) * z_q)
        density = math.exp(-0.5 * z_q**2) / math.sqrt(2.0 * math.pi)
        se_one = (
            math.sqrt(terminal_prob * loss_quantile / n_paths)
            * q_terminal
            * sigma
            * math.sqrt(tau)
            / density
        )
        se_252 = (
            math.sqrt(terminal_prob * loss_quantile / n_paths)
            * q_terminal
            * sigma
            * math.sqrt(tau)
            / density
        )
        se_diff = math.sqrt(se_one**2 + se_252**2)
        q_one = float(np.quantile(losses_one, loss_quantile))
        q_252 = float(np.quantile(losses_252, loss_quantile))
        assert abs(q_one - q_252) <= 5.0 * se_diff


@pytest.mark.slow
def test_convergence_rmse_log_log_slope_near_minus_half() -> None:
    market = _single_asset_market()
    sizes = (1_000, 10_000, 100_000, 1_000_000)
    tau = 1.0 / 252.0
    analytic_mean, _ = gaussian_multi_asset_moments(
        V0,
        market.weights,
        market.mu,
        market.cov,
        tau,
    )
    rmses: list[float] = []
    for n_paths in sizes:
        errors = []
        for seed in range(1000, 1030):
            result = simulate(
                SimConfig(
                    n_paths=n_paths,
                    n_steps=1,
                    initial_value=V0,
                    dtype="float64",
                    device="cpu",
                    seed=seed,
                ),
                market,
            )
            assert result.metrics.mean_terminal is not None
            errors.append(result.metrics.mean_terminal - analytic_mean)
        rmses.append(math.sqrt(float(np.mean(np.square(errors)))))

    slope = float(np.polyfit(np.log(np.asarray(sizes)), np.log(np.asarray(rmses)), 1)[0])
    assert -0.65 <= slope <= -0.35


def test_simulate_returns_full_sim_result() -> None:
    config = SimConfig(
        n_paths=4_096,
        n_steps=5,
        initial_value=V0,
        dtype="float64",
        device="cpu",
        seed=321,
    )
    market = _four_asset_market()
    result = simulate(config, market)
    raw = run_simulation(config, market)

    assert isinstance(result, SimResult)
    assert result.run_id
    assert result.data_source == "synthetic"
    assert result.telemetry.device == "cpu"
    assert result.telemetry.n_chunks == 1
    assert result.telemetry.chunk_size > 0
    assert result.telemetry.elapsed_ms >= 0.0
    assert result.telemetry.paths_per_sec >= 0.0
    assert result.telemetry.precision == "float64"
    assert result.telemetry.seed == 321
    assert result.telemetry.clipped_returns == 0
    assert result.metrics.cvar_95 >= result.metrics.var_95
    assert result.metrics.cvar_99 >= result.metrics.var_99
    assert result.metrics.mdd_p50 <= result.metrics.mdd_p95 <= result.metrics.mdd_p99
    assert int(result.histogram.counts.sum()) == config.n_paths
    assert int(result.drawdown_histogram.counts.sum()) == config.n_paths
    assert result.histogram.edges.shape == (101,)
    assert result.drawdown_histogram.edges.shape == (101,)
    assert result.fan.paths_used == config.n_paths
    assert result.fan.days == [0, 1, 2, 3, 4, 5]
    assert len(result.fan.sample_paths) == 50
    assert len(result.fan.sample_paths[0]) == 6
    assert result.metrics.mean_terminal == pytest.approx(
        float(np.mean(np.asarray(raw.terminal_value, dtype=np.float64))),
        rel=1e-12,
    )
    assert result.warnings == []
