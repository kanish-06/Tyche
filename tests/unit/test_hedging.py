"""Tests for protective-put hedging and component CVaR."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.hedging import apply_protective_put, price_protective_put
from engine.metrics import (
    component_cvar,
    compute_risk_metrics,
    order_statistic_index,
    var_cvar,
)
from engine.models import AssetShock, ShockSpec, Target
from engine.run import run_simulation, simulate
from engine.types import ComponentCVaR, MarketModel, SimConfig

TRADING_DAYS = 252.0
V0 = 100_000.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _two_asset_market() -> MarketModel:
    return MarketModel(
        tickers=("A", "B"),
        weights=np.array([0.6, 0.4], dtype=np.float64),
        mu=np.array([0.08, 0.04], dtype=np.float64),
        sigma=np.array([0.20, 0.15], dtype=np.float64),
        corr=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64),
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


def _portfolio_vol(market: MarketModel) -> float:
    weights = market.weights
    variance = float(weights @ market.cov @ weights)
    return math.sqrt(variance)


def _config(
    *,
    n_paths: int = 2_048,
    n_steps: int = 252,
    dtype: str = "float64",
    seed: int = 42,
    put_strike_pct: float | None = None,
    risk_free_rate: float = 0.04,
) -> SimConfig:
    return SimConfig(
        n_paths=n_paths,
        n_steps=n_steps,
        initial_value=V0,
        dtype=dtype,  # type: ignore[arg-type]
        device="cpu",
        seed=seed,
        put_strike_pct=put_strike_pct,
        risk_free_rate=risk_free_rate,
    )


def test_price_protective_put_matches_black_scholes_formula() -> None:
    spot = 100.0
    strike = 95.0
    tau = 0.75
    sigma = 0.25
    rate = 0.04

    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    expected = strike * math.exp(-rate * tau) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)

    price = price_protective_put(
        spot,
        strike,
        tau,
        sigma,
        risk_free_rate=rate,
    )
    assert price == pytest.approx(expected, rel=1e-12)


def test_price_protective_put_validation_and_limits() -> None:
    with pytest.raises(ValueError, match="spot"):
        price_protective_put(0.0, 100.0, 1.0, 0.2)
    with pytest.raises(ValueError, match="strike"):
        price_protective_put(100.0, -1.0, 1.0, 0.2)
    with pytest.raises(ValueError, match="tau"):
        price_protective_put(100.0, 100.0, 0.0, 0.2)
    with pytest.raises(ValueError, match="sigma"):
        price_protective_put(100.0, 100.0, 1.0, -0.1)
    with pytest.raises(ValueError, match="risk_free_rate"):
        price_protective_put(100.0, 100.0, 1.0, 0.2, risk_free_rate=float("nan"))

    zero_vol = price_protective_put(100.0, 110.0, 1.0, 0.0, risk_free_rate=0.05)
    assert zero_vol == pytest.approx(110.0 * math.exp(-0.05) - 100.0, rel=1e-12)


def test_apply_protective_put_vectorized_payoff_and_premium_cost() -> None:
    terminal = np.array([40_000.0, 85_000.0, 95_000.0, 130_000.0])
    strike = 90_000.0
    premium = 3_000.0
    tau = 1.0
    rate = 0.04
    cost = premium * math.exp(rate * tau)

    hedged = apply_protective_put(
        terminal,
        strike=strike,
        premium=premium,
        tau=tau,
        risk_free_rate=rate,
        xp=np,
    )
    expected = terminal + np.maximum(strike - terminal, 0.0) - cost
    np.testing.assert_allclose(hedged, expected, rtol=1e-12)

    # Deep-loss paths are floored at K minus the compounded premium cost.
    assert hedged[0] == pytest.approx(strike - cost, rel=1e-12)
    assert np.all(hedged >= terminal - cost - 1e-9)


def test_apply_protective_put_validation_errors() -> None:
    terminal = np.array([100.0])
    with pytest.raises(ValueError, match="strike"):
        apply_protective_put(terminal, strike=0.0, premium=1.0, tau=1.0)
    with pytest.raises(ValueError, match="premium"):
        apply_protective_put(terminal, strike=90.0, premium=-1.0, tau=1.0)
    with pytest.raises(ValueError, match="tau"):
        apply_protective_put(terminal, strike=90.0, premium=1.0, tau=0.0)
    with pytest.raises(ValueError, match="risk_free_rate"):
        apply_protective_put(
            terminal,
            strike=90.0,
            premium=1.0,
            tau=1.0,
            risk_free_rate=float("nan"),
        )


def test_unhedged_component_cvar_reconciles_for_95_and_99() -> None:
    market = _four_asset_market()
    config = _config(n_paths=1_024, n_steps=30, dtype="float64", seed=17)
    output = run_simulation(config, market)
    result = simulate(config, market)

    terminal = np.asarray(output.terminal_value, dtype=np.float64)
    losses = V0 - terminal
    _, cvar_95 = var_cvar(losses, 0.95)
    _, cvar_99 = var_cvar(losses, 0.99)

    assert len(result.metrics.component_cvar_95) == 4
    assert [row.name for row in result.metrics.component_cvar_95] == list(market.tickers)
    total_95 = sum(row.value for row in result.metrics.component_cvar_95)
    assert total_95 == pytest.approx(result.metrics.cvar_95, rel=1e-6)
    assert total_95 == pytest.approx(cvar_95, rel=1e-6)

    cc_99 = component_cvar(
        terminal,
        output.pnl,
        initial_value=V0,
        names=market.tickers,
        alpha=0.99,
    )
    total_99 = sum(row.value for row in cc_99)
    assert total_99 == pytest.approx(cvar_99, rel=1e-6)
    assert total_99 == pytest.approx(result.metrics.cvar_99, rel=1e-6)


def test_compute_risk_metrics_optional_component_cvar_and_hedge_row() -> None:
    terminal = np.linspace(50_000.0, 150_000.0, 100)
    pnl = np.column_stack([0.4 * (terminal - V0), 0.6 * (terminal - V0)])
    metrics = compute_risk_metrics(
        terminal,
        np.zeros(100),
        np.ones(100),
        initial_value=V0,
        component_pnl=pnl,
        component_names=("A", "B"),
        hedge_pnl=np.zeros(100),
    )
    assert [row.name for row in metrics.component_cvar_95] == ["A", "B", "hedge"]
    assert sum(row.value for row in metrics.component_cvar_95) == pytest.approx(
        metrics.cvar_95,
        rel=1e-6,
    )
    assert metrics.component_cvar_95[-1].value == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError, match="component_names"):
        compute_risk_metrics(
            terminal,
            np.zeros(100),
            np.ones(100),
            initial_value=V0,
            component_pnl=pnl,
        )


def test_component_cvar_uses_exact_k_worst_tail_paths() -> None:
    n_paths = 40
    terminal = np.linspace(50_000.0, 150_000.0, n_paths)
    pnl = np.zeros((n_paths, 2), dtype=np.float64)
    pnl[:, 0] = 0.4 * (terminal - V0)
    pnl[:, 1] = 0.6 * (terminal - V0)

    # k = ceil(40 * 0.05) = 2 worst paths, namely the two lowest terminals.
    assert order_statistic_index(n_paths, 0.95) == 2
    cc = component_cvar(
        terminal,
        pnl,
        initial_value=V0,
        names=("A", "B"),
        alpha=0.95,
    )

    worst = np.array([0, 1])
    expected_a = -float(np.mean(pnl[worst, 0]))
    expected_b = -float(np.mean(pnl[worst, 1]))
    assert isinstance(cc[0], ComponentCVaR)
    assert [row.name for row in cc] == ["A", "B"]
    assert cc[0].value == pytest.approx(expected_a, rel=1e-12)
    assert cc[1].value == pytest.approx(expected_b, rel=1e-12)
    assert cc[0].value + cc[1].value == pytest.approx(
        var_cvar(V0 - terminal, 0.95)[1],
        rel=1e-12,
    )


def test_component_cvar_validation_errors() -> None:
    terminal = np.array([90.0, 110.0])
    pnl = np.array([[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="names"):
        component_cvar(
            terminal,
            pnl,
            initial_value=100.0,
            names=("A",),
            alpha=0.95,
        )
    with pytest.raises(ValueError, match="two-dimensional"):
        component_cvar(
            terminal,
            np.zeros(2),
            initial_value=100.0,
            names=("A",),
            alpha=0.95,
        )
    with pytest.raises(ValueError, match="same length"):
        component_cvar(
            terminal,
            pnl[:1],
            initial_value=100.0,
            names=("A", "B"),
            alpha=0.95,
        )
    with pytest.raises(ValueError, match="hedge_pnl"):
        component_cvar(
            terminal,
            pnl,
            initial_value=100.0,
            names=("A", "B"),
            alpha=0.95,
            hedge_pnl=np.zeros(1),
        )


def test_protective_put_uses_baseline_volatility_and_caps_downside() -> None:
    market = _two_asset_market()
    config = _config(
        n_paths=2_048,
        n_steps=252,
        dtype="float64",
        seed=23,
        put_strike_pct=0.9,
        risk_free_rate=0.04,
    )
    shock = ShockSpec(
        shocks=[AssetShock(target=Target(scope="all"), vol_mult=3.0)],
        shock_path="instant",
    )
    raw = run_simulation(config, market, shock)
    stressed = simulate(config, market, shock)

    raw_terminal = np.asarray(raw.terminal_value, dtype=np.float64)
    strike = config.put_strike_pct * V0
    tau = config.n_steps / TRADING_DAYS
    baseline_sigma_p = _portfolio_vol(market)
    shocked_sigma_p = 3.0 * baseline_sigma_p
    assert shocked_sigma_p > baseline_sigma_p

    baseline_premium = price_protective_put(
        V0,
        strike,
        tau,
        baseline_sigma_p,
        risk_free_rate=config.risk_free_rate,
    )
    shocked_premium = price_protective_put(
        V0,
        strike,
        tau,
        shocked_sigma_p,
        risk_free_rate=config.risk_free_rate,
    )
    assert baseline_premium != pytest.approx(shocked_premium, rel=1e-3)

    expected_hedged = apply_protective_put(
        raw_terminal,
        strike=strike,
        premium=baseline_premium,
        tau=tau,
        risk_free_rate=config.risk_free_rate,
        xp=np,
    )
    cost = baseline_premium * math.exp(config.risk_free_rate * tau)
    assert np.all(expected_hedged >= raw_terminal - cost - 1e-9)

    expected_p10 = float(np.quantile(expected_hedged, 0.10))
    expected_var_95, expected_cvar_95 = var_cvar(V0 - expected_hedged, 0.95)
    assert stressed.metrics.p10 == pytest.approx(expected_p10, rel=1e-12)
    assert stressed.metrics.var_95 == pytest.approx(expected_var_95, rel=1e-12)
    assert stressed.metrics.cvar_95 == pytest.approx(expected_cvar_95, rel=1e-12)

    # Downside is capped at K minus the compounded premium cost.
    max_hedged_loss = float(np.max(V0 - expected_hedged))
    cap = V0 - strike + baseline_premium * math.exp(config.risk_free_rate * tau)
    assert max_hedged_loss == pytest.approx(cap, rel=1e-12)
    assert stressed.metrics.cvar_95 < float(var_cvar(V0 - raw_terminal, 0.95)[1])

    # Path metrics remain unhedged.
    raw_drawdown = np.asarray(raw.max_drawdown, dtype=np.float64)
    raw_min_ratio = np.asarray(raw.min_value_ratio, dtype=np.float64)
    assert stressed.metrics.mdd_p95 == pytest.approx(
        float(np.quantile(raw_drawdown, 0.95)),
        rel=1e-12,
    )
    assert stressed.metrics.prob_ruin == pytest.approx(
        float(np.mean(raw_min_ratio <= config.ruin_threshold)),
        rel=1e-12,
    )
    assert any("unhedged" in warning.lower() for warning in stressed.warnings)


def test_protective_put_component_cvar_includes_reconciling_hedge_row() -> None:
    market = _two_asset_market()
    config = _config(
        n_paths=1_024,
        n_steps=126,
        dtype="float64",
        seed=31,
        put_strike_pct=0.95,
        risk_free_rate=0.03,
    )
    raw = run_simulation(config, market)
    result = simulate(config, market)

    raw_terminal = np.asarray(raw.terminal_value, dtype=np.float64)
    strike = config.put_strike_pct * V0
    tau = config.n_steps / TRADING_DAYS
    premium = price_protective_put(
        V0,
        strike,
        tau,
        _portfolio_vol(market),
        risk_free_rate=config.risk_free_rate,
    )
    cost = premium * math.exp(config.risk_free_rate * tau)
    hedged = apply_protective_put(
        raw_terminal,
        strike=strike,
        premium=premium,
        tau=tau,
        risk_free_rate=config.risk_free_rate,
        xp=np,
    )
    hedge_pnl = np.maximum(strike - raw_terminal, 0.0) - cost
    losses = V0 - hedged
    tail_count = order_statistic_index(raw_terminal.size, 0.95)
    tail_start = raw_terminal.size - tail_count
    tail_indices = np.argpartition(losses, tail_start)[tail_start:]

    cc = result.metrics.component_cvar_95
    assert len(cc) == 3
    assert [row.name for row in cc] == ["A", "B", "hedge"]
    np.testing.assert_allclose(
        [row.value for row in cc[:2]],
        -np.mean(raw.pnl[tail_indices], axis=0),
        rtol=1e-10,
        atol=1e-8,
    )
    assert cc[-1].value == pytest.approx(-float(np.mean(hedge_pnl[tail_indices])), rel=1e-10)
    assert sum(row.value for row in cc) == pytest.approx(result.metrics.cvar_95, rel=1e-6)
