"""Tests for engine.shocks and shock wiring in engine.run."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.correlation import (
    MAX_REPAIR_DISTANCE,
    CorrelationRepairError,
    blend_correlation,
    cholesky,
)
from engine.kernel import GaussianReturnSampler
from engine.models import (
    AssetShock,
    CorrOverride,
    Distribution,
    ShockSpec,
    Target,
)
from engine.run import run_simulation, simulate
from engine.shocks import AppliedShock, ShockValidationError, TickerInfo, apply_shock
from engine.types import MarketModel, SimConfig

TRADING_DAYS = 252.0


def _market(
    *,
    mu: tuple[float, ...] = (0.07, 0.04, 0.02),
    sigma: tuple[float, ...] = (0.2, 0.15, 0.25),
    weights: tuple[float, ...] = (0.5, 0.3, 0.2),
    corr: list[list[float]] | None = None,
) -> MarketModel:
    n_assets = len(mu)
    correlation = (
        np.eye(n_assets, dtype=np.float64) if corr is None else np.array(corr, dtype=np.float64)
    )
    return MarketModel(
        tickers=tuple(f"A{i}" for i in range(n_assets)),
        weights=np.array(weights, dtype=np.float64),
        mu=np.array(mu, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        corr=correlation,
    )


def _tickers_info() -> list[TickerInfo]:
    return [
        TickerInfo(ticker="A0", sector="Tech"),
        TickerInfo(ticker="A1", sector="Tech"),
        TickerInfo(ticker="A2", sector="Energy"),
    ]


def _config(
    *,
    n_paths: int = 256,
    n_steps: int = 10,
    dtype: str = "float64",
    seed: int = 42,
    distribution: Distribution | None = None,
) -> SimConfig:
    return SimConfig(
        n_paths=n_paths,
        n_steps=n_steps,
        dtype=dtype,  # type: ignore[arg-type]
        device="cpu",
        seed=seed,
        distribution=distribution if distribution is not None else Distribution(),
    )


def test_identity_shock_leaves_market_completely_unchanged() -> None:
    market = _market(
        corr=[
            [1.0, 0.4, -0.2],
            [0.4, 1.0, 0.3],
            [-0.2, 0.3, 1.0],
        ]
    )
    original_mu = market.mu.copy()
    original_sigma = market.sigma.copy()
    original_corr = market.corr.copy()
    original_gap = market.price_gap.copy()
    original_shift = market.log_shift.copy()

    shocked, applied = apply_shock(market, ShockSpec(), n_steps=10)

    assert isinstance(applied, AppliedShock)
    assert np.array_equal(shocked.mu, original_mu)
    assert np.array_equal(shocked.sigma, original_sigma)
    assert np.array_equal(shocked.corr, original_corr)
    assert np.array_equal(shocked.price_gap, np.zeros(3))
    assert np.array_equal(shocked.log_shift, np.zeros(3))
    assert shocked.price_gap.dtype == np.float64
    assert np.array_equal(shocked.tickers, market.tickers)
    assert np.array_equal(shocked.weights, market.weights)

    # The input market is never mutated.
    assert np.array_equal(market.mu, original_mu)
    assert np.array_equal(market.sigma, original_sigma)
    assert np.array_equal(market.corr, original_corr)
    assert np.array_equal(market.price_gap, original_gap)
    assert np.array_equal(market.log_shift, original_shift)

    assert applied.psd_repaired is False
    assert applied.repair_distance == 0.0
    assert applied.warnings == []
    assert np.array_equal(applied.corr, original_corr)


def test_identity_shock_in_simulate_is_bit_identical_to_baseline() -> None:
    market = _market(
        corr=[
            [1.0, 0.4, -0.2],
            [0.4, 1.0, 0.3],
            [-0.2, 0.3, 1.0],
        ]
    )
    config = _config(n_paths=512, n_steps=8, seed=7)

    baseline = run_simulation(config, market)
    shocked = run_simulation(config, market, ShockSpec())
    result = simulate(config, market, ShockSpec())

    np.testing.assert_array_equal(shocked.terminal_value, baseline.terminal_value)
    np.testing.assert_array_equal(shocked.max_drawdown, baseline.max_drawdown)
    np.testing.assert_array_equal(shocked.min_value_ratio, baseline.min_value_ratio)
    np.testing.assert_array_equal(shocked.pnl, baseline.pnl)
    np.testing.assert_array_equal(shocked.fan.buffer, baseline.fan.buffer)
    assert result.psd_repaired is False
    assert result.repair_distance == 0.0
    assert result.warnings == []
    assert result.corr is not None
    np.testing.assert_array_equal(result.corr, market.corr)


def test_instant_price_shock_applies_before_step_one_and_shows_in_drawdown() -> None:
    market = _market(
        mu=(0.0,),
        sigma=(0.0,),
        weights=(1.0,),
        corr=[[1.0]],
    )
    market.tickers = ("A0",)
    spec = ShockSpec(
        shocks=[
            AssetShock(
                target=Target(scope="all"),
                price_shock=-0.20,
            )
        ],
        shock_path="instant",
    )

    shocked, applied = apply_shock(market, spec, n_steps=10)
    np.testing.assert_allclose(shocked.price_gap, [-0.20], atol=1e-15)
    np.testing.assert_allclose(shocked.log_shift, [0.0], atol=1e-15)
    np.testing.assert_array_equal(shocked.mu, market.mu)
    assert applied.psd_repaired is False

    config = _config(n_paths=128, n_steps=10, dtype="float64")
    output = run_simulation(config, market, spec)
    assert np.all(np.asarray(output.max_drawdown) >= 0.20 - 1e-12)
    np.testing.assert_allclose(output.terminal_value, 0.80 * config.initial_value, rtol=1e-12)

    result = simulate(config, market, spec)
    assert result.metrics.mdd_p50 >= 0.20 - 1e-12
    assert result.metrics.mdd_p95 >= 0.20 - 1e-12
    assert result.metrics.mdd_p99 >= 0.20 - 1e-12


def test_gradual_price_shock_adds_log_shift_per_step_not_pre_step_gap() -> None:
    market = _market(
        mu=(0.0,),
        sigma=(0.0,),
        weights=(1.0,),
        corr=[[1.0]],
    )
    market.tickers = ("A0",)
    n_steps = 10
    spec = ShockSpec(
        shocks=[
            AssetShock(
                target=Target(scope="all"),
                price_shock=-0.20,
            )
        ],
        shock_path="gradual",
    )

    shocked, _ = apply_shock(market, spec, n_steps=n_steps)
    expected_step = math.log(0.80) / n_steps
    np.testing.assert_allclose(shocked.price_gap, [0.0], atol=1e-15)
    np.testing.assert_allclose(shocked.log_shift, [expected_step], atol=1e-15)
    np.testing.assert_array_equal(shocked.mu, market.mu)

    config = _config(n_paths=8, n_steps=n_steps, dtype="float64")
    sampler = GaussianReturnSampler(np, config, shocked, batch_size=8)
    for step in range(n_steps):
        np.testing.assert_allclose(sampler.log_returns(step), expected_step, atol=1e-15)

    output = run_simulation(config, market, spec)
    np.testing.assert_allclose(output.terminal_value, 0.80 * config.initial_value, rtol=1e-12)
    first_step = config.initial_value * math.exp(expected_step)
    np.testing.assert_allclose(output.fan.buffer[0], first_step, rtol=1e-12)

    result = simulate(config, market, spec)
    np.testing.assert_allclose(result.fan.sample_paths[0][0], config.initial_value, rtol=1e-12)
    np.testing.assert_allclose(result.fan.sample_paths[0][1], first_step, rtol=1e-12)


def test_multi_target_composition_all_sector_ticker() -> None:
    market = _market(
        mu=(0.07, 0.04, 0.02),
        sigma=(0.2, 0.15, 0.25),
        weights=(0.5, 0.3, 0.2),
    )
    spec = ShockSpec(
        shocks=[
            AssetShock(
                target=Target(scope="all"),
                price_shock=-0.05,
                drift_shift=0.02,
                vol_mult=1.5,
            ),
            AssetShock(
                target=Target(scope="sector", value="Tech"),
                price_shock=-0.10,
                drift_shift=-0.03,
                vol_mult=2.0,
            ),
            AssetShock(
                target=Target(scope="ticker", value="A0"),
                price_shock=0.02,
                drift_shift=0.01,
                vol_mult=1.2,
            ),
        ],
        shock_path="instant",
    )

    shocked, _ = apply_shock(market, spec, tickers_info=_tickers_info(), n_steps=10)

    expected_price = np.array([-0.13, -0.15, -0.05])
    expected_drift = np.array([0.0, -0.01, 0.02])
    expected_vol_mult = np.array([3.6, 3.0, 1.5])
    np.testing.assert_allclose(shocked.price_gap, expected_price, atol=1e-15)
    np.testing.assert_allclose(shocked.mu, market.mu + expected_drift, atol=1e-15)
    np.testing.assert_allclose(shocked.sigma, market.sigma * expected_vol_mult, atol=1e-15)
    np.testing.assert_allclose(shocked.log_shift, np.zeros(3), atol=1e-15)
    np.testing.assert_array_equal(shocked.corr, market.corr)


def test_sector_target_accepts_mapping_ticker_info() -> None:
    market = _market()
    spec = ShockSpec(
        shocks=[
            AssetShock(
                target=Target(scope="sector", value="Energy"),
                price_shock=-0.10,
            )
        ],
        shock_path="instant",
    )
    shocked, _ = apply_shock(
        market,
        spec,
        tickers_info={"A0": "Tech", "A1": "Tech", "A2": "Energy"},
        n_steps=10,
    )
    np.testing.assert_allclose(shocked.price_gap, [0.0, 0.0, -0.10], atol=1e-15)


@pytest.mark.parametrize(
    ("shock_a", "shock_b", "match"),
    [
        (
            {"price_shock": -0.6},
            {"price_shock": -0.5},
            "price_shock",
        ),
        (
            {"drift_shift": 0.6},
            {"drift_shift": 0.5},
            "drift_shift",
        ),
        (
            {"vol_mult": 3.0},
            {"vol_mult": 2.0},
            "vol_mult",
        ),
    ],
)
def test_out_of_bounds_totals_raise_typed_validation_error(
    shock_a: dict[str, float],
    shock_b: dict[str, float],
    match: str,
) -> None:
    market = _market()
    spec = ShockSpec(
        shocks=[
            AssetShock(target=Target(scope="all"), **shock_a),
            AssetShock(target=Target(scope="all"), **shock_b),
        ],
        shock_path="instant",
    )
    before = (market.mu.copy(), market.sigma.copy(), market.price_gap.copy())

    with pytest.raises(ShockValidationError, match=match):
        apply_shock(market, spec, n_steps=10)

    np.testing.assert_array_equal(market.mu, before[0])
    np.testing.assert_array_equal(market.sigma, before[1])
    np.testing.assert_array_equal(market.price_gap, before[2])


def test_unknown_ticker_sector_and_missing_tickers_info_raise() -> None:
    market = _market()
    unknown_ticker = ShockSpec(
        shocks=[AssetShock(target=Target(scope="ticker", value="NOPE"), price_shock=-0.1)]
    )
    with pytest.raises(ShockValidationError, match="NOPE"):
        apply_shock(market, unknown_ticker, n_steps=10)

    unknown_sector = ShockSpec(
        shocks=[AssetShock(target=Target(scope="sector", value="Utilities"), price_shock=-0.1)]
    )
    with pytest.raises(ShockValidationError, match="Utilities"):
        apply_shock(market, unknown_sector, tickers_info=_tickers_info(), n_steps=10)
    with pytest.raises(ShockValidationError, match="tickers_info"):
        apply_shock(market, unknown_sector, n_steps=10)

    missing_value = ShockSpec(shocks=[AssetShock(target=Target(scope="ticker"), price_shock=-0.1)])
    with pytest.raises(ShockValidationError, match="value"):
        apply_shock(market, missing_value, n_steps=10)


def test_corr_blend_equals_linear_blend_toward_j() -> None:
    base = np.array(
        [
            [1.0, 0.2, 0.1],
            [0.2, 1.0, 0.3],
            [0.1, 0.3, 1.0],
        ],
        dtype=np.float64,
    )
    market = _market(corr=base.tolist())
    spec = ShockSpec(corr_blend=0.5)

    shocked, applied = apply_shock(market, spec, n_steps=10)

    expected = blend_correlation(base, 0.5)
    np.testing.assert_allclose(shocked.corr, expected, atol=1e-12)
    np.testing.assert_allclose(applied.corr, expected, atol=1e-12)
    assert applied.psd_repaired is False
    assert applied.repair_distance < 1e-8
    assert np.allclose(shocked.price_gap, 0.0)
    assert np.allclose(shocked.mu, market.mu)


def test_pairwise_overrides_are_repaired_and_reported() -> None:
    market = _market()
    spec = ShockSpec(
        corr_overrides=[
            CorrOverride(a="A0", b="A1", rho=0.9),
            CorrOverride(a="A0", b="A2", rho=0.2),
            CorrOverride(a="A1", b="A2", rho=0.8),
        ]
    )

    shocked, applied = apply_shock(market, spec, n_steps=10)

    assert applied.psd_repaired is True
    assert 0.0 < applied.repair_distance <= MAX_REPAIR_DISTANCE
    assert applied.warnings
    assert any("repair" in warning.lower() for warning in applied.warnings)
    assert np.allclose(shocked.corr, shocked.corr.T, atol=1e-12)
    assert np.allclose(np.diag(shocked.corr), 1.0, atol=1e-12)
    assert np.allclose(applied.corr, shocked.corr)
    assert np.linalg.eigvalsh(shocked.corr)[0] > 0.0
    assert np.allclose(cholesky(shocked.corr) @ cholesky(shocked.corr).T, shocked.corr)


def test_repair_distance_above_limit_is_rejected() -> None:
    market = _market()
    spec = ShockSpec(
        corr_overrides=[
            CorrOverride(a="A0", b="A1", rho=0.9),
            CorrOverride(a="A0", b="A2", rho=-0.9),
            CorrOverride(a="A1", b="A2", rho=0.9),
        ]
    )

    with pytest.raises(CorrelationRepairError) as exc_info:
        apply_shock(market, spec, n_steps=10)

    assert exc_info.value.repair_distance > MAX_REPAIR_DISTANCE
    assert exc_info.value.max_repair_distance == pytest.approx(MAX_REPAIR_DISTANCE)


def test_corr_override_rejects_unknown_ticker_and_self_pair() -> None:
    market = _market()
    unknown = ShockSpec(corr_overrides=[CorrOverride(a="A0", b="NOPE", rho=0.2)])
    with pytest.raises(ShockValidationError, match="NOPE"):
        apply_shock(market, unknown, n_steps=10)

    self_pair = ShockSpec(corr_overrides=[CorrOverride(a="A0", b="A0", rho=0.2)])
    with pytest.raises(ShockValidationError, match="distinct"):
        apply_shock(market, self_pair, n_steps=10)


def test_horizon_and_distribution_overrides_propagate_through_simulate() -> None:
    market = _market(
        corr=[
            [1.0, 0.4, -0.2],
            [0.4, 1.0, 0.3],
            [-0.2, 0.3, 1.0],
        ]
    )
    override_distribution = Distribution(kind="student_t", df=4, tail_mixing="daily")
    base_config = _config(n_paths=512, n_steps=4, seed=19)
    direct_config = _config(
        n_paths=512,
        n_steps=8,
        seed=19,
        distribution=override_distribution,
    )
    shock = ShockSpec(
        horizon_days=8,
        distribution=override_distribution,
    )

    stressed = simulate(base_config, market, shock)
    direct = simulate(direct_config, market)

    assert stressed.fan.days == direct.fan.days
    assert stressed.fan.days[-1] == 8
    assert stressed.metrics.mean_terminal is None
    assert direct.metrics.mean_terminal is None
    assert stressed.metrics.var_95 == pytest.approx(direct.metrics.var_95)
    assert stressed.metrics.cvar_99 == pytest.approx(direct.metrics.cvar_99)
    assert stressed.metrics.mdd_p50 == pytest.approx(direct.metrics.mdd_p50)
    np.testing.assert_allclose(stressed.fan.sample_paths, direct.fan.sample_paths, rtol=1e-12)
    assert stressed.psd_repaired is False
    assert stressed.repair_distance == 0.0


def test_gradual_shock_uses_horizon_override_for_log_shift() -> None:
    market = _market(
        mu=(0.0,),
        sigma=(0.0,),
        weights=(1.0,),
        corr=[[1.0]],
    )
    market.tickers = ("A0",)
    spec = ShockSpec(
        shocks=[AssetShock(target=Target(scope="all"), price_shock=-0.20)],
        shock_path="gradual",
        horizon_days=8,
    )

    shocked, _ = apply_shock(market, spec, n_steps=4)
    np.testing.assert_allclose(shocked.log_shift, [math.log(0.80) / 8], atol=1e-15)

    config = _config(n_paths=8, n_steps=4, dtype="float64")
    output = run_simulation(config, market, spec)
    expected_first = config.initial_value * math.exp(math.log(0.80) / 8)
    np.testing.assert_allclose(output.fan.buffer[0], expected_first, rtol=1e-12)
    np.testing.assert_allclose(
        output.terminal_value,
        0.80 * config.initial_value,
        rtol=1e-12,
    )


def test_apply_shock_rejects_invalid_n_steps() -> None:
    market = _market()
    with pytest.raises(ShockValidationError, match="n_steps"):
        apply_shock(market, ShockSpec(), n_steps=0)


def test_single_asset_correlation_steps_skip_cleanly() -> None:
    market = _market(
        mu=(0.05,),
        sigma=(0.2,),
        weights=(1.0,),
        corr=[[1.0]],
    )
    market.tickers = ("A0",)
    spec = ShockSpec(corr_blend=1.0, corr_overrides=[])
    shocked, applied = apply_shock(market, spec, n_steps=10)
    np.testing.assert_allclose(shocked.corr, [[1.0]], atol=1e-12)
    assert applied.psd_repaired is False
    assert applied.repair_distance < 1e-8
    np.testing.assert_allclose(cholesky(shocked.corr), [[1.0]])
