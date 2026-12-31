"""Tests for engine.models and engine.types."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from engine.models import (
    AssetShock,
    CorrOverride,
    Distribution,
    JumpParams,
    ShockSpec,
    SimulationRequest,
    Target,
)
from engine.types import MarketModel, SimConfig


def _base_request() -> dict[str, object]:
    return {
        "tickers": ["AAPL", "MSFT"],
        "weights": [0.6, 0.4],
    }


def test_simulation_request_defaults() -> None:
    request = SimulationRequest.model_validate(_base_request())

    assert request.tickers == ["AAPL", "MSFT"]
    assert request.initial_value == 100_000
    assert request.horizon_days == 252
    assert request.n_paths == 1_000_000
    assert request.drift_mode == "shrunk"
    assert request.precision == "float32"
    assert request.device == "auto"
    assert request.seed == 42
    assert request.rebalance_every is None
    assert request.put_strike_pct is None
    assert request.ruin_threshold == 0.5
    assert request.distribution.kind == "gaussian"
    assert request.distribution.df == 5
    assert request.distribution.tail_mixing == "path"
    assert request.distribution.jump.lam == 0.5
    assert request.distribution.jump.mu_j == -0.10
    assert request.distribution.jump.sigma_j == 0.08


def test_simulation_request_rejects_duplicate_tickers() -> None:
    payload = {"tickers": ["AAPL", "AAPL"], "weights": [0.5, 0.5]}
    with pytest.raises(ValidationError, match="tickers must be unique"):
        SimulationRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([1.0], "same length"),
        ([1.1, -0.1], "non-negative"),
        ([0.5, 0.4], "sum to 1"),
        ([0.5, 0.5001], "sum to 1"),
    ],
)
def test_simulation_request_rejects_invalid_weights(weights: list[float], message: str) -> None:
    payload = {"tickers": ["AAPL", "MSFT"], "weights": weights}
    with pytest.raises(ValidationError, match=message):
        SimulationRequest.model_validate(payload)


def test_simulation_request_accepts_weights_within_rounding_tolerance() -> None:
    payload = {"tickers": ["AAPL", "MSFT"], "weights": [0.5, 0.5000005]}
    request = SimulationRequest.model_validate(payload)
    assert request.weights == [0.5, 0.5000005]


def test_simulation_request_forbids_extra_fields() -> None:
    payload = _base_request() | {"unexpected": 1}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SimulationRequest.model_validate(payload)


def test_shock_spec_defaults_and_extra_forbid() -> None:
    spec = ShockSpec.model_validate({})
    assert spec.shocks == []
    assert spec.shock_path == "gradual"
    assert spec.corr_blend == 0.0
    assert spec.corr_overrides == []
    assert spec.horizon_days is None
    assert spec.distribution is None
    assert spec.assumptions == []
    assert spec.unsupported == []

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ShockSpec.model_validate({"unknown": True})


def test_shock_components_defaults_and_bounds() -> None:
    target = Target.model_validate({})
    assert target.scope == "all"
    assert target.value is None

    shock = AssetShock.model_validate({"target": {"scope": "ticker", "value": "AAPL"}})
    assert shock.price_shock == 0.0
    assert shock.drift_shift == 0.0
    assert shock.vol_mult == 1.0

    with pytest.raises(ValidationError):
        AssetShock.model_validate({"target": {}, "price_shock": -1.5})
    with pytest.raises(ValidationError):
        AssetShock.model_validate({"target": {}, "vol_mult": 50})

    override = CorrOverride.model_validate({"a": "AAPL", "b": "MSFT", "rho": -0.4})
    assert override.rho == -0.4
    with pytest.raises(ValidationError):
        CorrOverride.model_validate({"a": "AAPL", "b": "MSFT", "rho": 1.5})


def test_distribution_and_jump_bounds() -> None:
    jump = JumpParams()
    assert jump.lam == 0.5
    with pytest.raises(ValidationError):
        JumpParams(lam=-0.1)

    distribution = Distribution(kind="student_t", df=8, tail_mixing="daily")
    assert distribution.kind == "student_t"
    assert distribution.df == 8
    assert distribution.tail_mixing == "daily"

    with pytest.raises(ValidationError):
        Distribution(df=2.0)
    with pytest.raises(ValidationError):
        Distribution(kind="unknown")  # type: ignore[arg-type]


def test_sim_config_defaults() -> None:
    config = SimConfig()
    assert config.n_paths == 1_000_000
    assert config.n_steps == 252
    assert config.initial_value == 100_000.0
    assert config.dtype == "float32"
    assert config.distribution.kind == "gaussian"

    other = SimConfig()
    assert config.distribution is not other.distribution


def test_market_model_derived_fields() -> None:
    corr = np.array([[1.0, 0.25], [0.25, 1.0]], dtype=np.float64)
    sigma = np.array([0.2, 0.1], dtype=np.float64)
    market = MarketModel(
        tickers=("AAPL", "MSFT"),
        weights=np.array([0.6, 0.4], dtype=np.float64),
        mu=np.array([0.07, 0.04], dtype=np.float64),
        sigma=sigma,
        corr=corr,
    )

    assert market.n_assets == 2
    assert np.allclose(market.price_gap, np.zeros(2))
    assert np.allclose(market.cov, corr * np.outer(sigma, sigma))
