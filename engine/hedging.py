"""Protective-put pricing and payoff application."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any

import numpy as np

_SQRT_TWO = math.sqrt(2.0)


def _normal_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(value / _SQRT_TWO))


def price_protective_put(
    spot: float,
    strike: float,
    tau: float,
    sigma: float,
    *,
    risk_free_rate: float = 0.0,
) -> float:
    """Price a European put with Black-Scholes using baseline volatility.

    ``sigma`` is the annualized volatility of the portfolio value. Callers
    price the protective put with pre-shock baseline volatility because the
    option is purchased before any stress scenario is applied.
    """
    if not math.isfinite(spot) or spot <= 0.0:
        raise ValueError("spot must be positive and finite.")
    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be positive and finite.")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be positive and finite.")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be non-negative and finite.")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")
    if sigma == 0.0:
        return max(strike * math.exp(-risk_free_rate * tau) - spot, 0.0)

    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(spot / strike) + (risk_free_rate + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    price = strike * math.exp(-risk_free_rate * tau) * _normal_cdf(-d2) - spot * _normal_cdf(-d1)
    return max(price, 0.0)


def apply_protective_put(
    terminal_value: Any,
    *,
    strike: float,
    premium: float,
    tau: float,
    risk_free_rate: float = 0.0,
    xp: ModuleType | None = None,
) -> Any:
    """Apply the vectorized protective-put payoff to terminal portfolio values.

    Computes ``V_T + max(K - V_T, 0) - P * exp(r * tau)``. The premium is
    compounded to maturity at the risk-free rate. Path metrics such as max
    drawdown and ruin probability are intentionally computed on the unhedged
    paths elsewhere; only terminal metrics use this adjusted value.
    """
    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be positive and finite.")
    if not math.isfinite(premium) or premium < 0.0:
        raise ValueError("premium must be non-negative and finite.")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be positive and finite.")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")
    resolved = xp if xp is not None else np
    values = resolved.asarray(terminal_value, dtype=resolved.float64)
    payoff = resolved.maximum(strike - values, 0.0)
    cost = premium * math.exp(risk_free_rate * tau)
    return values + payoff - cost
