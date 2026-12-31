"""Price, drift, volatility and correlation stress shocks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from engine.correlation import (
    MAX_REPAIR_DISTANCE,
    blend_correlation,
    repair_correlation,
)
from engine.models import AssetShock, ShockSpec
from engine.types import MarketModel

DEFAULT_N_STEPS = 252
MIN_PRICE_SHOCK = -0.9
MAX_PRICE_SHOCK = 1.0
MIN_DRIFT_SHIFT = -1.0
MAX_DRIFT_SHIFT = 1.0
MIN_VOL_MULT = 0.25
MAX_VOL_MULT = 5.0


class ShockValidationError(ValueError):
    """Raised when a stress shock cannot be applied to a market model."""


class HasTickerSector(Protocol):
    """Protocol for ticker metadata carrying a sector label."""

    ticker: str
    sector: str


@dataclass(frozen=True, slots=True)
class TickerInfo:
    """Minimal ticker metadata used to resolve sector-targeted shocks."""

    ticker: str
    sector: str
    weight: float | None = None


@dataclass(slots=True)
class AppliedShock:
    """Correlation metadata and warnings produced by applying a shock."""

    corr: NDArray[np.float64]
    psd_repaired: bool
    repair_distance: float
    warnings: list[str] = field(default_factory=list)


TickersInfo = Mapping[str, str] | Sequence[HasTickerSector]


def _sector_map(tickers_info: TickersInfo | None) -> dict[str, str] | None:
    """Normalize ticker metadata into a ticker-to-sector mapping."""
    if tickers_info is None:
        return None
    if isinstance(tickers_info, Mapping):
        return {str(ticker): str(sector) for ticker, sector in tickers_info.items()}
    return {item.ticker: item.sector for item in tickers_info}


def _target_indices(
    asset_shock: AssetShock,
    market: MarketModel,
    ticker_index: dict[str, int],
    sectors: dict[str, str] | None,
) -> list[int]:
    """Resolve one shock target to matching asset indices."""
    target = asset_shock.target
    if target.scope == "all":
        return list(range(market.n_assets))
    if target.value is None or target.value == "":
        raise ShockValidationError(f"Target scope '{target.scope}' requires a non-empty value.")
    if target.scope == "ticker":
        if target.value not in ticker_index:
            raise ShockValidationError(f"Unknown ticker in shock target: {target.value}.")
        return [ticker_index[target.value]]
    if sectors is None:
        raise ShockValidationError("tickers_info is required to resolve sector-targeted shocks.")
    matches = [
        index for index, ticker in enumerate(market.tickers) if sectors.get(ticker) == target.value
    ]
    if not matches:
        raise ShockValidationError(f"No assets match sector shock target: {target.value}.")
    return matches


def _validate_totals(
    market: MarketModel,
    price_total: NDArray[np.float64],
    drift_total: NDArray[np.float64],
    vol_mult_total: NDArray[np.float64],
) -> None:
    """Reject composed totals outside the AssetShock bounds instead of clipping."""
    for index, ticker in enumerate(market.tickers):
        price = float(price_total[index])
        drift = float(drift_total[index])
        vol_mult = float(vol_mult_total[index])
        if not math.isfinite(price) or price < MIN_PRICE_SHOCK or price > MAX_PRICE_SHOCK:
            raise ShockValidationError(
                f"Total price_shock for {ticker} is {price:.6f}, outside "
                f"[{MIN_PRICE_SHOCK}, {MAX_PRICE_SHOCK}]."
            )
        if not math.isfinite(drift) or drift < MIN_DRIFT_SHIFT or drift > MAX_DRIFT_SHIFT:
            raise ShockValidationError(
                f"Total drift_shift for {ticker} is {drift:.6f}, outside "
                f"[{MIN_DRIFT_SHIFT}, {MAX_DRIFT_SHIFT}]."
            )
        if not math.isfinite(vol_mult) or vol_mult < MIN_VOL_MULT or vol_mult > MAX_VOL_MULT:
            raise ShockValidationError(
                f"Total vol_mult for {ticker} is {vol_mult:.6f}, outside "
                f"[{MIN_VOL_MULT}, {MAX_VOL_MULT}]."
            )


def _apply_correlation_shock(
    market: MarketModel,
    shock: ShockSpec,
    ticker_index: dict[str, int],
) -> tuple[NDArray[np.float64], bool, float, list[str]]:
    """Apply correlation blending/overrides and repair the result if needed."""
    candidate = np.array(market.corr, dtype=np.float64, copy=True)
    if shock.corr_blend > 0.0:
        candidate = blend_correlation(candidate, shock.corr_blend)
    for override in shock.corr_overrides:
        if override.a == override.b:
            raise ShockValidationError(
                f"Correlation override endpoints must be distinct: {override.a}."
            )
        if override.a not in ticker_index:
            raise ShockValidationError(f"Unknown ticker in correlation override: {override.a}.")
        if override.b not in ticker_index:
            raise ShockValidationError(f"Unknown ticker in correlation override: {override.b}.")
        i = ticker_index[override.a]
        j = ticker_index[override.b]
        candidate[i, j] = override.rho
        candidate[j, i] = override.rho

    repaired = repair_correlation(candidate, max_repair_distance=MAX_REPAIR_DISTANCE)
    warnings: list[str] = []
    if repaired.psd_repaired:
        warnings.append(
            "Correlation matrix was repaired to the nearest positive-semidefinite "
            f"matrix (repair_distance={repaired.repair_distance:.6f})."
        )
    return repaired.corr, repaired.psd_repaired, repaired.repair_distance, warnings


def apply_shock(
    market: MarketModel,
    shock: ShockSpec,
    tickers_info: TickersInfo | None = None,
    n_steps: int = DEFAULT_N_STEPS,
) -> tuple[MarketModel, AppliedShock]:
    """Apply a stress shock and return the shocked market plus repair metadata.

    Matching targets compose in order: ``price_shock`` and ``drift_shift`` add,
    while ``vol_mult`` multiplies. Composed totals are validated against the
    ``AssetShock`` bounds and never clipped. Instant price shocks populate
    ``price_gap``; gradual price shocks add ``ln(1 + s_i) / T`` to every step
    through ``log_shift``. Correlation overrides are always passed through the
    nearest-correlation repair guardrail.
    """
    if n_steps < 1:
        raise ShockValidationError("n_steps must be at least 1.")
    effective_steps = shock.horizon_days if shock.horizon_days is not None else n_steps
    if effective_steps < 1:
        raise ShockValidationError("n_steps must be at least 1.")

    ticker_index = {ticker: index for index, ticker in enumerate(market.tickers)}
    sectors = _sector_map(tickers_info)
    n_assets = market.n_assets
    price_total = np.zeros(n_assets, dtype=np.float64)
    drift_total = np.zeros(n_assets, dtype=np.float64)
    vol_mult_total = np.ones(n_assets, dtype=np.float64)

    for asset_shock in shock.shocks:
        for index in _target_indices(asset_shock, market, ticker_index, sectors):
            price_total[index] += asset_shock.price_shock
            drift_total[index] += asset_shock.drift_shift
            vol_mult_total[index] *= asset_shock.vol_mult

    _validate_totals(market, price_total, drift_total, vol_mult_total)

    if shock.shock_path == "instant":
        price_gap = price_total.copy()
        log_shift = np.zeros(n_assets, dtype=np.float64)
    else:
        price_gap = np.zeros(n_assets, dtype=np.float64)
        log_shift = np.log1p(price_total) / float(effective_steps)

    corr, psd_repaired, repair_distance, warnings = _apply_correlation_shock(
        market,
        shock,
        ticker_index,
    )
    shocked = MarketModel(
        tickers=market.tickers,
        weights=np.array(market.weights, dtype=np.float64, copy=True),
        mu=np.array(market.mu, dtype=np.float64, copy=True) + drift_total,
        sigma=np.array(market.sigma, dtype=np.float64, copy=True) * vol_mult_total,
        corr=corr,
        price_gap=price_gap,
        log_shift=log_shift,
    )
    applied = AppliedShock(
        corr=np.array(corr, dtype=np.float64, copy=True),
        psd_repaired=psd_repaired,
        repair_distance=repair_distance,
        warnings=warnings,
    )
    return shocked, applied
