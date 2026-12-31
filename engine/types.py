"""Core engine dataclasses: simulation configuration, market model and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.backend import Device
from engine.models import Distribution

DataSource = Literal["live", "cache", "stale_cache", "synthetic"]
Precision = Literal["float32", "float64"]
DriftMode = Literal["shrunk", "historical", "risk_free"]


@dataclass(slots=True)
class SimConfig:
    """Configuration for a single Monte Carlo simulation run."""

    n_paths: int = 1_000_000
    n_steps: int = 252
    initial_value: float = 100_000.0
    dtype: Precision = "float32"
    device: Device = "auto"
    seed: int = 42
    drift_mode: DriftMode = "shrunk"
    distribution: Distribution = field(default_factory=lambda: Distribution.model_validate({}))
    rebalance_every: int | None = None
    put_strike_pct: float | None = None
    ruin_threshold: float = 0.5
    risk_free_rate: float = 0.04

    @property
    def horizon_days(self) -> int:
        """Return the horizon in trading days."""
        return self.n_steps


@dataclass(slots=True)
class MarketModel:
    """Calibrated multi-asset market parameters used by the engine."""

    tickers: tuple[str, ...]
    weights: NDArray[np.float64]
    mu: NDArray[np.float64]
    sigma: NDArray[np.float64]
    corr: NDArray[np.float64]
    price_gap: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    log_shift: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    def __post_init__(self) -> None:
        """Validate array shapes and default optional per-step fields to zeros."""
        n_assets = len(self.tickers)
        if n_assets == 0:
            raise ValueError("MarketModel requires at least one ticker.")
        for name, values in (
            ("weights", self.weights),
            ("mu", self.mu),
            ("sigma", self.sigma),
        ):
            if values.shape != (n_assets,):
                raise ValueError(f"{name} must have shape ({n_assets},).")
        if self.corr.shape != (n_assets, n_assets):
            raise ValueError(f"corr must have shape ({n_assets}, {n_assets}).")
        for name in ("price_gap", "log_shift"):
            values = getattr(self, name)
            if values.size == 0:
                setattr(self, name, np.zeros(n_assets, dtype=np.float64))
            elif values.shape != (n_assets,):
                raise ValueError(f"{name} must have shape ({n_assets},).")

    @property
    def n_assets(self) -> int:
        """Return the number of assets in the market."""
        return len(self.tickers)

    @property
    def cov(self) -> NDArray[np.float64]:
        """Return the covariance matrix ``D R D``."""
        return self.corr * np.outer(self.sigma, self.sigma)


@dataclass(slots=True)
class ComponentCVaR:
    """Risk contribution of one portfolio component."""

    name: str
    value: float


@dataclass(slots=True)
class RiskMetrics:
    """Aggregated risk metrics for a simulation run."""

    p10: float
    p50: float
    p90: float
    mean_terminal: float | None
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    prob_loss: float
    prob_ruin: float
    mdd_p50: float
    mdd_p95: float
    mdd_p99: float
    component_cvar_95: list[ComponentCVaR] = field(default_factory=list)


@dataclass(slots=True)
class FanData:
    """Percentile fan chart data for the first paths of a run."""

    days: list[int]
    p5: list[float]
    p10: list[float]
    p25: list[float]
    p50: list[float]
    p75: list[float]
    p90: list[float]
    p95: list[float]
    sample_paths: list[list[float]]
    paths_used: int


@dataclass(slots=True)
class Histogram:
    """Binned distribution data for loss or drawdown."""

    edges: NDArray[np.float64]
    counts: NDArray[np.int64]


@dataclass(slots=True)
class Telemetry:
    """Runtime and environment telemetry for a simulation run."""

    device: Literal["gpu", "cpu"]
    device_name: str
    elapsed_ms: float
    paths_per_sec: float
    peak_vram_mb: float
    chunk_size: int
    n_chunks: int
    precision: Precision
    seed: int
    clipped_returns: int


@dataclass(slots=True)
class SimResult:
    """Full result of a simulation run with metrics, charts and telemetry."""

    run_id: str
    data_source: DataSource
    metrics: RiskMetrics
    fan: FanData
    histogram: Histogram
    drawdown_histogram: Histogram
    telemetry: Telemetry
    warnings: list[str] = field(default_factory=list)
    corr: NDArray[np.float64] | None = None
    psd_repaired: bool = False
    repair_distance: float = 0.0
