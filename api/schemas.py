"""Pydantic v2 response and error models for the API."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from engine.models import Distribution, ShockSpec


class ErrorBody(BaseModel):
    """Error detail envelope per Section 9.8."""

    code: Literal[
        "VALIDATION",
        "DATA_UNAVAILABLE",
        "WORK_LIMIT",
        "GPU_BUSY",
        "OUT_OF_MEMORY",
        "LLM_UNAVAILABLE",
        "NOT_FOUND",
        "INTERNAL",
    ]
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Standard error response wrapper."""

    error: ErrorBody


class HealthResponse(BaseModel):
    """GET /health response per Section 9.2."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    gpu_available: bool
    device_name: str
    cuda_version: str
    vram_total_mb: int
    vram_free_mb: int
    cupy_version: str


class FetchDataRequest(BaseModel):
    """POST /portfolio/fetch-data request per Section 9.3."""

    model_config = ConfigDict(extra="forbid")

    tickers: list[str] = Field(min_length=1, max_length=20)
    years: int = Field(3, ge=1)
    drift_mode: Literal["shrunk", "historical", "risk_free"] = "shrunk"


class FetchDataResponse(BaseModel):
    """POST /portfolio/fetch-data response per Section 9.3."""

    model_config = ConfigDict(extra="forbid")

    tickers: list[str]
    source: Literal["live", "cache", "stale_cache", "synthetic"]
    start: str
    end: str
    n_obs: int
    mu: list[float]
    sigma: list[float]
    corr: list[list[float]]
    cov: list[list[float]]
    sectors: list[str]
    warnings: list[str]


class SimulateRequest(BaseModel):
    """POST /simulate request per Section 9.4.

    Combines the shared SimulationRequest with an optional ShockSpec.
    """

    model_config = ConfigDict(extra="forbid")

    # Embed the shared SimulationRequest fields
    tickers: list[str] = Field(min_length=1, max_length=20)
    weights: list[float]
    initial_value: float = Field(100_000, gt=0)
    horizon_days: int = Field(252, ge=1, le=2520)
    n_paths: int = Field(1_000_000, ge=1_000, le=10_000_000)
    distribution: Distribution = Field(
        default_factory=lambda: Distribution(kind="gaussian", df=5, tail_mixing="path")
    )
    drift_mode: Literal["shrunk", "historical", "risk_free"] = "shrunk"
    precision: Literal["float32", "float64"] = "float32"
    device: Literal["auto", "gpu", "cpu"] = "auto"
    seed: int = Field(42, ge=0)
    rebalance_every: int | None = Field(None, ge=1)
    put_strike_pct: float | None = Field(None, gt=0, le=1.2)
    ruin_threshold: float = Field(0.5, gt=0, lt=1)

    # Optional shock specification
    shock: ShockSpec | None = None

    @model_validator(mode="after")
    def check_portfolio(self) -> Self:
        """Ensure tickers are unique, weights align and weights sum to one."""
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("tickers must be unique")
        if len(self.weights) != len(self.tickers):
            raise ValueError("weights and tickers must have the same length")
        if any(weight < 0 for weight in self.weights):
            raise ValueError("weights must be non-negative")
        if abs(sum(self.weights) - 1) > 1e-6:
            raise ValueError("weights must sum to 1")
        return self


class ComponentCVaRResponse(BaseModel):
    """Component CVaR entry in simulate response."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float


class MetricsResponse(BaseModel):
    """Risk metrics response per Section 9.4."""

    model_config = ConfigDict(extra="forbid")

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
    component_cvar_95: list[ComponentCVaRResponse]


class FanResponse(BaseModel):
    """Fan chart response per Section 9.4."""

    model_config = ConfigDict(extra="forbid")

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


class HistogramResponse(BaseModel):
    """Histogram response per Section 9.4."""

    model_config = ConfigDict(extra="forbid")

    edges: list[float]
    counts: list[int]


class TelemetryResponse(BaseModel):
    """Telemetry response per Section 9.4."""

    model_config = ConfigDict(extra="forbid")

    device: Literal["gpu", "cpu"]
    device_name: str
    elapsed_ms: float
    paths_per_sec: float
    peak_vram_mb: float
    chunk_size: int
    n_chunks: int
    precision: Literal["float32", "float64"]
    seed: int
    clipped_returns: int


class SimulateResponse(BaseModel):
    """POST /simulate response per Section 9.4."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    data_source: Literal["live", "cache", "stale_cache", "synthetic"]
    metrics: MetricsResponse
    fan: FanResponse
    histogram: HistogramResponse
    drawdown_histogram: HistogramResponse
    telemetry: TelemetryResponse
    warnings: list[str]


class DeltasResponse(BaseModel):
    """Delta metrics between stressed and baseline runs per Section 9.5."""

    model_config = ConfigDict(extra="forbid")

    var_95: float
    cvar_95: float
    prob_loss: float
    p50: float


class AppliedShockResponse(BaseModel):
    """Applied shock correlation metadata per Section 9.5."""

    model_config = ConfigDict(extra="forbid")

    corr: list[list[float]]
    psd_repaired: bool
    repair_distance: float


class StressTestRequest(BaseModel):
    """POST /stress-test request per Section 9.5."""

    model_config = ConfigDict(extra="forbid")

    base: SimulateRequest
    shock: ShockSpec


class StressTestResponse(BaseModel):
    """POST /stress-test response per Section 9.5."""

    model_config = ConfigDict(extra="forbid")

    baseline: SimulateResponse
    stressed: SimulateResponse
    deltas: DeltasResponse
    applied: AppliedShockResponse


class BenchmarkResultEntry(BaseModel):
    """Single benchmark result entry."""

    model_config = ConfigDict(extra="forbid")

    n_paths: int
    paths_label: str
    cpu_seconds: float | None
    cpu_measurements_seconds: list[float]
    cpu_measured_runs: int
    cpu_single_run: bool
    cpu_skipped: bool
    gpu_seconds: float
    gpu_measurements_seconds: list[float]
    gpu_measured_runs: int
    speedup: float | None
    gpu_paths_per_sec: float
    peak_vram_mib: float
    gpu_chunk_size: int
    gpu_n_chunks: int


class BenchmarkEnvironment(BaseModel):
    """Benchmark environment metadata."""

    model_config = ConfigDict(extra="forbid")

    gpu_name: str
    gpu_driver: str
    cupy_version: str
    cuda_version: str
    cpu_name: str
    blas_threads: int
    blas_library: str
    numpy_version: str
    python_version: str
    platform: str


class BenchmarkSettings(BaseModel):
    """Benchmark settings used for the run."""

    model_config = ConfigDict(extra="forbid")

    n_assets: int
    n_steps: int
    dtype: str
    seed: int
    initial_value: float
    warmup_runs: int
    measured_runs: int
    slow_cpu_single_run: bool
    skip_slow: bool


class BenchmarkResponse(BaseModel):
    """GET /benchmark response per Section 9.6."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    timestamp: str
    environment: BenchmarkEnvironment
    settings: BenchmarkSettings
    results: list[BenchmarkResultEntry]
    markdown: str
