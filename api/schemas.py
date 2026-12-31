"""Pydantic v2 response and error models for the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    """Error detail envelope per Section 9.8."""

    code: Literal[
        "VALIDATION",
        "DATA_UNAVAILABLE",
        "WORK_LIMIT",
        "GPU_BUSY",
        "OUT_OF_MEMORY",
        "LLM_UNAVAILABLE",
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
