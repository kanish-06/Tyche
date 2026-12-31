"""Shared Pydantic input models used by the engine, API and copilot."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class JumpParams(BaseModel):
    """Parameters of the Merton jump-diffusion overlay."""

    lam: float = Field(0.5, ge=0, le=10)
    mu_j: float = Field(-0.10, ge=-0.5, le=0.5)
    sigma_j: float = Field(0.08, ge=0, le=0.5)


class Distribution(BaseModel):
    """Return distribution selection and its parameters."""

    kind: Literal["gaussian", "student_t", "jump"] = "gaussian"
    df: float = Field(5, gt=2, le=100)
    tail_mixing: Literal["path", "daily"] = "path"
    jump: JumpParams = Field(default_factory=lambda: JumpParams.model_validate({}))


class SimulationRequest(BaseModel):
    """Validated portfolio simulation request."""

    model_config = ConfigDict(extra="forbid")

    tickers: list[str] = Field(min_length=1, max_length=20)
    weights: list[float]
    initial_value: float = Field(100_000, gt=0)
    horizon_days: int = Field(252, ge=1, le=2520)
    n_paths: int = Field(1_000_000, ge=1_000, le=10_000_000)
    distribution: Distribution = Field(default_factory=lambda: Distribution.model_validate({}))
    drift_mode: Literal["shrunk", "historical", "risk_free"] = "shrunk"
    precision: Literal["float32", "float64"] = "float32"
    device: Literal["auto", "gpu", "cpu"] = "auto"
    seed: int = Field(42, ge=0)
    rebalance_every: int | None = Field(None, ge=1)
    put_strike_pct: float | None = Field(None, gt=0, le=1.2)
    ruin_threshold: float = Field(0.5, gt=0, lt=1)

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


class Target(BaseModel):
    """Target selector for a stress shock."""

    scope: Literal["all", "ticker", "sector"] = "all"
    value: str | None = None


class AssetShock(BaseModel):
    """Price, drift and volatility shock applied to matching target assets."""

    target: Target
    price_shock: float = Field(0, ge=-0.9, le=1.0)
    drift_shift: float = Field(0, ge=-1, le=1)
    vol_mult: float = Field(1, ge=0.25, le=5)


class CorrOverride(BaseModel):
    """Pairwise correlation override."""

    a: str
    b: str
    rho: float = Field(ge=-1, le=1)


class ShockSpec(BaseModel):
    """Validated stress scenario specification."""

    model_config = ConfigDict(extra="forbid")

    shocks: list[AssetShock] = Field(default_factory=list, max_length=20)
    shock_path: Literal["instant", "gradual"] = "gradual"
    corr_blend: float = Field(0, ge=0, le=1)
    corr_overrides: list[CorrOverride] = Field(default_factory=list, max_length=20)
    horizon_days: int | None = Field(None, ge=1, le=2520)
    distribution: Distribution | None = None
    assumptions: list[str] = Field(default_factory=list, max_length=8)
    unsupported: list[str] = Field(default_factory=list, max_length=8)
