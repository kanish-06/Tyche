"""Simulation route: POST /simulate."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from fastapi import APIRouter, Request

from api.exceptions import (
    OutOfMemoryError,
    ValidationException,
    WorkLimitError,
)
from api.gpu_lock import acquire_gpu_lock
from api.schemas import (
    ComponentCVaRResponse,
    FanResponse,
    HistogramResponse,
    MetricsResponse,
    SimulateRequest,
    SimulateResponse,
    TelemetryResponse,
)
from engine import market_data
from engine.models import ShockSpec
from engine.run import simulate as engine_simulate
from engine.types import (
    DataSource,
    MarketModel,
    SimConfig,
    SimResult,
)

router = APIRouter()

# Single-thread executor for offloading synchronous simulation
_sim_executor: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    """Get or create the thread pool executor for simulation."""
    global _sim_executor
    if _sim_executor is None:
        _sim_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simulate")
    return _sim_executor


# Work limit constants (Section 9.1)
GPU_WORK_LIMIT = 2e10  # n_paths * horizon_days * n_assets
CPU_WORK_LIMIT = 1e9


def _estimate_device(config: SimConfig) -> Literal["gpu", "cpu"]:
    """Estimate whether the simulation will run on GPU or CPU."""
    # Match the logic in engine/backend.get_xp
    if config.device == "gpu":
        return "gpu"
    if config.device == "cpu":
        return "cpu"
    # device == "auto"
    try:
        import cupy as cp  # type: ignore[import-not-found]

        cp.cuda.runtime.getDeviceProperties(0)
        return "gpu"
    except Exception:
        return "cpu"


def _check_work_limit(config: SimConfig, market: MarketModel) -> None:
    """Check if the simulation exceeds the work limit for the target device."""
    n_assets = len(market.tickers)
    work = config.n_paths * config.n_steps * n_assets

    estimated_device = _estimate_device(config)
    limit = GPU_WORK_LIMIT if estimated_device == "gpu" else CPU_WORK_LIMIT

    if work > limit:
        raise WorkLimitError(
            f"Work estimate {work:.0e} exceeds limit {limit:.0e} for {estimated_device.upper()}",
            details={
                "n_paths": config.n_paths,
                "horizon_days": config.n_steps,
                "n_assets": n_assets,
                "estimated_work": work,
                "limit": limit,
                "device": estimated_device,
            },
        )


def _build_market_model(
    tickers: list[str],
    weights: list[float],
    result: market_data.MarketDataResult,
    drift_mode: str,
) -> MarketModel:
    """Build a MarketModel from fetch_market_data result."""
    return MarketModel(
        tickers=tuple(tickers),
        weights=np.array(weights, dtype=np.float64),
        mu=np.array(result.mu, dtype=np.float64),
        sigma=np.array(result.sigma, dtype=np.float64),
        corr=np.array(result.corr, dtype=np.float64),
    )


def _convert_request_to_engine(
    request: SimulateRequest,
    market_data_result: market_data.MarketDataResult,
) -> tuple[SimConfig, MarketModel, ShockSpec | None]:
    """Convert API request to engine config and market model."""
    # Build market model
    market = _build_market_model(
        tickers=request.tickers,
        weights=request.weights,
        result=market_data_result,
        drift_mode=request.drift_mode,
    )

    # Build simulation config
    config = SimConfig(
        n_paths=request.n_paths,
        n_steps=request.horizon_days,
        initial_value=request.initial_value,
        dtype=request.precision,
        device=request.device,
        seed=request.seed,
        drift_mode=request.drift_mode,
        distribution=request.distribution,
        rebalance_every=request.rebalance_every,
        put_strike_pct=request.put_strike_pct,
        ruin_threshold=request.ruin_threshold,
        risk_free_rate=market_data.DEFAULT_RISK_FREE_RATE,
    )

    # Pass shock through (already a ShockSpec from engine.models)
    shock = request.shock

    return config, market, shock


def _simulate_sync(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None,
    data_source: DataSource,
) -> SimulateResponse:
    """Synchronous simulation wrapper for thread pool execution."""
    result = engine_simulate(config, market, shock)

    # Override data_source with actual source from market data
    result = type(result)(
        run_id=result.run_id,
        data_source=data_source,
        metrics=result.metrics,
        fan=result.fan,
        histogram=result.histogram,
        drawdown_histogram=result.drawdown_histogram,
        telemetry=result.telemetry,
        warnings=result.warnings,
        corr=result.corr,
        psd_repaired=result.psd_repaired,
        repair_distance=result.repair_distance,
    )

    return _convert_sim_result_to_response(result)


def _convert_sim_result_to_response(result: SimResult) -> SimulateResponse:
    """Convert engine SimResult to API SimulateResponse."""
    return SimulateResponse(
        run_id=result.run_id,
        data_source=result.data_source,
        metrics=MetricsResponse(
            p10=result.metrics.p10,
            p50=result.metrics.p50,
            p90=result.metrics.p90,
            mean_terminal=result.metrics.mean_terminal,
            var_95=result.metrics.var_95,
            var_99=result.metrics.var_99,
            cvar_95=result.metrics.cvar_95,
            cvar_99=result.metrics.cvar_99,
            prob_loss=result.metrics.prob_loss,
            prob_ruin=result.metrics.prob_ruin,
            mdd_p50=result.metrics.mdd_p50,
            mdd_p95=result.metrics.mdd_p95,
            mdd_p99=result.metrics.mdd_p99,
            component_cvar_95=[
                ComponentCVaRResponse(name=c.name, value=c.value)
                for c in result.metrics.component_cvar_95
            ],
        ),
        fan=FanResponse(
            days=result.fan.days,
            p5=result.fan.p5,
            p10=result.fan.p10,
            p25=result.fan.p25,
            p50=result.fan.p50,
            p75=result.fan.p75,
            p90=result.fan.p90,
            p95=result.fan.p95,
            sample_paths=result.fan.sample_paths,
            paths_used=result.fan.paths_used,
        ),
        histogram=HistogramResponse(
            edges=result.histogram.edges.tolist(),
            counts=result.histogram.counts.tolist(),
        ),
        drawdown_histogram=HistogramResponse(
            edges=result.drawdown_histogram.edges.tolist(),
            counts=result.drawdown_histogram.counts.tolist(),
        ),
        telemetry=TelemetryResponse(
            device=result.telemetry.device,
            device_name=result.telemetry.device_name,
            elapsed_ms=result.telemetry.elapsed_ms,
            paths_per_sec=result.telemetry.paths_per_sec,
            peak_vram_mb=result.telemetry.peak_vram_mb,
            chunk_size=result.telemetry.chunk_size,
            n_chunks=result.telemetry.n_chunks,
            precision=result.telemetry.precision,
            seed=result.telemetry.seed,
            clipped_returns=result.telemetry.clipped_returns,
        ),
        warnings=result.warnings,
    )


@router.post("/simulate", response_model=SimulateResponse)
async def simulate(request: Request, body: SimulateRequest) -> SimulateResponse:
    """Run a portfolio Monte Carlo simulation.

    - Enforces work limits (Section 9.1)
    - Guards GPU with a single-slot semaphore (GPU_BUSY if contested)
    - Runs synchronous engine off the event loop
    - Maps OOM to OUT_OF_MEMORY (503)
    - Always releases GPU lock in finally block
    """
    run_id = getattr(request.state, "run_id", "unknown")

    # Fetch and calibrate market data first (this can run without GPU lock)
    try:
        market_result = market_data.fetch_market_data(
            tickers=body.tickers,
            years=3,  # Default years; could be made configurable
            drift_mode=body.drift_mode,
        )
    except market_data.TickerDataError as exc:
        from api.exceptions import DataUnavailableError

        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc
    except market_data.InsufficientHistoryError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.tickers, "min_observations": 252, "run_id": run_id},
        ) from exc
    except market_data.LiveFetchError as exc:
        from api.exceptions import DataUnavailableError

        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc
    except ValueError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc

    # Convert request to engine types
    try:
        config, market, shock = _convert_request_to_engine(body, market_result)
    except ValueError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc

    # Check work limit before acquiring GPU lock
    _check_work_limit(config, market)

    # Acquire GPU lock and run simulation
    async with acquire_gpu_lock(timeout=30.0):
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                _get_executor(),
                _simulate_sync,
                config,
                market,
                shock,
                market_result.source,
            )
        except MemoryError as exc:
            raise OutOfMemoryError(
                "Out of memory during simulation; try reducing n_paths or precision",
                details={
                    "n_paths": config.n_paths,
                    "horizon_days": config.n_steps,
                    "n_assets": len(market.tickers),
                    "precision": config.dtype,
                    "run_id": run_id,
                },
            ) from exc
        except Exception as exc:
            # Check if it's a CuPy OOM error
            exc_name = type(exc).__name__
            if "OutOfMemoryError" in exc_name or "OOM" in exc_name:
                raise OutOfMemoryError(
                    "GPU out of memory during simulation; try reducing n_paths or precision",
                    details={
                        "n_paths": config.n_paths,
                        "horizon_days": config.n_steps,
                        "n_assets": len(market.tickers),
                        "precision": config.dtype,
                        "run_id": run_id,
                    },
                ) from exc
            raise

    return response
