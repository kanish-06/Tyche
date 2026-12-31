"""Stress test route: POST /stress-test."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import APIRouter, Request

from api.exceptions import OutOfMemoryError, ValidationException, WorkLimitError
from api.gpu_lock import acquire_gpu_lock
from api.schemas import (
    AppliedShockResponse,
    DeltasResponse,
    SimulateRequest,
    SimulateResponse,
    StressTestRequest,
    StressTestResponse,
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
_stress_executor: ThreadPoolExecutor | None = None


def _get_stress_executor() -> ThreadPoolExecutor:
    """Get or create the thread pool executor for stress test simulation."""
    global _stress_executor
    if _stress_executor is None:
        _stress_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stress-test")
    return _stress_executor


# Work limit constants (Section 9.1)
GPU_WORK_LIMIT = 2e10  # n_paths * horizon_days * n_assets
CPU_WORK_LIMIT = 1e9


def _estimate_device(config: SimConfig) -> str:
    """Estimate whether the simulation will run on GPU or CPU."""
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
    from api.schemas import (
        ComponentCVaRResponse,
        FanResponse,
        HistogramResponse,
        MetricsResponse,
        TelemetryResponse,
    )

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


@router.post("/stress-test", response_model=StressTestResponse)
async def stress_test(request: Request, body: StressTestRequest) -> StressTestResponse:
    """Run a portfolio stress test: baseline and stressed simulations.

    - Enforces work limits (Section 9.1)
    - Guards GPU with a single-slot semaphore (GPU_BUSY if contested)
    - Runs synchronous engine off the event loop
    - Maps OOM to OUT_OF_MEMORY (503)
    - Always releases GPU lock in finally block
    - Both runs share seed, N, horizon and device
    - Returns deltas = stressed - baseline
    - Returns applied shock correlation metadata
    """
    run_id = getattr(request.state, "run_id", "unknown")

    # Fetch and calibrate market data once (this can run without GPU lock)
    try:
        market_result = market_data.fetch_market_data(
            tickers=body.base.tickers,
            years=3,  # Default years; could be made configurable
            drift_mode=body.base.drift_mode,
        )
    except market_data.TickerDataError as exc:
        from api.exceptions import DataUnavailableError

        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.base.tickers, "run_id": run_id},
        ) from exc
    except market_data.InsufficientHistoryError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.base.tickers, "min_observations": 252, "run_id": run_id},
        ) from exc
    except market_data.LiveFetchError as exc:
        from api.exceptions import DataUnavailableError

        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.base.tickers, "run_id": run_id},
        ) from exc
    except ValueError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.base.tickers, "run_id": run_id},
        ) from exc

    # Convert base request to engine types
    try:
        base_config, base_market, _ = _convert_request_to_engine(body.base, market_result)
    except ValueError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.base.tickers, "run_id": run_id},
        ) from exc

    # Check work limit before acquiring GPU lock (same for both runs)
    _check_work_limit(base_config, base_market)

    # Acquire GPU lock and run both simulations sequentially
    async with acquire_gpu_lock(timeout=30.0):
        try:
            # Run baseline simulation (no shock)
            baseline_response = await asyncio.get_event_loop().run_in_executor(
                _get_stress_executor(),
                _simulate_sync,
                base_config,
                base_market,
                None,  # No shock for baseline
                market_result.source,
            )

            # Run stressed simulation (with shock)
            stressed_response = await asyncio.get_event_loop().run_in_executor(
                _get_stress_executor(),
                _simulate_sync,
                base_config,
                base_market,
                body.shock,
                market_result.source,
            )
        except MemoryError as exc:
            raise OutOfMemoryError(
                "Out of memory during stress test; try reducing n_paths or precision",
                details={
                    "n_paths": base_config.n_paths,
                    "horizon_days": base_config.n_steps,
                    "n_assets": len(base_market.tickers),
                    "precision": base_config.dtype,
                    "run_id": run_id,
                },
            ) from exc
        except Exception as exc:
            # Check if it's a CuPy OOM error
            exc_name = type(exc).__name__
            if "OutOfMemoryError" in exc_name or "OOM" in exc_name:
                raise OutOfMemoryError(
                    "GPU out of memory during stress test; try reducing n_paths or precision",
                    details={
                        "n_paths": base_config.n_paths,
                        "horizon_days": base_config.n_steps,
                        "n_assets": len(base_market.tickers),
                        "precision": base_config.dtype,
                        "run_id": run_id,
                    },
                ) from exc
            raise

    # Compute deltas = stressed - baseline
    deltas = DeltasResponse(
        var_95=stressed_response.metrics.var_95 - baseline_response.metrics.var_95,
        cvar_95=stressed_response.metrics.cvar_95 - baseline_response.metrics.cvar_95,
        prob_loss=stressed_response.metrics.prob_loss - baseline_response.metrics.prob_loss,
        p50=stressed_response.metrics.p50 - baseline_response.metrics.p50,
    )

    # Get applied shock correlation metadata from the stressed run's engine result
    # We need to re-run the shock application to get the applied correlation
    # Note: The SimResult from engine includes corr, psd_repaired, repair_distance
    # when a shock is applied. We can extract this from the stressed response.
    # However, the API response doesn't include these fields directly.
    # We need to compute them here by applying the shock to the market model.
    from engine.shocks import apply_shock

    _, applied = apply_shock(
        base_market,
        body.shock,
        n_steps=base_config.n_steps,
    )

    applied_response = AppliedShockResponse(
        corr=applied.corr.tolist(),
        psd_repaired=applied.psd_repaired,
        repair_distance=applied.repair_distance,
    )

    return StressTestResponse(
        baseline=baseline_response,
        stressed=stressed_response,
        deltas=deltas,
        applied=applied_response,
    )
