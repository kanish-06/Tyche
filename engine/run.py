"""Public simulation runner with one-block chunks and metric aggregation."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from engine.backend import get_device_info, get_xp
from engine.hedging import apply_protective_put, price_protective_put
from engine.kernel import (
    TRADING_DAYS_PER_YEAR,
    ChunkResult,
    FanRecorder,
    GaussianReturnSampler,
    JumpDiffusionReturnSampler,
    ReturnSampler,
    StudentTReturnSampler,
    run_chunk,
)
from engine.metrics import (
    component_cvar,
    compute_risk_metrics,
    drawdown_histogram,
    loss_histogram,
    summarize_fan,
)
from engine.models import ShockSpec
from engine.noise import BLOCK_SIZE
from engine.shocks import AppliedShock, apply_shock
from engine.types import MarketModel, Precision, SimConfig, SimResult, Telemetry

_BYTES_PER_MIB = 1024.0 * 1024.0
_MILLISECONDS_PER_SECOND = 1000.0


@dataclass(slots=True)
class SimulationOutput:
    """Raw per-path simulation output before metrics aggregation."""

    terminal_value: Any
    max_drawdown: Any
    min_value_ratio: Any
    pnl: NDArray[np.float64]
    fan: FanRecorder
    n_chunks: int
    chunk_size: int
    clipped_returns: int
    applied: AppliedShock | None = None


def _pnl_to_host(xp: ModuleType, pnl: Any) -> NDArray[np.float64]:
    """Copy one chunk's per-asset PnL to a host float64 array."""
    values = pnl if xp is np else xp.asnumpy(pnl)
    return cast(NDArray[np.float64], np.asarray(values, dtype=np.float64))


def _prepare_run(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None,
) -> tuple[SimConfig, MarketModel, AppliedShock | None]:
    """Apply optional shock overrides and return the effective run inputs."""
    if shock is None:
        return config, market, None
    effective_config = replace(
        config,
        n_steps=shock.horizon_days if shock.horizon_days is not None else config.n_steps,
        distribution=(
            shock.distribution if shock.distribution is not None else config.distribution
        ),
    )
    shocked_market, applied = apply_shock(
        market,
        shock,
        n_steps=effective_config.n_steps,
    )
    return effective_config, shocked_market, applied


def _run_prepared(
    config: SimConfig,
    market: MarketModel,
    applied: AppliedShock | None = None,
) -> SimulationOutput:
    """Run a full simulation for already-prepared config and market inputs."""
    if config.n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    if config.n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    kind = config.distribution.kind

    xp = get_xp(config.device)
    backend_dtype = getattr(xp, config.dtype)
    terminal_value = xp.empty(config.n_paths, dtype=backend_dtype)
    max_drawdown = xp.empty(config.n_paths, dtype=backend_dtype)
    min_value_ratio = xp.empty(config.n_paths, dtype=backend_dtype)
    pnl = np.empty((config.n_paths, market.n_assets), dtype=np.float64)
    fan = FanRecorder(
        xp,
        n_steps=config.n_steps,
        n_paths=config.n_paths,
        dtype=config.dtype,
    )

    n_chunks = (config.n_paths + BLOCK_SIZE - 1) // BLOCK_SIZE
    clipped_returns = 0
    for block_id in range(n_chunks):
        offset = block_id * BLOCK_SIZE
        batch_size = min(BLOCK_SIZE, config.n_paths - offset)
        sampler: ReturnSampler
        if kind == "gaussian":
            sampler = GaussianReturnSampler(
                xp,
                config,
                market,
                block_id=block_id,
                batch_size=batch_size,
            )
        elif kind == "student_t":
            sampler = StudentTReturnSampler(
                xp,
                config,
                market,
                block_id=block_id,
                batch_size=batch_size,
            )
        else:
            sampler = JumpDiffusionReturnSampler(
                xp,
                config,
                market,
                block_id=block_id,
                batch_size=batch_size,
            )
        fan.begin_chunk(offset, batch_size)
        chunk: ChunkResult = run_chunk(xp, config, market, sampler, fan, batch_size)
        end = offset + batch_size
        terminal_value[offset:end] = chunk.terminal_value
        max_drawdown[offset:end] = chunk.max_drawdown
        min_value_ratio[offset:end] = chunk.min_value_ratio
        pnl[offset:end] = _pnl_to_host(xp, chunk.pnl)
        clipped_returns += sampler.clipped_returns

    return SimulationOutput(
        terminal_value=terminal_value,
        max_drawdown=max_drawdown,
        min_value_ratio=min_value_ratio,
        pnl=pnl,
        fan=fan,
        n_chunks=n_chunks,
        chunk_size=BLOCK_SIZE,
        clipped_returns=clipped_returns,
        applied=applied,
    )


def run_simulation(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None = None,
) -> SimulationOutput:
    """Run a full simulation using one-block chunks and return raw paths."""
    effective_config, effective_market, applied = _prepare_run(config, market, shock)
    return _run_prepared(effective_config, effective_market, applied)


def simulate(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None = None,
) -> SimResult:
    """Run a full simulation and return aggregated metrics and telemetry.

    When ``config.put_strike_pct`` is set, terminal metrics and the loss
    histogram use the protective-put payoff priced with pre-shock baseline
    portfolio volatility. Max drawdown, ruin probability, drawdown histogram
    and the fan chart remain unhedged path metrics and a warning labels that.
    """
    started = time.perf_counter()
    baseline_market = market
    config, market, applied = _prepare_run(config, market, shock)
    output = _run_prepared(config, market, applied)
    xp = get_xp(config.device)

    warnings = list(applied.warnings) if applied is not None else []
    terminal_for_metrics: Any = output.terminal_value
    hedge_pnl_host: NDArray[np.float64] | None = None
    if config.put_strike_pct is not None:
        strike = config.put_strike_pct * config.initial_value
        tau = config.n_steps / TRADING_DAYS_PER_YEAR
        baseline_weights = baseline_market.weights
        baseline_variance = float(baseline_weights @ baseline_market.cov @ baseline_weights)
        sigma_p = math.sqrt(max(baseline_variance, 0.0))
        premium = price_protective_put(
            config.initial_value,
            strike,
            tau,
            sigma_p,
            risk_free_rate=config.risk_free_rate,
        )
        terminal_for_metrics = apply_protective_put(
            output.terminal_value,
            strike=strike,
            premium=premium,
            tau=tau,
            risk_free_rate=config.risk_free_rate,
            xp=xp,
        )
        raw_terminal_host = output.terminal_value if xp is np else xp.asnumpy(output.terminal_value)
        raw_terminal_host = np.asarray(raw_terminal_host, dtype=np.float64)
        cost = premium * math.exp(config.risk_free_rate * tau)
        hedge_pnl_host = np.maximum(strike - raw_terminal_host, 0.0) - cost
        warnings.append(
            "Protective put modifies terminal metrics; max drawdown and ruin "
            "probability remain unhedged."
        )

    metrics = compute_risk_metrics(
        terminal_for_metrics,
        output.max_drawdown,
        output.min_value_ratio,
        initial_value=config.initial_value,
        ruin_threshold=config.ruin_threshold,
        xp=xp,
        compute_mean_terminal=config.distribution.kind != "student_t",
    )
    terminal_metrics_host = terminal_for_metrics if xp is np else xp.asnumpy(terminal_for_metrics)
    terminal_metrics_host = np.asarray(terminal_metrics_host, dtype=np.float64)
    component_cvar_95 = component_cvar(
        terminal_metrics_host,
        output.pnl,
        initial_value=config.initial_value,
        names=market.tickers,
        alpha=0.95,
        xp=np,
        hedge_pnl=hedge_pnl_host,
    )
    metrics = replace(metrics, component_cvar_95=component_cvar_95)

    terminal64 = xp.asarray(terminal_for_metrics, dtype=xp.float64)
    losses = xp.asarray(config.initial_value, dtype=xp.float64) - terminal64
    histogram = loss_histogram(losses, xp=xp)
    dd_histogram = drawdown_histogram(output.max_drawdown, xp=xp)
    fan = summarize_fan(
        xp,
        output.fan.buffer,
        initial_value=config.initial_value,
        n_steps=config.n_steps,
        paths_used=output.fan.paths_used,
    )

    elapsed_s = max(time.perf_counter() - started, 0.0)
    elapsed_ms = elapsed_s * _MILLISECONDS_PER_SECOND
    paths_per_sec = float(config.n_paths) / elapsed_s if elapsed_s > 0.0 else 0.0
    device: Literal["gpu", "cpu"] = "gpu" if xp is not np else "cpu"
    device_name = "cpu"
    peak_vram_mb = 0.0
    if device == "gpu":
        device_info = get_device_info()
        device_name = device_info["device_name"]
        pool = xp.get_default_memory_pool()
        peak_vram_mb = float(pool.used_bytes()) / _BYTES_PER_MIB
    precision: Precision = config.dtype

    return SimResult(
        run_id=str(uuid.uuid4()),
        data_source="synthetic",
        metrics=metrics,
        fan=fan,
        histogram=histogram,
        drawdown_histogram=dd_histogram,
        telemetry=Telemetry(
            device=device,
            device_name=device_name,
            elapsed_ms=elapsed_ms,
            paths_per_sec=paths_per_sec,
            peak_vram_mb=peak_vram_mb,
            chunk_size=output.chunk_size,
            n_chunks=output.n_chunks,
            precision=precision,
            seed=config.seed,
            clipped_returns=output.clipped_returns,
        ),
        warnings=warnings,
        corr=applied.corr if applied is not None else None,
        psd_repaired=applied.psd_repaired if applied is not None else False,
        repair_distance=applied.repair_distance if applied is not None else 0.0,
    )
