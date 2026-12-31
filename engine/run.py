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
from engine.memory import (
    BLOCK_SIZE,
    MAX_BLOCKS_PER_CHUNK,
    InsufficientMemoryError,
    available_device_bytes,
    configure_gpu_memory_pool,
    estimate_fixed_bytes,
    free_pool_blocks,
    plan_chunk_size,
)
from engine.metrics import (
    component_cvar,
    compute_risk_metrics,
    drawdown_histogram,
    loss_histogram,
    summarize_fan,
)
from engine.models import ShockSpec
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
    peak_vram_bytes: int = 0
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


def _make_block_sampler(
    xp: ModuleType,
    config: SimConfig,
    market: MarketModel,
    *,
    block_id: int,
    batch_size: int,
) -> ReturnSampler:
    """Create the configured return sampler for one noise block."""
    kind = config.distribution.kind
    if kind == "gaussian":
        return GaussianReturnSampler(
            xp,
            config,
            market,
            block_id=block_id,
            batch_size=batch_size,
        )
    if kind == "student_t":
        return StudentTReturnSampler(
            xp,
            config,
            market,
            block_id=block_id,
            batch_size=batch_size,
        )
    return JumpDiffusionReturnSampler(
        xp,
        config,
        market,
        block_id=block_id,
        batch_size=batch_size,
    )


class _MultiBlockSampler:
    """Combine per-block samplers so multi-block chunks stay chunk-invariant."""

    def __init__(
        self,
        xp: ModuleType,
        config: SimConfig,
        market: MarketModel,
        *,
        block_id: int,
        batch_size: int,
    ) -> None:
        max_chunk_size = MAX_BLOCKS_PER_CHUNK * BLOCK_SIZE
        if not 1 <= batch_size <= max_chunk_size:
            raise ValueError(f"batch_size must be between 1 and {max_chunk_size}.")
        self._xp = xp
        self._batch_size = batch_size
        self._n_assets = market.n_assets
        self._dtype = getattr(xp, config.dtype)
        self._parts: list[tuple[int, int, ReturnSampler]] = []
        offset = 0
        current_block = block_id
        while offset < batch_size:
            part_size = min(BLOCK_SIZE, batch_size - offset)
            sampler = _make_block_sampler(
                xp,
                config,
                market,
                block_id=current_block,
                batch_size=part_size,
            )
            self._parts.append((offset, part_size, sampler))
            offset += part_size
            current_block += 1

    @property
    def batch_size(self) -> int:
        """Return the number of paths produced per step."""
        return self._batch_size

    @property
    def clipped_returns(self) -> int:
        """Return the total clipped entries across all block samplers."""
        return sum(sampler.clipped_returns for _, _, sampler in self._parts)

    def log_returns(self, step: int) -> Any:
        """Return one step of log returns for the combined multi-block chunk."""
        if len(self._parts) == 1:
            return self._parts[0][2].log_returns(step)
        combined = self._xp.empty(
            (self._batch_size, self._n_assets),
            dtype=self._dtype,
        )
        for offset, part_size, sampler in self._parts:
            combined[offset : offset + part_size] = sampler.log_returns(step)
        return combined


def _plan_blocks_per_chunk(
    xp: ModuleType,
    config: SimConfig,
    market: MarketModel,
    blocks_override: int | None,
) -> int:
    """Return the number of noise blocks to process per chunk."""
    if blocks_override is not None:
        if not 1 <= blocks_override <= MAX_BLOCKS_PER_CHUNK:
            raise ValueError(f"blocks_per_chunk must be between 1 and {MAX_BLOCKS_PER_CHUNK}.")
        return blocks_override
    if xp is np:
        return 1
    configure_gpu_memory_pool(xp)
    itemsize = int(np.dtype(config.dtype).itemsize)
    fixed_bytes = estimate_fixed_bytes(config.n_paths, config.n_steps, itemsize)
    free_bytes = available_device_bytes(xp)
    chunk_size = plan_chunk_size(market.n_assets, itemsize, free_bytes, fixed_bytes)
    return chunk_size // BLOCK_SIZE


def _run_chunks_once(
    xp: ModuleType,
    config: SimConfig,
    market: MarketModel,
    applied: AppliedShock | None,
    blocks_per_chunk: int,
) -> SimulationOutput:
    """Allocate results and execute every chunk once at a fixed chunk size."""
    chunk_size = blocks_per_chunk * BLOCK_SIZE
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

    pool = None if xp is np else xp.get_default_memory_pool()
    peak_bytes = 0

    def record_peak() -> None:
        nonlocal peak_bytes
        if pool is not None:
            peak_bytes = max(
                peak_bytes,
                int(pool.total_bytes()),
                int(pool.used_bytes()),
            )

    record_peak()
    n_chunks = (config.n_paths + chunk_size - 1) // chunk_size
    clipped_returns = 0
    for chunk_index in range(n_chunks):
        offset = chunk_index * chunk_size
        batch_size = min(chunk_size, config.n_paths - offset)
        block_id = offset // BLOCK_SIZE
        sampler = _MultiBlockSampler(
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
        record_peak()

    return SimulationOutput(
        terminal_value=terminal_value,
        max_drawdown=max_drawdown,
        min_value_ratio=min_value_ratio,
        pnl=pnl,
        fan=fan,
        n_chunks=n_chunks,
        chunk_size=chunk_size,
        clipped_returns=clipped_returns,
        peak_vram_bytes=peak_bytes,
        applied=applied,
    )


def _run_prepared(
    config: SimConfig,
    market: MarketModel,
    applied: AppliedShock | None = None,
    *,
    blocks_per_chunk: int | None = None,
    xp: ModuleType | None = None,
) -> SimulationOutput:
    """Run a full simulation for already-prepared config and market inputs."""
    if config.n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    if config.n_steps < 1:
        raise ValueError("n_steps must be at least 1.")

    resolved_xp = get_xp(config.device) if xp is None else xp
    blocks = _plan_blocks_per_chunk(resolved_xp, config, market, blocks_per_chunk)
    while True:
        oom_message: str | None = None
        try:
            return _run_chunks_once(
                resolved_xp,
                config,
                market,
                applied,
                blocks,
            )
        except MemoryError as exc:
            oom_message = str(exc)
        free_pool_blocks(resolved_xp)
        if blocks <= 1:
            raise InsufficientMemoryError(
                "Out of device memory even with one block "
                f"({BLOCK_SIZE} paths per chunk); refusing to fall back to CPU. "
                f"Original error: {oom_message}"
            ) from None
        blocks = max(1, blocks // 2)


def run_simulation(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None = None,
) -> SimulationOutput:
    """Run a full simulation with memory-bounded chunks and return raw paths."""
    effective_config, effective_market, applied = _prepare_run(config, market, shock)
    xp = get_xp(effective_config.device)
    try:
        return _run_prepared(effective_config, effective_market, applied, xp=xp)
    finally:
        free_pool_blocks(xp)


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
    xp = get_xp(config.device)
    try:
        output = _run_prepared(config, market, applied, xp=xp)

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
            raw_terminal_host = (
                output.terminal_value if xp is np else xp.asnumpy(output.terminal_value)
            )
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
        terminal_metrics_host = (
            terminal_for_metrics if xp is np else xp.asnumpy(terminal_for_metrics)
        )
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

        device: Literal["gpu", "cpu"] = "gpu" if xp is not np else "cpu"
        device_name = "cpu"
        peak_vram_bytes = output.peak_vram_bytes
        peak_vram_mb = 0.0
        if device == "gpu":
            device_info = get_device_info()
            device_name = device_info["device_name"]
            pool = xp.get_default_memory_pool()
            peak_vram_bytes = max(
                peak_vram_bytes,
                int(pool.total_bytes()),
                int(pool.used_bytes()),
            )
            peak_vram_mb = float(peak_vram_bytes) / _BYTES_PER_MIB
        precision: Precision = config.dtype

        elapsed_s = max(time.perf_counter() - started, 0.0)
        elapsed_ms = elapsed_s * _MILLISECONDS_PER_SECOND
        paths_per_sec = float(config.n_paths) / elapsed_s if elapsed_s > 0.0 else 0.0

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
    finally:
        free_pool_blocks(xp)
