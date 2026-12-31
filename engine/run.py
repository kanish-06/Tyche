"""Minimal public simulation runner using one-block chunks."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.backend import get_xp
from engine.kernel import ChunkResult, FanRecorder, GaussianReturnSampler, run_chunk
from engine.models import ShockSpec
from engine.noise import BLOCK_SIZE
from engine.types import MarketModel, SimConfig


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


def _pnl_to_host(xp: ModuleType, pnl: Any) -> NDArray[np.float64]:
    """Copy one chunk's per-asset PnL to a host float64 array."""
    values = pnl if xp is np else xp.asnumpy(pnl)
    return cast(NDArray[np.float64], np.asarray(values, dtype=np.float64))


def simulate(
    config: SimConfig,
    market: MarketModel,
    shock: ShockSpec | None = None,
) -> SimulationOutput:
    """Run a full Gaussian simulation using one-block chunks."""
    if shock is not None:
        raise NotImplementedError("Shock specifications are not implemented until Stage 3.")
    if config.n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    if config.n_steps < 1:
        raise ValueError("n_steps must be at least 1.")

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
    for block_id in range(n_chunks):
        offset = block_id * BLOCK_SIZE
        batch_size = min(BLOCK_SIZE, config.n_paths - offset)
        sampler = GaussianReturnSampler(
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

    return SimulationOutput(
        terminal_value=terminal_value,
        max_drawdown=max_drawdown,
        min_value_ratio=min_value_ratio,
        pnl=pnl,
        fan=fan,
        n_chunks=n_chunks,
        chunk_size=BLOCK_SIZE,
    )
