"""Streaming Monte Carlo kernel, Gaussian return sampling and fan recording."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol

import numpy as np

from engine.correlation import cholesky
from engine.noise import BLOCK_SIZE, STREAM_NORMALS, make_generator
from engine.types import MarketModel, Precision, SimConfig

TRADING_DAYS_PER_YEAR = 252.0
MAX_FAN_PATHS = 100_000
MAX_FAN_TIME_POINTS = 253


class ReturnSampler(Protocol):
    """Protocol for samplers that produce one step of asset log returns."""

    def log_returns(self, step: int) -> Any:
        """Return log returns shaped ``(batch_size, n_assets)`` for ``step``."""
        ...


@dataclass(slots=True, frozen=True)
class ChunkResult:
    """Per-path results produced for one simulated chunk."""

    terminal_value: Any
    max_drawdown: Any
    min_value_ratio: Any
    pnl: Any


class FanRecorder:
    """Record portfolio values for the first paths at sampled time points."""

    def __init__(
        self,
        xp: ModuleType,
        *,
        n_steps: int,
        n_paths: int,
        dtype: Precision = "float32",
    ) -> None:
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1.")
        if n_paths < 1:
            raise ValueError("n_paths must be at least 1.")
        self._xp = xp
        self._paths_used = min(n_paths, MAX_FAN_PATHS)
        self._stride = max(
            1,
            (n_steps + MAX_FAN_TIME_POINTS - 1) // MAX_FAN_TIME_POINTS,
        )
        self._n_recorded_steps = (n_steps + self._stride - 1) // self._stride
        backend_dtype = getattr(xp, dtype)
        self._buffer = xp.empty(
            (self._n_recorded_steps, self._paths_used),
            dtype=backend_dtype,
        )
        self._chunk_offset = 0
        self._chunk_size = n_paths

    @property
    def paths_used(self) -> int:
        """Return the number of paths retained in the fan buffer."""
        return self._paths_used

    @property
    def n_recorded_steps(self) -> int:
        """Return the number of time points stored in the fan buffer."""
        return self._n_recorded_steps

    @property
    def buffer(self) -> Any:
        """Return the fan buffer shaped ``(n_recorded_steps, paths_used)``."""
        return self._buffer

    def begin_chunk(self, offset: int, batch_size: int) -> None:
        """Set the global path range for the next chunk to be recorded."""
        self._chunk_offset = offset
        self._chunk_size = batch_size

    def record(self, step: int, value: Any) -> None:
        """Record one step of portfolio values into the fan buffer."""
        if step < 0:
            raise ValueError("step must be non-negative.")
        if step % self._stride != 0:
            return
        row = step // self._stride
        if row >= self._n_recorded_steps:
            return
        end = min(self._chunk_offset + self._chunk_size, self._paths_used)
        start = min(self._chunk_offset, end)
        if start >= end:
            return
        local_start = start - self._chunk_offset
        local_end = end - self._chunk_offset
        self._buffer[row, start:end] = value[local_start:local_end]


class GaussianReturnSampler:
    """Generate correlated Gaussian log returns from block-seeded noise."""

    def __init__(
        self,
        xp: ModuleType,
        config: SimConfig,
        market: MarketModel,
        *,
        block_id: int = 0,
        batch_size: int = BLOCK_SIZE,
    ) -> None:
        if not 1 <= batch_size <= BLOCK_SIZE:
            raise ValueError(f"batch_size must be between 1 and {BLOCK_SIZE}.")
        self._xp = xp
        self._batch_size = batch_size
        self._n_assets = market.n_assets
        self._dtype = getattr(xp, config.dtype)
        self._generator: Any = make_generator(
            xp,
            config.seed,
            block_id,
            STREAM_NORMALS,
        )
        factor = cholesky(market.corr)
        factor_t = np.ascontiguousarray(factor.T, dtype=np.float64)
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        drift = (market.mu - 0.5 * market.sigma**2) * dt
        vol = market.sigma * np.sqrt(dt)
        self._drift_step: Any = xp.asarray(drift, dtype=self._dtype)
        self._vol_step: Any = xp.asarray(vol, dtype=self._dtype)
        self._chol_t: Any = xp.asarray(factor_t, dtype=self._dtype)

    def log_returns(self, step: int) -> Any:
        """Return correlated Gaussian log returns for one time step."""
        del step
        normals = self._xp.empty(
            (BLOCK_SIZE, self._n_assets),
            dtype=self._dtype,
        )
        self._generator.standard_normal(
            size=(BLOCK_SIZE, self._n_assets),
            dtype=self._dtype,
            out=normals,
        )
        correlated = normals[: self._batch_size] @ self._chol_t
        returns = self._drift_step + self._vol_step * correlated
        return returns


def run_chunk(
    xp: ModuleType,
    config: SimConfig,
    market: MarketModel,
    sampler: ReturnSampler,
    fan: FanRecorder,
    batch_size: int,
) -> ChunkResult:
    """Simulate one chunk of paths, holding only the current time step in memory."""
    if not 1 <= batch_size <= BLOCK_SIZE:
        raise ValueError(f"batch_size must be between 1 and {BLOCK_SIZE}.")

    backend_dtype = getattr(xp, config.dtype)
    holdings = xp.empty((batch_size, market.n_assets), dtype=backend_dtype)
    weights = xp.asarray(market.weights, dtype=backend_dtype)
    holdings[:] = weights * config.initial_value

    price_gap = xp.asarray(market.price_gap, dtype=backend_dtype)
    gains = holdings * price_gap
    pnl = gains.copy()
    holdings += gains

    value = holdings.sum(axis=1)
    peak = xp.maximum(value, config.initial_value)
    max_drawdown = 1.0 - value / peak
    lowest = xp.minimum(value, config.initial_value)

    for step in range(config.n_steps):
        returns = sampler.log_returns(step)
        xp.expm1(returns, out=returns)
        returns *= holdings
        pnl += returns
        holdings += returns
        value = holdings.sum(axis=1)

        if config.rebalance_every and (step + 1) % config.rebalance_every == 0:
            holdings[:] = value[:, None] * weights

        xp.maximum(peak, value, out=peak)
        xp.maximum(max_drawdown, 1.0 - value / peak, out=max_drawdown)
        xp.minimum(lowest, value, out=lowest)
        fan.record(step, value)

    return ChunkResult(
        terminal_value=value,
        max_drawdown=max_drawdown,
        min_value_ratio=lowest / config.initial_value,
        pnl=pnl,
    )
