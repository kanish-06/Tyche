"""Streaming Monte Carlo kernel, return sampling and fan recording."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal, Protocol

import numpy as np

from engine.correlation import cholesky
from engine.memory import MAX_BLOCKS_PER_CHUNK
from engine.noise import (
    BLOCK_SIZE,
    STREAM_CHI_SQUARE,
    STREAM_JUMP_COUNTS,
    STREAM_JUMP_SIZES,
    STREAM_NORMALS,
    draw_chi_square,
    make_generator,
)
from engine.types import MarketModel, Precision, SimConfig

TRADING_DAYS_PER_YEAR = 252.0
MAX_FAN_PATHS = 100_000
MAX_FAN_TIME_POINTS = 253
MAX_LOG_RETURN = 5.0
MIN_LOG_RETURN = -MAX_LOG_RETURN


class ReturnSampler(Protocol):
    """Protocol for samplers that produce one step of asset log returns."""

    def log_returns(self, step: int) -> Any:
        """Return log returns shaped ``(batch_size, n_assets)`` for ``step``."""
        ...

    @property
    def clipped_returns(self) -> int:
        """Return the number of log-return entries clipped so far."""
        ...

    @property
    def batch_size(self) -> int:
        """Return the number of paths this sampler produces per step."""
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
        self._log_shift: Any = xp.asarray(market.log_shift, dtype=self._dtype)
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
        returns = self._drift_step + self._vol_step * correlated + self._log_shift
        return returns

    @property
    def clipped_returns(self) -> int:
        """Return zero because Gaussian returns are never clipped."""
        return 0

    @property
    def batch_size(self) -> int:
        """Return the number of paths produced per step."""
        return self._batch_size


class StudentTReturnSampler:
    """Generate correlated variance-matched Student-t log returns.

    The Student-t variate is built from a shared chi-square scale ``W`` so all
    assets in a path share the same tail factor. ``tail_mixing="path"`` draws one
    ``W`` per path for the whole horizon, while ``"daily"`` draws a fresh ``W``
    at every step. Each step's log returns are clipped to ``[-5, 5]`` and the
    number of clipped entries is tracked.
    """

    def __init__(
        self,
        xp: ModuleType,
        config: SimConfig,
        market: MarketModel,
        *,
        block_id: int = 0,
        batch_size: int = BLOCK_SIZE,
    ) -> None:
        distribution = config.distribution
        if distribution.kind != "student_t":
            raise ValueError("StudentTReturnSampler requires distribution.kind == 'student_t'.")
        if not math.isfinite(distribution.df) or distribution.df <= 2.0:
            raise ValueError("Student-t df must be finite and greater than 2.")
        if not 1 <= batch_size <= BLOCK_SIZE:
            raise ValueError(f"batch_size must be between 1 and {BLOCK_SIZE}.")
        self._xp = xp
        self._batch_size = batch_size
        self._n_assets = market.n_assets
        self._dtype = getattr(xp, config.dtype)
        self._df = distribution.df
        self._tail_mixing: Literal["path", "daily"] = distribution.tail_mixing
        self._generator: Any = make_generator(
            xp,
            config.seed,
            block_id,
            STREAM_NORMALS,
        )
        self._chi_generator: Any | None = None
        self._path_scale: Any | None = None
        if self._tail_mixing == "path":
            chi_square = draw_chi_square(
                xp,
                seed=config.seed,
                block_id=block_id,
                n_paths=batch_size,
                df=self._df,
                dtype=config.dtype,
            )
            self._path_scale = self._tail_scale(chi_square)
        else:
            self._chi_generator = make_generator(
                xp,
                config.seed,
                block_id,
                STREAM_CHI_SQUARE,
            )
        factor = cholesky(market.corr)
        factor_t = np.ascontiguousarray(factor.T, dtype=np.float64)
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        drift = (market.mu - 0.5 * market.sigma**2) * dt
        vol = market.sigma * np.sqrt(dt)
        self._drift_step: Any = xp.asarray(drift, dtype=self._dtype)
        self._vol_step: Any = xp.asarray(vol, dtype=self._dtype)
        self._log_shift: Any = xp.asarray(market.log_shift, dtype=self._dtype)
        self._chol_t: Any = xp.asarray(factor_t, dtype=self._dtype)
        self._clipped: Any = xp.zeros((), dtype=xp.int64)

    def _tail_scale(self, chi_square: Any) -> Any:
        """Return ``sqrt((df - 2) / W)`` in the configured backend dtype."""
        numerator = self._xp.asarray(self._df - 2.0, dtype=self._dtype)
        return self._xp.sqrt(numerator / chi_square)

    def _daily_tail_scale(self) -> Any:
        """Draw a fresh full chi-square block and return this batch's scale."""
        if self._chi_generator is None:
            raise RuntimeError("Daily chi-square generator was not initialized.")
        chi_square = self._xp.empty(BLOCK_SIZE, dtype=self._dtype)
        self._chi_generator.standard_gamma(
            self._df / 2.0,
            size=BLOCK_SIZE,
            dtype=self._dtype,
            out=chi_square,
        )
        chi_square *= 2.0
        return self._tail_scale(chi_square[: self._batch_size])

    def log_returns(self, step: int) -> Any:
        """Return correlated Student-t log returns clipped to ``[-5, 5]``."""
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
        returns = correlated * self._vol_step
        scale = self._path_scale if self._path_scale is not None else self._daily_tail_scale()
        returns *= scale[:, None]
        returns += self._drift_step
        returns += self._log_shift

        clipped_mask = (returns < MIN_LOG_RETURN) | (returns > MAX_LOG_RETURN)
        self._clipped = self._clipped + self._xp.sum(clipped_mask, dtype=self._xp.int64)
        self._xp.clip(returns, MIN_LOG_RETURN, MAX_LOG_RETURN, out=returns)
        return returns

    @property
    def clipped_returns(self) -> int:
        """Return the cumulative number of clipped log-return entries."""
        if self._xp is np:
            return int(self._clipped)
        return int(self._xp.asnumpy(self._clipped))

    @property
    def batch_size(self) -> int:
        """Return the number of paths produced per step."""
        return self._batch_size


class JumpDiffusionReturnSampler:
    """Generate correlated Merton jump-diffusion log returns with common arrivals.

    Diffusion normals use stream 0, common market crash counts ``K_t`` use
    stream 2, and independent per-asset jump normals ``eta`` use stream 3. The
    drift is compensated by ``lambda * kappa`` with
    ``kappa = exp(mu_j + sigma_j**2 / 2) - 1``. Each step's log returns are
    clipped to ``[-5, 5]`` and the number of clipped entries is tracked.
    """

    def __init__(
        self,
        xp: ModuleType,
        config: SimConfig,
        market: MarketModel,
        *,
        block_id: int = 0,
        batch_size: int = BLOCK_SIZE,
    ) -> None:
        distribution = config.distribution
        if distribution.kind != "jump":
            raise ValueError("JumpDiffusionReturnSampler requires distribution.kind == 'jump'.")
        if not 1 <= batch_size <= BLOCK_SIZE:
            raise ValueError(f"batch_size must be between 1 and {BLOCK_SIZE}.")
        self._xp = xp
        self._batch_size = batch_size
        self._n_assets = market.n_assets
        self._dtype = getattr(xp, config.dtype)
        jump = distribution.jump
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        self._lambda_dt = jump.lam * dt
        self._mu_j: Any = xp.asarray(jump.mu_j, dtype=self._dtype)
        self._sigma_j: Any = xp.asarray(jump.sigma_j, dtype=self._dtype)
        self._generator: Any = make_generator(
            xp,
            config.seed,
            block_id,
            STREAM_NORMALS,
        )
        self._count_generator: Any = make_generator(
            xp,
            config.seed,
            block_id,
            STREAM_JUMP_COUNTS,
        )
        self._jump_generator: Any = make_generator(
            xp,
            config.seed,
            block_id,
            STREAM_JUMP_SIZES,
        )
        factor = cholesky(market.corr)
        factor_t = np.ascontiguousarray(factor.T, dtype=np.float64)
        kappa = math.exp(jump.mu_j + 0.5 * jump.sigma_j**2) - 1.0
        drift = (market.mu - 0.5 * market.sigma**2 - jump.lam * kappa) * dt
        vol = market.sigma * np.sqrt(dt)
        self._drift_step: Any = xp.asarray(drift, dtype=self._dtype)
        self._vol_step: Any = xp.asarray(vol, dtype=self._dtype)
        self._log_shift: Any = xp.asarray(market.log_shift, dtype=self._dtype)
        self._chol_t: Any = xp.asarray(factor_t, dtype=self._dtype)
        self._clipped: Any = xp.zeros((), dtype=xp.int64)

    def log_returns(self, step: int) -> Any:
        """Return correlated jump-diffusion log returns clipped to ``[-5, 5]``."""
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

        counts = self._count_generator.poisson(self._lambda_dt, size=BLOCK_SIZE)
        jump_counts = self._xp.asarray(
            counts[: self._batch_size],
            dtype=self._dtype,
        )
        jump_normals = self._xp.empty(
            (BLOCK_SIZE, self._n_assets),
            dtype=self._dtype,
        )
        self._jump_generator.standard_normal(
            size=(BLOCK_SIZE, self._n_assets),
            dtype=self._dtype,
            out=jump_normals,
        )

        returns = self._drift_step + self._vol_step * correlated
        jump_term = (
            jump_counts[:, None] * self._mu_j
            + self._xp.sqrt(jump_counts)[:, None] * self._sigma_j * jump_normals[: self._batch_size]
        )
        returns += jump_term
        returns += self._log_shift

        clipped_mask = (returns < MIN_LOG_RETURN) | (returns > MAX_LOG_RETURN)
        self._clipped = self._clipped + self._xp.sum(clipped_mask, dtype=self._xp.int64)
        self._xp.clip(returns, MIN_LOG_RETURN, MAX_LOG_RETURN, out=returns)
        return returns

    @property
    def clipped_returns(self) -> int:
        """Return the cumulative number of clipped log-return entries."""
        if self._xp is np:
            return int(self._clipped)
        return int(self._xp.asnumpy(self._clipped))

    @property
    def batch_size(self) -> int:
        """Return the number of paths produced per step."""
        return self._batch_size


def run_chunk(
    xp: ModuleType,
    config: SimConfig,
    market: MarketModel,
    sampler: ReturnSampler,
    fan: FanRecorder,
    batch_size: int,
) -> ChunkResult:
    """Simulate one chunk of paths, holding only the current time step in memory."""
    max_chunk_size = MAX_BLOCKS_PER_CHUNK * BLOCK_SIZE
    if not 1 <= batch_size <= max_chunk_size:
        raise ValueError(f"batch_size must be between 1 and {max_chunk_size}.")
    if batch_size > sampler.batch_size:
        raise ValueError("batch_size must not exceed the sampler batch_size.")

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
