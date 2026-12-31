"""Unit tests for memory planning, chunk invariance, prefixes and OOM retry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from engine import run as run_module
from engine.kernel import FanRecorder
from engine.memory import (
    BLOCK_SIZE,
    MAX_BLOCKS_PER_CHUNK,
    MEMORY_SAFETY_FRACTION,
    POOL_LIMIT_FRACTION,
    InsufficientMemoryError,
    available_device_bytes,
    configure_gpu_memory_pool,
    estimate_fixed_bytes,
    free_pool_blocks,
    plan_chunk_size,
)
from engine.run import _run_prepared
from engine.types import MarketModel, SimConfig


def _market(*, n_assets: int = 2) -> MarketModel:
    if n_assets == 2:
        return MarketModel(
            tickers=("A0", "A1"),
            weights=np.array([0.6, 0.4], dtype=np.float64),
            mu=np.array([0.07, 0.04], dtype=np.float64),
            sigma=np.array([0.2, 0.15], dtype=np.float64),
            corr=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64),
        )
    assert n_assets == 4
    return MarketModel(
        tickers=("A0", "A1", "A2", "A3"),
        weights=np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float64),
        mu=np.array([0.09, 0.08, 0.04, 0.03], dtype=np.float64),
        sigma=np.array([0.25, 0.22, 0.12, 0.15], dtype=np.float64),
        corr=np.array(
            [
                [1.0, 0.55, 0.05, 0.10],
                [0.55, 1.0, 0.10, 0.05],
                [0.05, 0.10, 1.0, 0.25],
                [0.10, 0.05, 0.25, 1.0],
            ],
            dtype=np.float64,
        ),
    )


@dataclass
class _FakePool:
    free_bytes_value: int = 0
    used_bytes_value: int = 0
    total_bytes_value: int = 0
    limit_size: int | None = None
    limit_fraction: float | None = None
    freed_calls: int = 0

    def set_limit(
        self,
        size: int | None = None,
        fraction: float | None = None,
    ) -> None:
        self.limit_size = size
        self.limit_fraction = fraction

    def free_bytes(self) -> int:
        return self.free_bytes_value

    def used_bytes(self) -> int:
        return self.used_bytes_value

    def total_bytes(self) -> int:
        return self.total_bytes_value

    def free_all_blocks(self) -> None:
        self.freed_calls += 1


class _FakeDevice:
    def __init__(self, free: int, total: int) -> None:
        self.mem_info = (free, total)


class _FakeCuda:
    def __init__(self, free: int, total: int) -> None:
        self._device = _FakeDevice(free, total)

    def Device(self) -> _FakeDevice:  # noqa: N802 - mirrors CuPy API
        return self._device


class _FakeXP:
    def __init__(self, *, free: int, total: int, pool_free: int) -> None:
        self.cuda = _FakeCuda(free, total)
        self.pool = _FakePool(free_bytes_value=pool_free)

    def get_default_memory_pool(self) -> _FakePool:
        return self.pool


def test_memory_constants() -> None:
    assert BLOCK_SIZE == 65_536
    assert MAX_BLOCKS_PER_CHUNK == 16
    assert MEMORY_SAFETY_FRACTION == 0.6
    assert POOL_LIMIT_FRACTION == 0.8


def test_plan_chunk_size_returns_exact_expected_block_count() -> None:
    n_assets = 4
    itemsize = 4
    free_bytes = 100_000_000
    fixed_bytes = 20_000_000

    bytes_per_path = itemsize * (5 * n_assets + 6)
    block_bytes = BLOCK_SIZE * bytes_per_path
    budget = int(free_bytes * MEMORY_SAFETY_FRACTION) - fixed_bytes
    expected_blocks = budget // block_bytes

    assert expected_blocks == 5
    assert plan_chunk_size(n_assets, itemsize, free_bytes, fixed_bytes) == (5 * BLOCK_SIZE)


def test_plan_chunk_size_float64_itemsize_counts_eight_bytes() -> None:
    n_assets = 4
    itemsize = 8
    free_bytes = 500_000_000
    fixed_bytes = 100_000_000

    bytes_per_path = itemsize * (5 * n_assets + 6)
    block_bytes = BLOCK_SIZE * bytes_per_path
    budget = int(free_bytes * MEMORY_SAFETY_FRACTION) - fixed_bytes
    expected_blocks = budget // block_bytes

    assert expected_blocks == 14
    assert plan_chunk_size(n_assets, itemsize, free_bytes, fixed_bytes) == (14 * BLOCK_SIZE)


def test_plan_chunk_size_caps_at_max_blocks_per_chunk() -> None:
    chunk = plan_chunk_size(4, 4, 10_000_000_000, 0)

    assert chunk == MAX_BLOCKS_PER_CHUNK * BLOCK_SIZE
    assert chunk == 1_048_576


def test_plan_chunk_size_raises_typed_error_below_one_block() -> None:
    with pytest.raises(InsufficientMemoryError):
        plan_chunk_size(4, 4, 10_000_000, 5_000_000)
    with pytest.raises(InsufficientMemoryError):
        plan_chunk_size(4, 4, 0, 0)


def test_estimate_fixed_bytes_matches_streaming_budget_table() -> None:
    # 10M x 252 x 4 float32: 191 MiB retained + sort room, 2 x 193 MiB fan room.
    fixed = estimate_fixed_bytes(n_paths=10_000_000, n_steps=252, itemsize=4)
    assert fixed == 5 * 10_000_000 * 4 + 2 * 252 * 100_000 * 4
    assert fixed == 401_600_000


def test_pool_helpers_set_80_percent_limit_and_free_blocks() -> None:
    total = 6_000_000_000
    fake = _FakeXP(free=4_000_000_000, total=total, pool_free=250_000_000)

    configure_gpu_memory_pool(fake)  # type: ignore[arg-type]

    assert fake.pool.limit_size == int(total * POOL_LIMIT_FRACTION)
    assert fake.pool.limit_fraction is None
    assert available_device_bytes(fake) == 4_250_000_000  # type: ignore[arg-type]

    free_pool_blocks(fake)  # type: ignore[arg-type]
    assert fake.pool.freed_calls == 1
    free_pool_blocks(fake)  # type: ignore[arg-type]
    assert fake.pool.freed_calls == 2


def test_pool_helpers_are_noops_on_numpy() -> None:
    free_pool_blocks(np)
    configure_gpu_memory_pool(np)


def test_chunk_size_invariance_for_1_4_and_16_blocks() -> None:
    config = SimConfig(
        n_paths=5 * BLOCK_SIZE + 123,
        n_steps=2,
        dtype="float32",
        device="cpu",
        seed=1234,
    )
    market = _market(n_assets=2)

    outputs = [_run_prepared(config, market, blocks_per_chunk=blocks) for blocks in (1, 4, 16)]

    assert [output.chunk_size for output in outputs] == [
        BLOCK_SIZE,
        4 * BLOCK_SIZE,
        16 * BLOCK_SIZE,
    ]
    assert [output.n_chunks for output in outputs] == [6, 2, 1]

    baseline = outputs[0]
    for output in outputs[1:]:
        np.testing.assert_allclose(
            output.terminal_value,
            baseline.terminal_value,
            rtol=1e-6,
            atol=0.0,
        )
        np.testing.assert_allclose(
            output.max_drawdown,
            baseline.max_drawdown,
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            output.min_value_ratio,
            baseline.min_value_ratio,
            rtol=1e-6,
            atol=0.0,
        )
        np.testing.assert_allclose(output.pnl, baseline.pnl, rtol=1e-6, atol=1e-8)


def test_first_100k_paths_of_200k_match_standalone_100k() -> None:
    market = _market(n_assets=2)
    config_200k = SimConfig(
        n_paths=200_000,
        n_steps=4,
        dtype="float64",
        device="cpu",
        seed=99,
    )
    config_100k = SimConfig(
        n_paths=100_000,
        n_steps=4,
        dtype="float64",
        device="cpu",
        seed=99,
    )

    full = _run_prepared(config_200k, market)
    prefix = _run_prepared(config_100k, market)

    np.testing.assert_array_equal(full.terminal_value[:100_000], prefix.terminal_value)
    np.testing.assert_array_equal(full.max_drawdown[:100_000], prefix.max_drawdown)
    np.testing.assert_array_equal(
        full.min_value_ratio[:100_000],
        prefix.min_value_ratio,
    )
    np.testing.assert_array_equal(full.pnl[:100_000], prefix.pnl)


class OutOfMemoryError(MemoryError):
    """CPU-test mock mirroring ``cupy.cuda.memory.OutOfMemoryError``."""


def test_oom_retry_frees_pool_halves_blocks_and_restarts_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimConfig(
        n_paths=5 * BLOCK_SIZE + 123,
        n_steps=1,
        dtype="float32",
        device="cpu",
        seed=42,
    )
    market = _market(n_assets=2)
    control = _run_prepared(config, market, blocks_per_chunk=2)

    offsets: list[int] = []
    original_begin = FanRecorder.begin_chunk

    def recording_begin(self: FanRecorder, offset: int, batch_size: int) -> None:
        offsets.append(offset)
        original_begin(self, offset, batch_size)

    original_run_chunk = run_module.run_chunk
    calls = {"count": 0, "free": 0}

    def flaky_run_chunk(*args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OutOfMemoryError("mock OOM on first chunk")
        return original_run_chunk(*args, **kwargs)

    def recording_free(xp: Any) -> None:
        calls["free"] += 1
        free_pool_blocks(xp)

    monkeypatch.setattr(FanRecorder, "begin_chunk", recording_begin)
    monkeypatch.setattr(run_module, "run_chunk", flaky_run_chunk)
    monkeypatch.setattr(run_module, "free_pool_blocks", recording_free)

    output = _run_prepared(config, market, blocks_per_chunk=4)

    assert calls["free"] == 1
    # First attempt starts chunk 0 then fails. Retry restarts from offset 0 with
    # 2-block chunks: chunk offsets 0, 2 blocks, 4 blocks.
    assert offsets == [
        0,
        0,
        2 * BLOCK_SIZE,
        4 * BLOCK_SIZE,
    ]
    assert output.chunk_size == 2 * BLOCK_SIZE
    assert output.n_chunks == math.ceil(config.n_paths / (2 * BLOCK_SIZE)) == 3
    np.testing.assert_array_equal(output.terminal_value, control.terminal_value)
    np.testing.assert_array_equal(output.max_drawdown, control.max_drawdown)
    np.testing.assert_array_equal(output.min_value_ratio, control.min_value_ratio)
    np.testing.assert_array_equal(output.pnl, control.pnl)


def test_oom_at_one_block_raises_clear_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimConfig(
        n_paths=BLOCK_SIZE + 10,
        n_steps=1,
        dtype="float32",
        device="cpu",
        seed=7,
    )
    market = _market(n_assets=2)
    free_calls: list[Any] = []
    chunk_calls = {"count": 0}

    def always_oom(*args: Any, **kwargs: Any) -> Any:
        chunk_calls["count"] += 1
        raise OutOfMemoryError("mock OOM at one block")

    def recording_free(xp: Any) -> None:
        free_calls.append(xp)
        free_pool_blocks(xp)

    monkeypatch.setattr(run_module, "run_chunk", always_oom)
    monkeypatch.setattr(run_module, "free_pool_blocks", recording_free)

    with pytest.raises(InsufficientMemoryError, match="one block"):
        _run_prepared(config, market, blocks_per_chunk=1)

    assert chunk_calls["count"] == 1
    assert len(free_calls) == 1


def test_non_oom_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimConfig(
        n_paths=BLOCK_SIZE + 10,
        n_steps=1,
        dtype="float32",
        device="cpu",
        seed=7,
    )
    market = _market(n_assets=2)
    free_calls: list[Any] = []

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unexpected kernel failure")

    def recording_free(xp: Any) -> None:
        free_calls.append(xp)

    monkeypatch.setattr(run_module, "run_chunk", fail)
    monkeypatch.setattr(run_module, "free_pool_blocks", recording_free)

    with pytest.raises(RuntimeError, match="unexpected kernel failure"):
        _run_prepared(config, market, blocks_per_chunk=2)

    assert free_calls == []


def test_invalid_blocks_per_chunk_raises() -> None:
    config = SimConfig(n_paths=16, n_steps=1, dtype="float32", device="cpu", seed=1)
    market = _market(n_assets=2)
    with pytest.raises(ValueError, match="blocks_per_chunk"):
        _run_prepared(config, market, blocks_per_chunk=0)
    with pytest.raises(ValueError, match="blocks_per_chunk"):
        _run_prepared(config, market, blocks_per_chunk=MAX_BLOCKS_PER_CHUNK + 1)
