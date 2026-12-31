"""VRAM-bounded chunk planning and CuPy memory-pool helpers."""

from __future__ import annotations

from types import ModuleType

import numpy as np

BLOCK_SIZE = 65_536
MAX_BLOCKS_PER_CHUNK = 16
MEMORY_SAFETY_FRACTION = 0.6
POOL_LIMIT_FRACTION = 0.8

MAX_FAN_PATHS = 100_000
MAX_FAN_TIME_POINTS = 253
_RETAINED_RESULT_ARRAYS = 5
_FAN_COPY_MULTIPLIER = 2
_ITEMSIZE_OFFSET = 6
_ITEMSIZE_ASSET_FACTOR = 5


class InsufficientMemoryError(RuntimeError):
    """Raised when device memory cannot fit even one block of paths."""


def estimate_fixed_bytes(n_paths: int, n_steps: int, itemsize: int) -> int:
    """Estimate retained result arrays, sort room and fan buffer copies."""
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    if itemsize < 1:
        raise ValueError("itemsize must be positive.")
    fan_paths = min(n_paths, MAX_FAN_PATHS)
    stride = max(1, (n_steps + MAX_FAN_TIME_POINTS - 1) // MAX_FAN_TIME_POINTS)
    recorded_steps = (n_steps + stride - 1) // stride
    retained = _RETAINED_RESULT_ARRAYS * n_paths * itemsize
    fan = _FAN_COPY_MULTIPLIER * recorded_steps * fan_paths * itemsize
    return retained + fan


def plan_chunk_size(
    n_assets: int,
    itemsize: int,
    free_bytes: int,
    fixed_bytes: int,
) -> int:
    """Return the number of paths per chunk that fits in free device memory."""
    if n_assets < 1:
        raise ValueError("n_assets must be at least 1.")
    if itemsize < 1:
        raise ValueError("itemsize must be positive.")
    bytes_per_path = itemsize * (_ITEMSIZE_ASSET_FACTOR * n_assets + _ITEMSIZE_OFFSET)
    budget = int(free_bytes * MEMORY_SAFETY_FRACTION) - fixed_bytes
    blocks = budget // (BLOCK_SIZE * bytes_per_path)
    if blocks < 1:
        raise InsufficientMemoryError(
            "Not enough GPU memory for one block of paths "
            f"({BLOCK_SIZE} paths, {bytes_per_path * BLOCK_SIZE} bytes per block)."
        )
    return min(blocks, MAX_BLOCKS_PER_CHUNK) * BLOCK_SIZE


def configure_gpu_memory_pool(xp: ModuleType) -> None:
    """Set the CuPy default memory pool limit to 80% of total VRAM."""
    if xp is np:
        return
    pool = xp.get_default_memory_pool()
    total_bytes = int(xp.cuda.Device().mem_info[1])
    pool.set_limit(size=int(total_bytes * POOL_LIMIT_FRACTION))


def free_pool_blocks(xp: ModuleType) -> None:
    """Return cached CuPy pool blocks to the device; no-op on NumPy."""
    if xp is np:
        return
    xp.get_default_memory_pool().free_all_blocks()


def available_device_bytes(xp: ModuleType) -> int:
    """Return device free bytes plus blocks reclaimable from the CuPy pool."""
    free_bytes = int(xp.cuda.Device().mem_info[0])
    pool_free = int(xp.get_default_memory_pool().free_bytes())
    return free_bytes + pool_free
