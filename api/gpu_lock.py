"""GPU concurrency lock for the API."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from api.exceptions import GPUBusyError

logger = logging.getLogger("tyche.api")

# Single-slot semaphore to guard GPU simulation runs.
# Only one simulation can run at a time to avoid VRAM contention.
_gpu_semaphore: asyncio.Semaphore | None = None


def init_gpu_lock() -> asyncio.Semaphore:
    """Initialize the GPU semaphore (called at app startup).

    Creates a new semaphore bound to the current event loop, replacing any
    existing one to avoid cross-loop leakage on app reload/restart.
    """
    global _gpu_semaphore
    _gpu_semaphore = asyncio.Semaphore(1)
    return _gpu_semaphore


def get_gpu_lock() -> asyncio.Semaphore:
    """Get the GPU semaphore, initializing if needed."""
    if _gpu_semaphore is None:
        return init_gpu_lock()
    return _gpu_semaphore


def shutdown_gpu_lock() -> None:
    """Release the GPU semaphore reference (called at app shutdown)."""
    global _gpu_semaphore
    _gpu_semaphore = None


@asynccontextmanager
async def acquire_gpu_lock(timeout: float = 30.0) -> AsyncIterator[asyncio.Semaphore]:
    """Acquire the GPU lock with a timeout.

    Args:
        timeout: Maximum seconds to wait for the lock.

    Yields:
        The semaphore (for context manager protocol).

    Raises:
        GPUBusyError: If the lock cannot be acquired within timeout.
    """
    sem = get_gpu_lock()
    try:
        acquired = await asyncio.wait_for(sem.acquire(), timeout=timeout)
    except TimeoutError as exc:
        logger.warning("GPU lock acquisition timed out after %.1f seconds", timeout)
        raise GPUBusyError(
            "GPU is busy with another simulation; please retry later",
            details={"timeout_seconds": timeout},
        ) from exc

    if not acquired:
        raise GPUBusyError(
            "GPU is busy with another simulation; please retry later",
            details={"timeout_seconds": timeout},
        )

    try:
        yield sem
    finally:
        sem.release()
