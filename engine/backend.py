"""Backend selection (NumPy CPU or CuPy GPU) and device information."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Literal, TypedDict, cast

import numpy as np

Device = Literal["auto", "gpu", "cpu"]

_BYTES_PER_MIB = 1024 * 1024
_CUDA_MAJOR_DIVISOR = 1000
_CUDA_MINOR_DIVISOR = 10


class GPUUnavailableError(RuntimeError):
    """Raised when a GPU backend is requested but CUDA/CuPy is unavailable."""


class DeviceInfo(TypedDict):
    """Device capabilities reported by the backend."""

    gpu_available: bool
    device_name: str
    cuda_version: str
    vram_total_mb: int
    vram_free_mb: int
    cupy_version: str


def _import_cupy() -> ModuleType | None:
    """Return the CuPy module if installed, otherwise None."""
    try:
        return importlib.import_module("cupy")
    except ImportError:
        return None


def _gpu_usable(cupy: ModuleType) -> bool:
    """Return whether CuPy reports a usable CUDA device."""
    try:
        return bool(cupy.cuda.is_available())
    except (RuntimeError, OSError):
        return False


def _require_cupy() -> ModuleType:
    """Return CuPy or raise a typed error explaining why the GPU is unavailable."""
    cupy = _import_cupy()
    if cupy is None:
        raise GPUUnavailableError(
            "GPU requested but CuPy is not installed; install the GPU extra with "
            "`uv sync --extra gpu`."
        )
    try:
        available = bool(cupy.cuda.is_available())
    except (RuntimeError, OSError) as exc:
        raise GPUUnavailableError(f"GPU requested but CUDA is unavailable: {exc}") from exc
    if not available:
        raise GPUUnavailableError("GPU requested but no usable CUDA device is available.")
    return cupy


def get_xp(device: Device = "auto") -> ModuleType:
    """Select the array backend for ``device``.

    ``cpu`` always returns NumPy. ``gpu`` returns CuPy or raises
    :class:`GPUUnavailableError`. ``auto`` returns CuPy when a usable CUDA device
    exists and otherwise falls back to NumPy.
    """
    if device == "cpu":
        return np
    if device == "gpu":
        return _require_cupy()
    if device == "auto":
        cupy = _import_cupy()
        if cupy is not None and _gpu_usable(cupy):
            return cupy
        return np
    raise ValueError(f"Unsupported device: {device!r}")


def _format_cuda_version(version: int) -> str:
    """Convert a CUDA runtime version integer (e.g. 13030) to ``13.3``."""
    major = version // _CUDA_MAJOR_DIVISOR
    minor = (version % _CUDA_MAJOR_DIVISOR) // _CUDA_MINOR_DIVISOR
    return f"{major}.{minor}"


def _device_name(properties: dict[str, object]) -> str:
    """Extract a decoded device name from CUDA device properties."""
    name = properties.get("name", "")
    if isinstance(name, bytes):
        return name.decode("utf-8", errors="replace")
    return str(name)


def _unavailable_device_info(cupy_version: str = "") -> DeviceInfo:
    """Return a CPU/unavailable device-info payload."""
    return DeviceInfo(
        gpu_available=False,
        device_name="cpu",
        cuda_version="",
        vram_total_mb=0,
        vram_free_mb=0,
        cupy_version=cupy_version,
    )


def get_device_info() -> DeviceInfo:
    """Return GPU availability, device name, CUDA/CuPy versions and VRAM in MiB."""
    cupy = _import_cupy()
    if cupy is None:
        return _unavailable_device_info()

    cupy_version = str(getattr(cupy, "__version__", ""))
    try:
        available = bool(cupy.cuda.is_available())
    except (RuntimeError, OSError):
        return _unavailable_device_info(cupy_version)
    if not available:
        return _unavailable_device_info(cupy_version)

    try:
        properties = cast("dict[str, object]", cupy.cuda.runtime.getDeviceProperties(0))
        free_bytes, total_bytes = cupy.cuda.Device(0).mem_info
        runtime_version = int(cupy.cuda.runtime.runtimeGetVersion())
    except (RuntimeError, OSError):
        return _unavailable_device_info(cupy_version)

    return DeviceInfo(
        gpu_available=True,
        device_name=_device_name(properties),
        cuda_version=_format_cuda_version(runtime_version),
        vram_total_mb=int(total_bytes) // _BYTES_PER_MIB,
        vram_free_mb=int(free_bytes) // _BYTES_PER_MIB,
        cupy_version=cupy_version,
    )
