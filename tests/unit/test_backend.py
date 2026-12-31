"""Tests for engine.backend backend selection and device info."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from engine.backend import (
    GPUUnavailableError,
    _format_cuda_version,
    get_device_info,
    get_xp,
)


def _make_fake_cupy(
    *,
    available: bool = True,
    available_error: Exception | None = None,
    device_error: Exception | None = None,
    name: object = b"NVIDIA Test GPU",
    free_bytes: int = 3 * 1024**3,
    total_bytes: int = 6 * 1024**3,
    runtime_version: int = 13030,
    version: str = "14.3.0",
) -> ModuleType:
    """Build a fake CuPy module with the CUDA APIs used by engine.backend."""

    def is_available() -> bool:
        if available_error is not None:
            raise available_error
        return available

    class FakeDevice:
        def __init__(self, device_id: int = 0) -> None:
            if device_error is not None:
                raise device_error
            self.id = device_id
            self.mem_info = (free_bytes, total_bytes)

    runtime = SimpleNamespace(
        getDeviceProperties=lambda _device_id: {"name": name},
        runtimeGetVersion=lambda: runtime_version,
    )
    module = ModuleType("cupy")
    module.__version__ = version
    module.cuda = SimpleNamespace(
        is_available=is_available,
        Device=FakeDevice,
        runtime=runtime,
    )
    return module


@pytest.fixture(autouse=True)
def _no_real_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)


@pytest.mark.parametrize(
    ("version", "expected"),
    [(12040, "12.4"), (13030, "13.3"), (13000, "13.0")],
)
def test_format_cuda_version(version: int, expected: str) -> None:
    assert _format_cuda_version(version) == expected


def test_get_xp_cpu_returns_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy())
    assert get_xp("cpu") is np


def test_get_xp_auto_without_cupy_returns_numpy() -> None:
    assert get_xp("auto") is np


def test_get_xp_auto_with_unavailable_cuda_returns_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy(available=False))
    assert get_xp("auto") is np


def test_get_xp_auto_with_cuda_error_returns_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _make_fake_cupy(available_error=RuntimeError("no driver"))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert get_xp("auto") is np


def test_get_xp_auto_with_gpu_returns_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert get_xp("auto") is fake


def test_get_xp_gpu_without_cupy_raises() -> None:
    with pytest.raises(GPUUnavailableError, match="CuPy is not installed"):
        get_xp("gpu")


def test_get_xp_gpu_with_unavailable_cuda_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy(available=False))
    with pytest.raises(GPUUnavailableError, match="no usable CUDA device"):
        get_xp("gpu")


def test_get_xp_gpu_with_cuda_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_cupy(available_error=RuntimeError("driver failure"))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    with pytest.raises(GPUUnavailableError, match="driver failure"):
        get_xp("gpu")


def test_get_xp_gpu_returns_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_cupy()
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert get_xp("gpu") is fake


def test_get_xp_invalid_device_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        get_xp("tpu")  # type: ignore[arg-type]


def test_get_device_info_without_cupy() -> None:
    assert get_device_info() == {
        "gpu_available": False,
        "device_name": "cpu",
        "cuda_version": "",
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "cupy_version": "",
    }


def test_get_device_info_with_unavailable_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy(available=False, version="14.3.0"))
    assert get_device_info() == {
        "gpu_available": False,
        "device_name": "cpu",
        "cuda_version": "",
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "cupy_version": "14.3.0",
    }


def test_get_device_info_with_is_available_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _make_fake_cupy(available_error=RuntimeError("no driver"), version="14.3.0")
    monkeypatch.setitem(sys.modules, "cupy", fake)
    info = get_device_info()
    assert info["gpu_available"] is False
    assert info["device_name"] == "cpu"
    assert info["cupy_version"] == "14.3.0"


def test_get_device_info_with_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_cupy(
        name=b"NVIDIA Test GPU",
        free_bytes=3 * 1024**3,
        total_bytes=6 * 1024**3,
        runtime_version=13030,
        version="14.3.0",
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert get_device_info() == {
        "gpu_available": True,
        "device_name": "NVIDIA Test GPU",
        "cuda_version": "13.3",
        "vram_total_mb": 6144,
        "vram_free_mb": 3072,
        "cupy_version": "14.3.0",
    }


def test_get_device_info_with_string_device_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _make_fake_cupy(name="NVIDIA String GPU")
    monkeypatch.setitem(sys.modules, "cupy", fake)
    info = get_device_info()
    assert info["gpu_available"] is True
    assert info["device_name"] == "NVIDIA String GPU"


def test_get_device_info_with_query_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_cupy(device_error=RuntimeError("device query failed"), version="14.3.0")
    monkeypatch.setitem(sys.modules, "cupy", fake)
    assert get_device_info() == {
        "gpu_available": False,
        "device_name": "cpu",
        "cuda_version": "",
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "cupy_version": "14.3.0",
    }
