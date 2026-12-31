"""Health check route."""

from __future__ import annotations

from fastapi import APIRouter, Request

from api.schemas import HealthResponse
from engine.backend import get_device_info

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return GPU availability, device name, CUDA/CuPy versions and VRAM in MiB."""
    info = get_device_info()
    _ = request.state.run_id if hasattr(request.state, "run_id") else "health-check"
    return HealthResponse(
        status="ok",
        gpu_available=info["gpu_available"],
        device_name=info["device_name"],
        cuda_version=info["cuda_version"],
        vram_total_mb=info["vram_total_mb"],
        vram_free_mb=info["vram_free_mb"],
        cupy_version=info["cupy_version"],
    )
