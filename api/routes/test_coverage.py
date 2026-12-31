"""Test routes for coverage - only included during testing."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class TestInput(BaseModel):
    """Test input model for validation testing."""

    name: str
    value: int


@router.post("/test/validation", tags=["test"])
async def test_validation(input_data: TestInput) -> dict[str, str]:
    """Test endpoint that accepts a body for validation testing."""
    return {"status": "ok", "name": input_data.name}


@router.get("/test/error/{error_type}", tags=["test"])
async def test_error(error_type: str) -> None:
    """Test endpoint that raises various TycheException types."""
    from api.main import (
        DataUnavailableError,
        GPUBusyError,
        LLMUnavailableError,
        OutOfMemoryError,
        ValidationException,
        WorkLimitError,
    )

    error_map = {
        "validation": ValidationException("Test validation error"),
        "data_unavailable": DataUnavailableError("Test data unavailable"),
        "work_limit": WorkLimitError("Test work limit"),
        "gpu_busy": GPUBusyError("Test GPU busy"),
        "out_of_memory": OutOfMemoryError("Test out of memory"),
        "llm_unavailable": LLMUnavailableError("Test LLM unavailable"),
    }

    if error_type not in error_map:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="Unknown error type")

    raise error_map[error_type]
