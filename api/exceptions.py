"""API exception classes for Tyche."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import status

ErrorCode = Literal[
    "VALIDATION",
    "DATA_UNAVAILABLE",
    "WORK_LIMIT",
    "GPU_BUSY",
    "OUT_OF_MEMORY",
    "LLM_UNAVAILABLE",
    "NOT_FOUND",
    "INTERNAL",
]


class TycheException(Exception):
    """Base exception for Tyche API errors."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        status_code: int = 500,
    ) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        self.status_code = status_code
        super().__init__(message)


class ValidationException(TycheException):
    """Validation error (422)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("VALIDATION", message, details, status.HTTP_422_UNPROCESSABLE_ENTITY)


class DataUnavailableError(TycheException):
    """Data unavailable error (502)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("DATA_UNAVAILABLE", message, details, status.HTTP_502_BAD_GATEWAY)


class WorkLimitError(TycheException):
    """Work limit exceeded error (422)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("WORK_LIMIT", message, details, status.HTTP_422_UNPROCESSABLE_ENTITY)


class GPUBusyError(TycheException):
    """GPU busy error (429)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("GPU_BUSY", message, details, status.HTTP_429_TOO_MANY_REQUESTS)


class OutOfMemoryError(TycheException):
    """Out of memory error (503)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("OUT_OF_MEMORY", message, details, status.HTTP_503_SERVICE_UNAVAILABLE)


class LLMUnavailableError(TycheException):
    """LLM unavailable error (503)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("LLM_UNAVAILABLE", message, details, status.HTTP_503_SERVICE_UNAVAILABLE)


class NotFoundError(TycheException):
    """Not found error (404)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("NOT_FOUND", message, details, status.HTTP_404_NOT_FOUND)
