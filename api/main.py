"""FastAPI application setup with structured logging, exception handlers, and CORS."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.middleware.base import RequestResponseEndpoint

from api.routes import health
from api.schemas import ErrorBody, ErrorResponse
from api.settings import settings

ErrorCode = Literal[
    "VALIDATION",
    "DATA_UNAVAILABLE",
    "WORK_LIMIT",
    "GPU_BUSY",
    "OUT_OF_MEMORY",
    "LLM_UNAVAILABLE",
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


def _create_error_response(exc: TycheException) -> JSONResponse:
    """Create a standardized error response."""
    error_body = ErrorBody(code=exc.code, message=exc.message, details=exc.details)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=error_body).model_dump(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler."""
    # Startup
    logging.getLogger("tyche.api").info("API starting up")
    yield
    # Shutdown
    logging.getLogger("tyche.api").info("API shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Tyche Risk Engine API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # CORS configuration - restricted to local web origin (configurable via settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.web_origin],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Middleware for structured logging with run_id
    @app.middleware("http")
    async def add_run_id_and_log(request: Request, call_next: RequestResponseEndpoint) -> Response:
        run_id = request.headers.get("X-Run-ID", str(uuid.uuid4())[:8])
        request.state.run_id = run_id

        logger = logging.getLogger("tyche.api")
        logger.info(
            "Request started",
            extra={"run_id": run_id, "method": request.method, "path": str(request.url.path)},
        )

        response = await call_next(request)

        logger.info(
            "Request completed",
            extra={
                "run_id": run_id,
                "method": request.method,
                "path": str(request.url.path),
                "status_code": response.status_code,
            },
        )

        response.headers["X-Run-ID"] = run_id
        return response

    # Exception handlers
    @app.exception_handler(TycheException)
    async def tyche_exception_handler(request: Request, exc: TycheException) -> JSONResponse:
        logger = logging.getLogger("tyche.api")
        logger.error(
            "Tyche exception",
            extra={
                "run_id": getattr(request.state, "run_id", "unknown"),
                "error_code": exc.code,
                "error_message": exc.message,
                "details": exc.details,
            },
        )
        return _create_error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger = logging.getLogger("tyche.api")
        logger.warning(
            "Request validation error",
            extra={
                "run_id": getattr(request.state, "run_id", "unknown"),
                "errors": exc.errors(),
            },
        )
        error_body = ErrorBody(
            code="VALIDATION",
            message="Request validation failed",
            details={"errors": exc.errors()},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(error=error_body).model_dump(),
        )

    @app.exception_handler(ValidationError)
    async def pydantic_validation_exception_handler(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        logger = logging.getLogger("tyche.api")
        logger.warning(
            "Pydantic validation error",
            extra={
                "run_id": getattr(request.state, "run_id", "unknown"),
                "errors": exc.errors(),
            },
        )
        error_body = ErrorBody(
            code="VALIDATION",
            message="Validation failed",
            details={"errors": exc.errors()},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(error=error_body).model_dump(),
        )

    # Include routers
    app.include_router(health.router, tags=["health"])

    # Test routes for coverage - only included when TESTING=1
    if os.getenv("TESTING") == "1":
        from api.routes import test_coverage

        app.include_router(test_coverage.router, tags=["test"])

    return app


app = create_app()
