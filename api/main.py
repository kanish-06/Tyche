"""FastAPI application setup with structured logging, exception handlers, and CORS."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.middleware.base import RequestResponseEndpoint

from api.exceptions import TycheException
from api.gpu_lock import init_gpu_lock, shutdown_gpu_lock
from api.routes import benchmark, health, portfolio, simulate, stress_test
from api.schemas import ErrorBody, ErrorResponse
from api.settings import settings


def _create_error_response(exc: TycheException) -> JSONResponse:
    """Create a standardized error response."""
    error_body = ErrorBody(code=exc.code, message=exc.message, details=exc.details)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=error_body).model_dump(),
    )


def _serialize_errors(errors: Any) -> list[dict[str, Any]]:
    """Recursively convert error details to JSON-serializable types."""

    def _make_serializable(obj: Any) -> Any:
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, (list, tuple)):
            return [_make_serializable(item) for item in obj]
        if isinstance(obj, dict):
            return {key: _make_serializable(value) for key, value in obj.items()}
        if isinstance(obj, BaseException):
            return str(obj)
        try:
            json.dumps(obj)
            return obj
        except (TypeError, ValueError):
            return str(obj)

    if isinstance(errors, list):
        return [_make_serializable(error) for error in errors]
    return [_make_serializable(errors)]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler."""
    # Startup
    init_gpu_lock()
    logging.getLogger("tyche.api").info("API starting up")
    yield
    # Shutdown
    shutdown_gpu_lock()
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
        errors = _serialize_errors(exc.errors())
        logger.warning(
            "Request validation error",
            extra={
                "run_id": getattr(request.state, "run_id", "unknown"),
                "errors": errors,
            },
        )
        error_body = ErrorBody(
            code="VALIDATION",
            message="Request validation failed",
            details={"errors": errors},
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
        errors = _serialize_errors(exc.errors())
        logger.warning(
            "Pydantic validation error",
            extra={
                "run_id": getattr(request.state, "run_id", "unknown"),
                "errors": errors,
            },
        )
        error_body = ErrorBody(
            code="VALIDATION",
            message="Validation failed",
            details={"errors": errors},
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(error=error_body).model_dump(),
        )

    # Include routers
    app.include_router(health.router, tags=["health"])
    app.include_router(portfolio.router, tags=["portfolio"])
    app.include_router(simulate.router, tags=["simulate"])
    app.include_router(stress_test.router, tags=["stress-test"])
    app.include_router(benchmark.router, tags=["benchmark"])

    # Test routes for coverage - only included when TESTING=1
    if os.getenv("TESTING") == "1":
        from api.routes import test_coverage

        app.include_router(test_coverage.router, tags=["test"])

    return app


app = create_app()
