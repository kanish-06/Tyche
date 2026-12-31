"""Integration tests for the API health endpoint."""

from __future__ import annotations

import os

os.environ["TESTING"] = "1"

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from api.main import app


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    """Create an async test client."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


class TestHealthEndpoint:
    """Tests for GET /health endpoint."""

    @pytest.mark.asyncio
    async def test_health_returns_200_with_all_fields(self, client: AsyncClient) -> None:
        """Health endpoint returns 200 with all Section 9.2 fields."""
        response = await client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "ok"
        assert "gpu_available" in data
        assert isinstance(data["gpu_available"], bool)
        assert "device_name" in data
        assert isinstance(data["device_name"], str)
        assert "cuda_version" in data
        assert isinstance(data["cuda_version"], str)
        assert "vram_total_mb" in data
        assert isinstance(data["vram_total_mb"], int)
        assert "vram_free_mb" in data
        assert isinstance(data["vram_free_mb"], int)
        assert "cupy_version" in data
        assert isinstance(data["cupy_version"], str)

    @pytest.mark.asyncio
    async def test_health_returns_run_id_header(self, client: AsyncClient) -> None:
        """Health endpoint returns X-Run-ID header."""
        response = await client.get("/health")
        assert response.status_code == 200
        assert "x-run-id" in response.headers
        assert len(response.headers["x-run-id"]) > 0

    @pytest.mark.asyncio
    async def test_cors_allows_local_web_origin(self, client: AsyncClient) -> None:
        """CORS allows the local web origin (http://localhost:3000)."""
        response = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert response.headers.get("access-control-allow-credentials") == "true"

    @pytest.mark.asyncio
    async def test_cors_rejects_arbitrary_origin(self, client: AsyncClient) -> None:
        """CORS rejects arbitrary origins."""
        response = await client.options(
            "/health",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        # The response should not include the evil origin in allow-origin
        # FastAPI's CORSMiddleware returns 200 but without the allow-origin header
        # for non-allowed origins, or we can check that the header is not the evil origin
        allow_origin = response.headers.get("access-control-allow-origin")
        assert allow_origin != "http://evil.com"


class TestErrorEnvelope:
    """Tests for error response envelope shape."""

    @pytest.mark.asyncio
    async def test_422_validation_envelope_shape(self, client: AsyncClient) -> None:
        """422 errors have the exact Section 9.8 envelope shape."""
        # Test validation error via test endpoint that accepts a body
        response = await client.post("/test/validation", json={"name": "test"})
        # Missing required field 'value' should trigger validation error
        assert response.status_code == 422
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == "VALIDATION"
        assert "message" in data["error"]
        assert "details" in data["error"]
        assert "errors" in data["error"]["details"]

    @pytest.mark.asyncio
    async def test_tyche_exception_envelopes(self, client: AsyncClient) -> None:
        """All TycheException types return correct error envelope."""
        error_types = [
            ("validation", 422, "VALIDATION"),
            ("data_unavailable", 502, "DATA_UNAVAILABLE"),
            ("work_limit", 422, "WORK_LIMIT"),
            ("gpu_busy", 429, "GPU_BUSY"),
            ("out_of_memory", 503, "OUT_OF_MEMORY"),
            ("llm_unavailable", 503, "LLM_UNAVAILABLE"),
        ]

        for error_type, expected_status, expected_code in error_types:
            response = await client.get(f"/test/error/{error_type}")
            assert response.status_code == expected_status
            data = response.json()
            assert "error" in data
            assert data["error"]["code"] == expected_code
            assert "message" in data["error"]
            assert "details" in data["error"]

    @pytest.mark.asyncio
    async def test_unknown_error_type_returns_404(self, client: AsyncClient) -> None:
        """Unknown error type returns 404."""
        response = await client.get("/test/error/unknown")
        assert response.status_code == 404


class TestValidationEndpoint:
    """Tests for the test validation endpoint."""

    @pytest.mark.asyncio
    async def test_valid_input_returns_200(self, client: AsyncClient) -> None:
        """Valid input returns 200."""
        response = await client.post("/test/validation", json={"name": "test", "value": 42})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["name"] == "test"
