"""Integration tests for the stress-test and benchmark endpoints."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from api.main import app
from engine import market_data
from engine.types import DataSource

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "returns.parquet"
FIXED_NOW = datetime(2025, 6, 2, 12, 0, tzinfo=UTC)


def _write_sectors(path: Path, rows: list[tuple[str, str]]) -> Path:
    pd.DataFrame(rows, columns=["ticker", "sector"]).to_csv(path, index=False)
    return path


def _all_fixture_sectors(tmp_path: Path) -> Path:
    return _write_sectors(
        tmp_path / "sectors.csv",
        [
            ("AAPL", "Technology"),
            ("MSFT", "Technology"),
            ("TLT", "Government Bonds"),
            ("GLD", "Commodities"),
        ],
    )


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    """Create an async test client with TESTING=1."""
    os.environ["TESTING"] = "1"
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


def _create_mock_market_result(
    tickers: list[str], source: DataSource = "synthetic"
) -> market_data.MarketDataResult:
    """Create a mock MarketDataResult with deterministic data."""
    fixture_returns = pd.read_parquet(FIXTURE_PATH)
    returns = fixture_returns.loc[:, list(tickers)]
    n_obs = len(returns)
    values = returns.to_numpy(dtype=np.float64)

    sigma = values.std(axis=0, ddof=1) * np.sqrt(252.0)
    corr = np.corrcoef(values, rowvar=False)
    # Ensure corr is always 2D (n_assets, n_assets) even for single asset
    corr = np.atleast_2d(corr)
    cov = corr * np.outer(sigma, sigma)
    mean_daily = values.mean(axis=0)
    mu_historical = mean_daily * 252.0 + 0.5 * sigma**2
    mu = 0.5 * mu_historical + 0.5 * 0.04  # shrunk drift mode

    calibration = market_data.Calibration(
        start=returns.index.min().strftime("%Y-%m-%d"),
        end=returns.index.max().strftime("%Y-%m-%d"),
        n_obs=n_obs,
        mu=mu,
        sigma=sigma,
        corr=corr,
        cov=cov,
    )

    sectors = ["Technology", "Government Bonds", "Commodities"][: len(tickers)]

    return market_data.MarketDataResult(
        tickers=tuple(tickers),
        source=source,
        start=calibration.start,
        end=calibration.end,
        n_obs=calibration.n_obs,
        mu=calibration.mu,
        sigma=calibration.sigma,
        corr=calibration.corr,
        cov=calibration.cov,
        sectors=sectors,
        warnings=[],
        returns=returns,
    )


class TestStressTestEndpoint:
    """Tests for POST /stress-test endpoint."""

    @pytest.mark.asyncio
    async def test_stress_test_happy_path_returns_all_fields(self, client: AsyncClient) -> None:
        """Happy path returns all Section 9.5 fields with correct structure."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL", "MSFT"],
                        "weights": [0.6, 0.4],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 10_000,
                        "distribution": {"kind": "gaussian"},
                        "drift_mode": "shrunk",
                        "precision": "float32",
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [
                            {
                                "target": {"scope": "all"},
                                "price_shock": -0.2,
                                "drift_shift": 0.0,
                                "vol_mult": 1.0,
                            }
                        ],
                        "shock_path": "instant",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response.status_code == 200
        data = response.json()

        # Check all response fields per Section 9.5
        assert "baseline" in data
        assert "stressed" in data
        assert "deltas" in data
        assert "applied" in data

        # Baseline is a full SimulateResponse
        baseline = data["baseline"]
        assert "run_id" in baseline
        assert baseline["data_source"] in {"live", "cache", "stale_cache", "synthetic"}
        assert "metrics" in baseline
        assert "fan" in baseline
        assert "histogram" in baseline
        assert "drawdown_histogram" in baseline
        assert "telemetry" in baseline
        assert "warnings" in baseline

        # Stressed is a full SimulateResponse
        stressed = data["stressed"]
        assert "run_id" in stressed
        assert stressed["data_source"] in {"live", "cache", "stale_cache", "synthetic"}
        assert "metrics" in stressed
        assert "fan" in stressed
        assert "histogram" in stressed
        assert "drawdown_histogram" in stressed
        assert "telemetry" in stressed
        assert "warnings" in stressed

        # Deltas
        deltas = data["deltas"]
        assert "var_95" in deltas
        assert "cvar_95" in deltas
        assert "prob_loss" in deltas
        assert "p50" in deltas
        assert isinstance(deltas["var_95"], float)
        assert isinstance(deltas["cvar_95"], float)
        assert isinstance(deltas["prob_loss"], float)
        assert isinstance(deltas["p50"], float)

        # Applied shock metadata
        applied = data["applied"]
        assert "corr" in applied
        assert "psd_repaired" in applied
        assert "repair_distance" in applied
        assert isinstance(applied["corr"], list)
        assert isinstance(applied["psd_repaired"], bool)
        assert isinstance(applied["repair_distance"], float)
        # Correlation matrix should be square
        assert len(applied["corr"]) == 2
        assert len(applied["corr"][0]) == 2

    @pytest.mark.asyncio
    async def test_stress_test_identity_shock_returns_zero_deltas(
        self, client: AsyncClient
    ) -> None:
        """Identity shock (no actual shock) gives all deltas exactly 0."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL", "MSFT"],
                        "weights": [0.6, 0.4],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 10_000,
                        "distribution": {"kind": "gaussian"},
                        "drift_mode": "shrunk",
                        "precision": "float32",
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response.status_code == 200
        data = response.json()

        # All deltas should be exactly 0 (or very close due to floating point)
        deltas = data["deltas"]
        assert abs(deltas["var_95"]) < 1e-10
        assert abs(deltas["cvar_95"]) < 1e-10
        assert abs(deltas["prob_loss"]) < 1e-10
        assert abs(deltas["p50"]) < 1e-10

        # Applied should show no repair
        applied = data["applied"]
        assert applied["psd_repaired"] is False
        assert applied["repair_distance"] == 0.0

    @pytest.mark.asyncio
    async def test_stress_test_invalid_request_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """Invalid request payload returns 422 with VALIDATION code."""
        # Missing required field (weights in base)
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL"],
                    "initial_value": 100_000,
                },
                "shock": {
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"
        assert "message" in data["error"]
        assert "details" in data["error"]

    @pytest.mark.asyncio
    async def test_stress_test_weights_dont_sum_to_one_returns_422(
        self, client: AsyncClient
    ) -> None:
        """Weights not summing to 1 returns 422 with VALIDATION code."""
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL", "MSFT"],
                    "weights": [0.5, 0.3],
                    "initial_value": 100_000,
                },
                "shock": {
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_stress_test_negative_weight_returns_422(self, client: AsyncClient) -> None:
        """Negative weight returns 422 with VALIDATION code."""
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL", "MSFT"],
                    "weights": [-0.1, 1.1],
                    "initial_value": 100_000,
                },
                "shock": {
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_stress_test_duplicate_tickers_returns_422(self, client: AsyncClient) -> None:
        """Duplicate tickers returns 422 with VALIDATION code."""
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL", "AAPL"],
                    "weights": [0.5, 0.5],
                    "initial_value": 100_000,
                },
                "shock": {
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_stress_test_exceeding_work_limit_returns_422_work_limit(
        self, client: AsyncClient
    ) -> None:
        """Exceeding work limit returns 422 with WORK_LIMIT code."""
        # CPU limit is 1e9: n_paths * horizon_days * n_assets
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL", "MSFT"],
                    "weights": [0.5, 0.5],
                    "initial_value": 100_000,
                    "horizon_days": 2520,
                    "n_paths": 10_000_000,
                    "device": "cpu",
                },
                "shock": {
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "WORK_LIMIT"
        assert "exceeds limit" in data["error"]["message"]
        assert "device" in data["error"]["details"]

    @pytest.mark.asyncio
    async def test_stress_test_concurrent_contention_returns_429_gpu_busy(
        self, client: AsyncClient
    ) -> None:
        """Concurrent stress test contention returns 429 GPU_BUSY while health responds."""
        import asyncio

        import api.gpu_lock as gpu_lock_module

        # Reset the global semaphore to ensure clean state for this test
        gpu_lock_module._gpu_semaphore = asyncio.Semaphore(1)

        mock_result = _create_mock_market_result(["AAPL"])

        # Mock a slow simulation
        def slow_engine_simulate(config, market, shock=None):
            import time

            time.sleep(2.0)  # Longer sleep to ensure contention
            from engine.run import simulate as real_simulate

            return real_simulate(config, market, shock)

        # First, acquire the lock with a slow simulation
        async def test_concurrent():
            # Start first simulation (will hold the lock)
            first_task = asyncio.create_task(
                client.post(
                    "/stress-test",
                    json={
                        "base": {
                            "tickers": ["AAPL"],
                            "weights": [1.0],
                            "initial_value": 100_000,
                            "horizon_days": 252,
                            "n_paths": 1_000,
                            "distribution": {"kind": "gaussian"},
                            "device": "cpu",
                            "seed": 42,
                        },
                        "shock": {
                            "shocks": [],
                            "shock_path": "gradual",
                            "corr_blend": 0.0,
                            "corr_overrides": [],
                        },
                    },
                )
            )

            # Give first request time to acquire lock
            await asyncio.sleep(0.1)

            # Second request should get GPU_BUSY
            second_response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

            # Health should still respond
            health_response = await client.get("/health")

            first_response = await first_task

            return first_response, second_response, health_response

        # Patch the GPU lock timeout to be very short for this test
        from api.gpu_lock import acquire_gpu_lock as real_acquire_gpu_lock

        def short_timeout_acquire_gpu_lock(timeout=30.0):
            return real_acquire_gpu_lock(timeout=0.01)

        with (
            patch(
                "api.routes.stress_test.market_data.fetch_market_data",
                return_value=mock_result,
            ),
            patch(
                "api.routes.stress_test.engine_simulate",
                side_effect=slow_engine_simulate,
            ),
            patch(
                "api.routes.stress_test.acquire_gpu_lock",
                new=short_timeout_acquire_gpu_lock,
            ),
        ):
            first_response, second_response, health_response = await test_concurrent()

        # First request should succeed
        assert first_response.status_code == 200

        # Second request should get GPU_BUSY (429)
        assert second_response.status_code == 429
        second_data = second_response.json()
        assert second_data["error"]["code"] == "GPU_BUSY"

        # Health should still respond 200
        assert health_response.status_code == 200
        assert health_response.json()["status"] == "ok"

    @pytest.mark.asyncio
    async def test_stress_test_lock_released_after_error(self, client: AsyncClient) -> None:
        """Lock is released after error so subsequent requests can proceed."""
        mock_result = _create_mock_market_result(["AAPL"])

        # Mock fetch_market_data to raise an error
        def mock_fetch_raises(*args, **kwargs):
            raise market_data.LiveFetchError("Simulated network error")

        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            side_effect=mock_fetch_raises,
        ):
            # First request fails with DATA_UNAVAILABLE
            response1 = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response1.status_code == 502
        assert response1.json()["error"]["code"] == "DATA_UNAVAILABLE"

        # Second request should work (lock was released)
        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response2 = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response2.status_code == 200

    @pytest.mark.asyncio
    async def test_stress_test_oom_returns_503_out_of_memory(self, client: AsyncClient) -> None:
        """Simulated OOM during stress test returns 503 OUT_OF_MEMORY."""
        mock_result = _create_mock_market_result(["AAPL"])

        # Mock engine_simulate to raise MemoryError
        def mock_raise_oom(*args, **kwargs):
            raise MemoryError("Simulated out of memory")

        with (
            patch(
                "api.routes.stress_test.market_data.fetch_market_data",
                return_value=mock_result,
            ),
            patch(
                "api.routes.stress_test.engine_simulate",
                side_effect=mock_raise_oom,
            ),
        ):
            response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "OUT_OF_MEMORY"
        assert "memory" in data["error"]["message"].lower()

        # Verify lock is released by making another request
        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response2 = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response2.status_code == 200

    @pytest.mark.asyncio
    async def test_stress_test_cupy_oom_returns_503_out_of_memory(
        self, client: AsyncClient
    ) -> None:
        """Simulated CuPy OOM during stress test returns 503 OUT_OF_MEMORY."""
        mock_result = _create_mock_market_result(["AAPL"])

        # Mock engine_simulate to raise a CuPy-style OOM error
        class CupyOutOfMemoryError(Exception):
            pass

        def mock_raise_cupy_oom(*args, **kwargs):
            raise CupyOutOfMemoryError("CUDA out of memory")

        with (
            patch(
                "api.routes.stress_test.market_data.fetch_market_data",
                return_value=mock_result,
            ),
            patch(
                "api.routes.stress_test.engine_simulate",
                side_effect=mock_raise_cupy_oom,
            ),
        ):
            response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "OUT_OF_MEMORY"
        assert "memory" in data["error"]["message"].lower()

        # Verify lock is released
        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response2 = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                    "shock": {
                        "shocks": [],
                        "shock_path": "gradual",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response2.status_code == 200

    @pytest.mark.asyncio
    async def test_stress_test_invalid_shock_price_shock_returns_422(
        self, client: AsyncClient
    ) -> None:
        """Invalid shock price_shock (outside [-0.9, 1.0]) returns 422."""
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                },
                "shock": {
                    "shocks": [
                        {
                            "target": {"scope": "all"},
                            "price_shock": -1.5,
                        }
                    ],
                    "shock_path": "instant",
                    "corr_blend": 0.0,
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_stress_test_corr_blend_bounds_returns_422(self, client: AsyncClient) -> None:
        """Invalid corr_blend (outside [0, 1]) returns 422."""
        response = await client.post(
            "/stress-test",
            json={
                "base": {
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                },
                "shock": {
                    "corr_blend": 1.5,
                    "shocks": [],
                    "shock_path": "gradual",
                    "corr_overrides": [],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_stress_test_both_runs_share_seed_and_device(self, client: AsyncClient) -> None:
        """Both baseline and stressed runs share seed, N, horizon and device."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.stress_test.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/stress-test",
                json={
                    "base": {
                        "tickers": ["AAPL", "MSFT"],
                        "weights": [0.6, 0.4],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 5_000,
                        "distribution": {"kind": "gaussian"},
                        "drift_mode": "shrunk",
                        "precision": "float32",
                        "device": "cpu",
                        "seed": 12345,
                    },
                    "shock": {
                        "shocks": [
                            {
                                "target": {"scope": "all"},
                                "price_shock": -0.1,
                                "drift_shift": 0.0,
                                "vol_mult": 1.0,
                            }
                        ],
                        "shock_path": "instant",
                        "corr_blend": 0.0,
                        "corr_overrides": [],
                    },
                },
            )

        assert response.status_code == 200
        data = response.json()

        # Both runs should have the same seed and device
        assert data["baseline"]["telemetry"]["seed"] == 12345
        assert data["stressed"]["telemetry"]["seed"] == 12345
        assert data["baseline"]["telemetry"]["device"] == "cpu"
        assert data["stressed"]["telemetry"]["device"] == "cpu"
        assert (
            data["baseline"]["telemetry"]["n_chunks"] == data["stressed"]["telemetry"]["n_chunks"]
        )
        assert (
            data["baseline"]["telemetry"]["chunk_size"]
            == data["stressed"]["telemetry"]["chunk_size"]
        )


class TestBenchmarkEndpoint:
    """Tests for GET /benchmark endpoint."""

    @pytest.mark.asyncio
    async def test_benchmark_404_when_no_results(self, client: AsyncClient, tmp_path: Path) -> None:
        """Returns 404 with 'Run make bench first' when no benchmark results exist."""
        # Temporarily change the results directory to an empty one
        import api.routes.benchmark as benchmark_module

        original_results_dir = benchmark_module.RESULTS_DIR
        benchmark_module.RESULTS_DIR = tmp_path

        try:
            response = await client.get("/benchmark")
            assert response.status_code == 404
            data = response.json()
            assert data["error"]["code"] == "NOT_FOUND"
            assert data["error"]["message"] == "Run make bench first"
        finally:
            benchmark_module.RESULTS_DIR = original_results_dir

    @pytest.mark.asyncio
    async def test_benchmark_returns_latest_result(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Returns the newest benchmark result file."""
        import api.routes.benchmark as benchmark_module

        original_results_dir = benchmark_module.RESULTS_DIR
        benchmark_module.RESULTS_DIR = tmp_path

        try:
            # Create two benchmark result files with different mtimes
            old_result = {
                "schema_version": 1,
                "timestamp": "2025-01-01T00:00:00Z",
                "environment": {
                    "gpu_name": "Test GPU",
                    "gpu_driver": "550.00",
                    "cupy_version": "13.0.0",
                    "cuda_version": "12.3",
                    "cpu_name": "Test CPU",
                    "blas_threads": 8,
                    "blas_library": "OpenBLAS",
                    "numpy_version": "1.26.0",
                    "python_version": "3.12.0",
                    "platform": "Linux-6.0-x86_64",
                },
                "settings": {
                    "n_assets": 4,
                    "n_steps": 252,
                    "dtype": "float32",
                    "seed": 42,
                    "initial_value": 100000.0,
                    "warmup_runs": 1,
                    "measured_runs": 5,
                    "slow_cpu_single_run": True,
                    "skip_slow": False,
                },
                "results": [],
                "markdown": "test",
            }
            new_result = {
                "schema_version": 1,
                "timestamp": "2025-12-31T12:00:00Z",
                "environment": {
                    "gpu_name": "Test GPU 2",
                    "gpu_driver": "560.00",
                    "cupy_version": "13.1.0",
                    "cuda_version": "12.4",
                    "cpu_name": "Test CPU 2",
                    "blas_threads": 16,
                    "blas_library": "OpenBLAS",
                    "numpy_version": "1.27.0",
                    "python_version": "3.12.1",
                    "platform": "Linux-6.1-x86_64",
                },
                "settings": {
                    "n_assets": 4,
                    "n_steps": 252,
                    "dtype": "float32",
                    "seed": 42,
                    "initial_value": 100000.0,
                    "warmup_runs": 1,
                    "measured_runs": 5,
                    "slow_cpu_single_run": True,
                    "skip_slow": False,
                },
                "results": [
                    {
                        "n_paths": 100_000,
                        "paths_label": "100k",
                        "cpu_seconds": 1.0,
                        "cpu_measurements_seconds": [1.0, 1.1, 1.0, 1.0, 1.0],
                        "cpu_measured_runs": 5,
                        "cpu_single_run": False,
                        "cpu_skipped": False,
                        "gpu_seconds": 0.1,
                        "gpu_measurements_seconds": [0.1, 0.1, 0.1, 0.1, 0.1],
                        "gpu_measured_runs": 5,
                        "speedup": 10.0,
                        "gpu_paths_per_sec": 1_000_000,
                        "peak_vram_mib": 100.0,
                        "gpu_chunk_size": 65536,
                        "gpu_n_chunks": 2,
                    }
                ],
                "markdown": "test markdown",
            }

            old_file = tmp_path / "bench_20250101T000000Z.json"
            new_file = tmp_path / "bench_20251231T120000Z.json"

            old_file.write_text(json.dumps(old_result))
            # Ensure the new file has a later mtime
            import time

            time.sleep(0.01)
            new_file.write_text(json.dumps(new_result))

            response = await client.get("/benchmark")
            assert response.status_code == 200
            data = response.json()

            # Should return the newer result
            assert data["environment"]["gpu_name"] == "Test GPU 2"
            assert data["environment"]["cupy_version"] == "13.1.0"
            assert len(data["results"]) == 1
            assert data["results"][0]["n_paths"] == 100_000
        finally:
            benchmark_module.RESULTS_DIR = original_results_dir

    @pytest.mark.asyncio
    async def test_benchmark_handles_corrupted_file(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Returns 500 if the newest file is corrupted."""
        import api.routes.benchmark as benchmark_module

        original_results_dir = benchmark_module.RESULTS_DIR
        benchmark_module.RESULTS_DIR = tmp_path

        try:
            # Create a corrupted JSON file
            corrupted_file = tmp_path / "bench_20251231T120000Z.json"
            corrupted_file.write_text("not valid json")

            response = await client.get("/benchmark")
            assert response.status_code == 500
            data = response.json()
            assert data["error"]["code"] == "INTERNAL"
            assert "Failed to read benchmark result" in data["error"]["message"]
        finally:
            benchmark_module.RESULTS_DIR = original_results_dir

    @pytest.mark.asyncio
    async def test_benchmark_response_matches_schema(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Response matches the BenchmarkResponse schema with all required fields."""
        import api.routes.benchmark as benchmark_module

        original_results_dir = benchmark_module.RESULTS_DIR
        benchmark_module.RESULTS_DIR = tmp_path

        try:
            result = {
                "schema_version": 1,
                "timestamp": "2025-12-31T12:00:00Z",
                "environment": {
                    "gpu_name": "Test GPU",
                    "gpu_driver": "550.00",
                    "cupy_version": "13.0.0",
                    "cuda_version": "12.3",
                    "cpu_name": "Test CPU",
                    "blas_threads": 8,
                    "blas_library": "OpenBLAS",
                    "numpy_version": "1.26.0",
                    "python_version": "3.12.0",
                    "platform": "Linux-6.0-x86_64",
                },
                "settings": {
                    "n_assets": 4,
                    "n_steps": 252,
                    "dtype": "float32",
                    "seed": 42,
                    "initial_value": 100000.0,
                    "warmup_runs": 1,
                    "measured_runs": 5,
                    "slow_cpu_single_run": True,
                    "skip_slow": False,
                },
                "results": [
                    {
                        "n_paths": 100_000,
                        "paths_label": "100k",
                        "cpu_seconds": 1.0,
                        "cpu_measurements_seconds": [1.0, 1.1, 1.0, 1.0, 1.0],
                        "cpu_measured_runs": 5,
                        "cpu_single_run": False,
                        "cpu_skipped": False,
                        "gpu_seconds": 0.1,
                        "gpu_measurements_seconds": [0.1, 0.1, 0.1, 0.1, 0.1],
                        "gpu_measured_runs": 5,
                        "speedup": 10.0,
                        "gpu_paths_per_sec": 1_000_000,
                        "peak_vram_mib": 100.0,
                        "gpu_chunk_size": 65536,
                        "gpu_n_chunks": 2,
                    }
                ],
                "markdown": "test markdown",
            }

            result_file = tmp_path / "bench_20251231T120000Z.json"
            result_file.write_text(json.dumps(result))

            response = await client.get("/benchmark")
            assert response.status_code == 200
            data = response.json()

            # Check all required top-level fields
            assert "schema_version" in data
            assert "timestamp" in data
            assert "environment" in data
            assert "settings" in data
            assert "results" in data
            assert "markdown" in data

            # Check environment fields
            env = data["environment"]
            assert "gpu_name" in env
            assert "gpu_driver" in env
            assert "cupy_version" in env
            assert "cuda_version" in env
            assert "cpu_name" in env
            assert "blas_threads" in env
            assert "blas_library" in env
            assert "numpy_version" in env
            assert "python_version" in env
            assert "platform" in env

            # Check settings fields
            settings = data["settings"]
            assert "n_assets" in settings
            assert "n_steps" in settings
            assert "dtype" in settings
            assert "seed" in settings
            assert "initial_value" in settings
            assert "warmup_runs" in settings
            assert "measured_runs" in settings
            assert "slow_cpu_single_run" in settings
            assert "skip_slow" in settings

            # Check results fields
            assert len(data["results"]) == 1
            res = data["results"][0]
            assert "n_paths" in res
            assert "paths_label" in res
            assert "cpu_seconds" in res
            assert "cpu_measurements_seconds" in res
            assert "cpu_measured_runs" in res
            assert "cpu_single_run" in res
            assert "cpu_skipped" in res
            assert "gpu_seconds" in res
            assert "gpu_measurements_seconds" in res
            assert "gpu_measured_runs" in res
            assert "speedup" in res
            assert "gpu_paths_per_sec" in res
            assert "peak_vram_mib" in res
            assert "gpu_chunk_size" in res
            assert "gpu_n_chunks" in res
        finally:
            benchmark_module.RESULTS_DIR = original_results_dir
