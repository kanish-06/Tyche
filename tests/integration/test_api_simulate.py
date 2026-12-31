"""Integration tests for the simulate endpoint."""

from __future__ import annotations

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


class TestSimulateEndpoint:
    """Tests for POST /simulate endpoint."""

    @pytest.mark.asyncio
    async def test_simulate_happy_path_returns_all_metrics(self, client: AsyncClient) -> None:
        """Happy path returns all Section 9.4 metrics and metadata."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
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
            )

        assert response.status_code == 200
        data = response.json()

        # Check all response fields per Section 9.4
        assert "run_id" in data
        assert data["data_source"] in {"live", "cache", "stale_cache", "synthetic"}

        # Metrics
        metrics = data["metrics"]
        assert "p10" in metrics
        assert "p50" in metrics
        assert "p90" in metrics
        assert "mean_terminal" in metrics
        assert "var_95" in metrics
        assert "var_99" in metrics
        assert "cvar_95" in metrics
        assert "cvar_99" in metrics
        assert "prob_loss" in metrics
        assert "prob_ruin" in metrics
        assert "mdd_p50" in metrics
        assert "mdd_p95" in metrics
        assert "mdd_p99" in metrics
        assert "component_cvar_95" in metrics
        assert len(metrics["component_cvar_95"]) == 2
        for comp in metrics["component_cvar_95"]:
            assert "name" in comp
            assert "value" in comp

        # Fan chart
        fan = data["fan"]
        assert "days" in fan
        assert "p5" in fan
        assert "p10" in fan
        assert "p25" in fan
        assert "p50" in fan
        assert "p75" in fan
        assert "p90" in fan
        assert "p95" in fan
        assert "sample_paths" in fan
        assert "paths_used" in fan
        assert fan["paths_used"] <= 100_000
        assert len(fan["sample_paths"]) <= 50

        # Histograms
        assert "histogram" in data
        assert "edges" in data["histogram"]
        assert "counts" in data["histogram"]
        assert len(data["histogram"]["edges"]) == 101
        assert len(data["histogram"]["counts"]) == 100
        assert sum(data["histogram"]["counts"]) == 10_000

        assert "drawdown_histogram" in data
        assert "edges" in data["drawdown_histogram"]
        assert "counts" in data["drawdown_histogram"]

        # Telemetry
        telemetry = data["telemetry"]
        assert telemetry["device"] == "cpu"
        assert "device_name" in telemetry
        assert telemetry["elapsed_ms"] > 0
        assert telemetry["paths_per_sec"] > 0
        assert telemetry["chunk_size"] > 0
        assert telemetry["n_chunks"] > 0
        assert telemetry["precision"] == "float32"
        assert telemetry["seed"] == 42
        assert telemetry["clipped_returns"] == 0

        # Warnings
        assert "warnings" in data
        assert isinstance(data["warnings"], list)

    @pytest.mark.asyncio
    async def test_simulate_student_t_returns_none_mean_terminal(self, client: AsyncClient) -> None:
        """Student-t distribution returns mean_terminal=None."""
        mock_result = _create_mock_market_result(["AAPL"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 5_000,
                    "distribution": {"kind": "student_t", "df": 5},
                    "drift_mode": "shrunk",
                    "precision": "float32",
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["metrics"]["mean_terminal"] is None
        assert data["telemetry"]["clipped_returns"] >= 0

    @pytest.mark.asyncio
    async def test_simulate_invalid_request_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """Invalid request payload returns 422 with VALIDATION code."""
        # Missing required field (weights)
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL"],
                "initial_value": 100_000,
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"
        assert "message" in data["error"]
        assert "details" in data["error"]

    @pytest.mark.asyncio
    async def test_simulate_weights_dont_sum_to_one_returns_422(self, client: AsyncClient) -> None:
        """Weights not summing to 1 returns 422 with VALIDATION code."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL", "MSFT"],
                "weights": [0.5, 0.3],
                "initial_value": 100_000,
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_negative_weight_returns_422(self, client: AsyncClient) -> None:
        """Negative weight returns 422 with VALIDATION code."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL", "MSFT"],
                "weights": [-0.1, 1.1],
                "initial_value": 100_000,
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_duplicate_tickers_returns_422(self, client: AsyncClient) -> None:
        """Duplicate tickers returns 422 with VALIDATION code."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL", "AAPL"],
                "weights": [0.5, 0.5],
                "initial_value": 100_000,
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_exceeding_work_limit_returns_422_work_limit(
        self, client: AsyncClient
    ) -> None:
        """Exceeding work limit returns 422 with WORK_LIMIT code."""
        # CPU limit is 1e9: n_paths * horizon_days * n_assets
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL", "MSFT"],
                "weights": [0.5, 0.5],
                "initial_value": 100_000,
                "horizon_days": 2520,
                "n_paths": 10_000_000,
                "device": "cpu",
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "WORK_LIMIT"
        assert "exceeds limit" in data["error"]["message"]
        assert "device" in data["error"]["details"]

    @pytest.mark.asyncio
    async def test_simulate_concurrent_contention_returns_429_gpu_busy(
        self, client: AsyncClient
    ) -> None:
        """Concurrent simulation contention returns 429 GPU_BUSY while health responds."""
        import asyncio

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
                    "/simulate",
                    json={
                        "tickers": ["AAPL"],
                        "weights": [1.0],
                        "initial_value": 100_000,
                        "horizon_days": 252,
                        "n_paths": 1_000,
                        "distribution": {"kind": "gaussian"},
                        "device": "cpu",
                        "seed": 42,
                    },
                )
            )

            # Give first request time to acquire lock
            await asyncio.sleep(0.1)

            # Second request should get GPU_BUSY
            second_response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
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
                "api.routes.simulate.market_data.fetch_market_data",
                return_value=mock_result,
            ),
            patch(
                "api.routes.simulate.engine_simulate",
                side_effect=slow_engine_simulate,
            ),
            patch(
                "api.routes.simulate.acquire_gpu_lock",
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
    async def test_simulate_lock_released_after_error(self, client: AsyncClient) -> None:
        """Lock is released after error so subsequent requests can proceed."""
        mock_result = _create_mock_market_result(["AAPL"])

        # Mock fetch_market_data to raise an error
        def mock_fetch_raises(*args, **kwargs):
            raise market_data.LiveFetchError("Simulated network error")

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            side_effect=mock_fetch_raises,
        ):
            # First request fails with DATA_UNAVAILABLE
            response1 = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response1.status_code == 502
        assert response1.json()["error"]["code"] == "DATA_UNAVAILABLE"

        # Second request should work (lock was released)
        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response2 = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response2.status_code == 200

    @pytest.mark.asyncio
    async def test_simulate_with_shock_spec(self, client: AsyncClient) -> None:
        """Simulation with shock specification works correctly."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL", "MSFT"],
                    "weights": [0.6, 0.4],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 5_000,
                    "distribution": {"kind": "gaussian"},
                    "drift_mode": "shrunk",
                    "precision": "float32",
                    "device": "cpu",
                    "seed": 42,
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
        assert isinstance(data["warnings"], list)

    @pytest.mark.asyncio
    async def test_simulate_with_protective_put(self, client: AsyncClient) -> None:
        """Simulation with protective put works correctly."""
        mock_result = _create_mock_market_result(["AAPL"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 5_000,
                    "distribution": {"kind": "gaussian"},
                    "drift_mode": "shrunk",
                    "precision": "float32",
                    "device": "cpu",
                    "seed": 42,
                    "put_strike_pct": 0.95,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert any("protective put" in w.lower() for w in data["warnings"])

    @pytest.mark.asyncio
    async def test_simulate_rebalance_every(self, client: AsyncClient) -> None:
        """Simulation with rebalance_every works correctly."""
        mock_result = _create_mock_market_result(["AAPL", "MSFT"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL", "MSFT"],
                    "weights": [0.6, 0.4],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 5_000,
                    "distribution": {"kind": "gaussian"},
                    "drift_mode": "shrunk",
                    "precision": "float32",
                    "device": "cpu",
                    "seed": 42,
                    "rebalance_every": 21,
                },
            )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_simulate_invalid_distribution_kind_returns_422(
        self, client: AsyncClient
    ) -> None:
        """Invalid distribution kind returns 422 VALIDATION."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL"],
                "weights": [1.0],
                "initial_value": 100_000,
                "distribution": {"kind": "invalid"},
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_invalid_shock_price_shock_returns_422(
        self, client: AsyncClient
    ) -> None:
        """Invalid shock price_shock (outside [-0.9, 1.0]) returns 422."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL"],
                "weights": [1.0],
                "initial_value": 100_000,
                "shock": {
                    "shocks": [
                        {
                            "target": {"scope": "all"},
                            "price_shock": -1.5,
                        }
                    ],
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_corr_blend_bounds_returns_422(self, client: AsyncClient) -> None:
        """Invalid corr_blend (outside [0, 1]) returns 422."""
        response = await client.post(
            "/simulate",
            json={
                "tickers": ["AAPL"],
                "weights": [1.0],
                "initial_value": 100_000,
                "shock": {
                    "corr_blend": 1.5,
                },
            },
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_simulate_data_source_propagated(self, client: AsyncClient) -> None:
        """Data source from market data is propagated to response."""
        mock_result = _create_mock_market_result(["AAPL"], source="synthetic")

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["data_source"] == "synthetic"

    @pytest.mark.asyncio
    async def test_simulate_precision_float64(self, client: AsyncClient) -> None:
        """Simulation with float64 precision works."""
        mock_result = _create_mock_market_result(["AAPL"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "precision": "float64",
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["telemetry"]["precision"] == "float64"

    @pytest.mark.asyncio
    async def test_simulate_jump_diffusion(self, client: AsyncClient) -> None:
        """Jump diffusion distribution works."""
        mock_result = _create_mock_market_result(["AAPL"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 5_000,
                    "distribution": {
                        "kind": "jump",
                        "jump": {"lam": 0.5, "mu_j": -0.1, "sigma_j": 0.08},
                    },
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["metrics"]["mean_terminal"] is not None

    @pytest.mark.asyncio
    async def test_simulate_device_auto(self, client: AsyncClient) -> None:
        """Device auto selection works."""
        mock_result = _create_mock_market_result(["AAPL"])

        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "auto",
                    "seed": 42,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["telemetry"]["device"] in ["gpu", "cpu"]


class TestSimulateOOM:
    """Tests for OOM handling."""

    @pytest.mark.asyncio
    async def test_simulate_oom_returns_503_out_of_memory(self, client: AsyncClient) -> None:
        """Simulated OOM during simulation returns 503 OUT_OF_MEMORY."""
        mock_result = _create_mock_market_result(["AAPL"])

        # Mock engine_simulate to raise MemoryError
        def mock_raise_oom(*args, **kwargs):
            raise MemoryError("Simulated out of memory")

        with (
            patch(
                "api.routes.simulate.market_data.fetch_market_data",
                return_value=mock_result,
            ),
            patch(
                "api.routes.simulate.engine_simulate",
                side_effect=mock_raise_oom,
            ),
        ):
            response = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response.status_code == 503
        data = response.json()
        assert data["error"]["code"] == "OUT_OF_MEMORY"
        assert "memory" in data["error"]["message"].lower()

        # Verify lock is released by making another request
        with patch(
            "api.routes.simulate.market_data.fetch_market_data",
            return_value=mock_result,
        ):
            response2 = await client.post(
                "/simulate",
                json={
                    "tickers": ["AAPL"],
                    "weights": [1.0],
                    "initial_value": 100_000,
                    "horizon_days": 252,
                    "n_paths": 1_000,
                    "distribution": {"kind": "gaussian"},
                    "device": "cpu",
                    "seed": 42,
                },
            )

        assert response2.status_code == 200
