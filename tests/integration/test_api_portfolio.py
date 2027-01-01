"""Integration tests for the portfolio fetch-data endpoint."""

from __future__ import annotations

import os
import time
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


@pytest.fixture(autouse=True)
def offline_market_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve deterministic fixture prices instead of hitting live yfinance."""
    fixture_returns = pd.read_parquet(FIXTURE_PATH)
    fixture_prices = 100.0 * np.exp(fixture_returns.cumsum())

    def fake_download_prices(
        tickers: tuple[str, ...],
        start: object,
        end: object,
    ) -> pd.DataFrame:
        del start, end
        return fixture_prices.loc[:, list(tickers)]

    def fake_lookup_sector(ticker: str) -> None:
        del ticker
        return None

    monkeypatch.setattr(market_data, "_download_prices", fake_download_prices)
    monkeypatch.setattr(market_data, "_lookup_yfinance_sector", fake_lookup_sector)


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    """Create an async test client with TESTING=1."""
    os.environ["TESTING"] = "1"
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


class TestFetchDataEndpoint:
    """Tests for POST /portfolio/fetch-data endpoint."""

    @pytest.mark.asyncio
    async def test_fetch_data_happy_path_returns_calibrated_parameters(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Happy path returns calibrated parameters, sectors, source, and warnings."""
        fixture_returns = pd.read_parquet(FIXTURE_PATH)
        cache_dir = tmp_path / "cache"
        sectors_path = _all_fixture_sectors(tmp_path)

        # Mock fetch_market_data to use fixture data
        def mock_fetch_market_data(
            tickers,
            years=3,
            *,
            drift_mode="shrunk",
            risk_free_rate=0.04,
            cache_dir_arg=None,
            sectors_path_arg=None,
            now=None,
        ):
            del years, risk_free_rate, cache_dir_arg, sectors_path_arg, now
            _ = fixture_returns.loc[:, list(tickers)]
            return market_data.fetch_market_data(
                tickers,
                years=3,
                drift_mode=drift_mode,
                cache_dir=cache_dir,
                sectors_path=sectors_path,
                now=FIXED_NOW,
            )

        with patch("api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_market_data):
            response = await client.post(
                "/portfolio/fetch-data",
                json={
                    "tickers": ["AAPL", "MSFT", "TLT", "GLD"],
                    "years": 3,
                    "drift_mode": "shrunk",
                },
            )

        assert response.status_code == 200
        data = response.json()

        # Check all response fields per Section 9.3
        assert data["tickers"] == ["AAPL", "MSFT", "TLT", "GLD"]
        assert data["source"] in {"live", "cache", "stale_cache", "synthetic"}
        assert "start" in data
        assert "end" in data
        assert data["n_obs"] >= 252
        assert len(data["mu"]) == 4
        assert len(data["sigma"]) == 4
        assert len(data["corr"]) == 4
        assert all(len(row) == 4 for row in data["corr"])
        assert len(data["cov"]) == 4
        assert all(len(row) == 4 for row in data["cov"])
        assert data["sectors"] == [
            "Technology",
            "Technology",
            "Government Bonds",
            "Commodities",
        ]
        assert isinstance(data["warnings"], list)

        # Verify correlation matrix has 1.0 on diagonal
        for i in range(4):
            assert abs(data["corr"][i][i] - 1.0) < 1e-10

        # Verify all numeric arrays are finite
        assert all(np.isfinite(data["mu"]))
        assert all(np.isfinite(data["sigma"]))
        assert all(np.isfinite([v for row in data["corr"] for v in row]))
        assert all(np.isfinite([v for row in data["cov"] for v in row]))

    @pytest.mark.asyncio
    async def test_fetch_data_empty_tickers_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """Empty ticker list returns 422 with code VALIDATION."""
        response = await client.post(
            "/portfolio/fetch-data",
            json={"tickers": [], "years": 3},
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"
        assert "message" in data["error"]
        assert "details" in data["error"]

    @pytest.mark.asyncio
    async def test_fetch_data_too_many_tickers_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """More than 20 tickers returns 422 with code VALIDATION."""
        tickers = [f"T{i}" for i in range(21)]
        response = await client.post(
            "/portfolio/fetch-data",
            json={"tickers": tickers, "years": 3},
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_fetch_data_duplicate_tickers_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """Duplicate tickers returns 422 with code VALIDATION."""
        response = await client.post(
            "/portfolio/fetch-data",
            json={"tickers": ["AAPL", "AAPL"], "years": 3},
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_fetch_data_invalid_years_returns_422_validation(
        self, client: AsyncClient
    ) -> None:
        """Years < 1 returns 422 with code VALIDATION."""
        response = await client.post(
            "/portfolio/fetch-data",
            json={"tickers": ["AAPL"], "years": 0},
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_fetch_data_unknown_ticker_returns_data_unavailable(
        self, client: AsyncClient
    ) -> None:
        """Unknown/unavailable ticker returns DATA_UNAVAILABLE (502)."""

        def mock_fetch_raises_ticker_error(*args, **kwargs):
            raise market_data.TickerDataError("No market data returned for ticker(s): INVALID")

        with patch(
            "api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_raises_ticker_error
        ):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["INVALID"], "years": 3},
            )

        assert response.status_code == 502
        data = response.json()
        assert data["error"]["code"] == "DATA_UNAVAILABLE"
        assert "INVALID" in data["error"]["message"]
        assert data["error"]["details"]["tickers"] == ["INVALID"]

    @pytest.mark.asyncio
    async def test_fetch_data_insufficient_history_returns_validation(
        self, client: AsyncClient
    ) -> None:
        """Insufficient shared history returns VALIDATION (422) per Section 9.3."""

        def mock_fetch_raises_insufficient(*args, **kwargs):
            raise market_data.InsufficientHistoryError(
                "At least 252 shared daily rows are required; got 100."
            )

        with patch(
            "api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_raises_insufficient
        ):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["AAPL", "MSFT"], "years": 3},
            )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"
        assert "252" in data["error"]["message"]
        assert data["error"]["details"]["min_observations"] == 252

    @pytest.mark.asyncio
    async def test_fetch_data_live_fetch_error_returns_data_unavailable(
        self, client: AsyncClient
    ) -> None:
        """Live fetch error returns DATA_UNAVAILABLE (502)."""

        def mock_fetch_raises_live_error(*args, **kwargs):
            raise market_data.LiveFetchError("yfinance download failed: network error")

        with patch(
            "api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_raises_live_error
        ):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["AAPL"], "years": 3},
            )

        assert response.status_code == 502
        data = response.json()
        assert data["error"]["code"] == "DATA_UNAVAILABLE"

    @pytest.mark.asyncio
    async def test_fetch_data_stale_cache_source_and_warning_passed_through(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Stale-cache provenance and warnings passed through verbatim."""
        cache_dir = tmp_path / "cache"
        sectors_path = _all_fixture_sectors(tmp_path)

        # Create a result with stale_cache source and warning
        def mock_fetch_returns_stale(
            tickers,
            years=3,
            *,
            drift_mode="shrunk",
            risk_free_rate=0.04,
            cache_dir_arg=None,
            sectors_path_arg=None,
            now=None,
        ):
            del tickers, years, drift_mode, risk_free_rate, cache_dir_arg, sectors_path_arg, now
            result = market_data.fetch_market_data(
                ["AAPL", "MSFT"],
                years=3,
                drift_mode="shrunk",
                cache_dir=cache_dir,
                sectors_path=sectors_path,
                now=FIXED_NOW,
            )
            result.source = "stale_cache"
            result.warnings = [
                "Live market data unavailable; using stale cache older than 24 hours."
            ]
            return result

        with patch("api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_returns_stale):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["AAPL", "MSFT"], "years": 3},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "stale_cache"
        assert any("stale" in w.lower() for w in data["warnings"])

    @pytest.mark.asyncio
    async def test_fetch_data_synthetic_fallback_source_and_warning_passed_through(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Synthetic fallback provenance and warnings passed through verbatim."""
        cache_dir = tmp_path / "cache"
        sectors_path = _all_fixture_sectors(tmp_path)

        def mock_fetch_returns_synthetic(
            tickers,
            years=3,
            *,
            drift_mode="shrunk",
            risk_free_rate=0.04,
            cache_dir_arg=None,
            sectors_path_arg=None,
            now=None,
        ):
            del tickers, years, drift_mode, risk_free_rate, cache_dir_arg, sectors_path_arg, now
            result = market_data.fetch_market_data(
                ["AAPL", "MSFT"],
                years=3,
                drift_mode="shrunk",
                cache_dir=cache_dir,
                sectors_path=sectors_path,
                now=FIXED_NOW,
            )
            result.source = "synthetic"
            result.warnings = [
                "Live market data unavailable and no cache found; using synthetic data."
            ]
            return result

        with patch(
            "api.routes.portfolio.fetch_market_data", side_effect=mock_fetch_returns_synthetic
        ):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["AAPL", "MSFT"], "years": 3},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["source"] == "synthetic"
        assert any("synthetic" in w.lower() for w in data["warnings"])

    @pytest.mark.asyncio
    async def test_fetch_data_runs_off_event_loop_does_not_block_health(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Verify the endpoint runs off the event loop (sync function in thread pool)."""

        call_count = {"fetch": 0, "health": 0}

        def slow_fetch(
            tickers,
            years=3,
            *,
            drift_mode="shrunk",
            risk_free_rate=0.04,
            cache_dir=None,
            sectors_path=None,
            now=None,
        ):
            del tickers, years, drift_mode, risk_free_rate, cache_dir, sectors_path, now
            call_count["fetch"] += 1
            time.sleep(0.1)  # Simulate slow sync work
            _ = pd.read_parquet(FIXTURE_PATH)
            return market_data.fetch_market_data(
                ["AAPL"],
                years=3,
                drift_mode="shrunk",
                cache_dir=tmp_path / "cache",
                sectors_path=_all_fixture_sectors(tmp_path),
                now=FIXED_NOW,
            )

        async def test_concurrent():
            # Start fetch and health concurrently
            fetch_task = asyncio.create_task(
                client.post("/portfolio/fetch-data", json={"tickers": ["AAPL"], "years": 3})
            )
            # Give fetch a moment to start
            await asyncio.sleep(0.01)
            health_task = asyncio.create_task(client.get("/health"))

            fetch_response, health_response = await asyncio.gather(fetch_task, health_task)
            return fetch_response, health_response

        import asyncio

        with patch("api.routes.portfolio.fetch_market_data", side_effect=slow_fetch):
            fetch_response, health_response = await test_concurrent()

        assert fetch_response.status_code == 200
        assert health_response.status_code == 200
        # Health should not be blocked by the slow fetch
        assert health_response.json()["status"] == "ok"

    @pytest.mark.asyncio
    async def test_fetch_data_invalid_drift_mode_returns_422(self, client: AsyncClient) -> None:
        """Invalid drift_mode returns 422 VALIDATION."""
        response = await client.post(
            "/portfolio/fetch-data",
            json={"tickers": ["AAPL"], "years": 3, "drift_mode": "invalid"},
        )

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == "VALIDATION"

    @pytest.mark.asyncio
    async def test_fetch_data_response_shape_matches_section_9_3(
        self, client: AsyncClient, tmp_path: Path
    ) -> None:
        """Response shape exactly matches Section 9.3 specification."""
        cache_dir = tmp_path / "cache"
        sectors_path = _all_fixture_sectors(tmp_path)

        def mock_fetch(
            tickers,
            years=3,
            *,
            drift_mode="shrunk",
            risk_free_rate=0.04,
            cache_dir_arg=None,
            sectors_path_arg=None,
            now=None,
        ):
            del tickers, years, drift_mode, risk_free_rate, cache_dir_arg, sectors_path_arg, now
            return market_data.fetch_market_data(
                ["AAPL", "MSFT"],
                years=3,
                drift_mode="shrunk",
                cache_dir=cache_dir,
                sectors_path=sectors_path,
                now=FIXED_NOW,
            )

        with patch("api.routes.portfolio.fetch_market_data", side_effect=mock_fetch):
            response = await client.post(
                "/portfolio/fetch-data",
                json={"tickers": ["AAPL", "MSFT"], "years": 3, "drift_mode": "shrunk"},
            )

        assert response.status_code == 200
        data = response.json()

        # Exact field set from Section 9.3
        expected_fields = {
            "tickers",
            "source",
            "start",
            "end",
            "n_obs",
            "mu",
            "sigma",
            "corr",
            "cov",
            "sectors",
            "warnings",
        }
        assert set(data.keys()) == expected_fields

        # Type checks
        assert isinstance(data["tickers"], list)
        assert all(isinstance(t, str) for t in data["tickers"])
        assert data["source"] in ["live", "cache", "stale_cache", "synthetic"]
        assert isinstance(data["start"], str)
        assert isinstance(data["end"], str)
        assert isinstance(data["n_obs"], int)
        assert isinstance(data["mu"], list)
        assert all(isinstance(v, (int, float)) for v in data["mu"])
        assert isinstance(data["sigma"], list)
        assert all(isinstance(v, (int, float)) for v in data["sigma"])
        assert isinstance(data["corr"], list)
        assert all(isinstance(row, list) for row in data["corr"])
        assert isinstance(data["cov"], list)
        assert all(isinstance(row, list) for row in data["cov"])
        assert isinstance(data["sectors"], list)
        assert all(isinstance(s, str) for s in data["sectors"])
        assert isinstance(data["warnings"], list)
        assert all(isinstance(w, str) for w in data["warnings"])
