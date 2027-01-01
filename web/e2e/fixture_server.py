"""Offline fixture-backed API server for Playwright E2E tests.

Replaces ``engine.market_data.fetch_market_data`` with the checked-in parquet
fixture so E2E runs never call Yahoo Finance or touch the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn

from api.main import app
from engine import market_data
from engine.types import DriftMode

FIXTURE_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "returns.parquet"
FIXTURE_SECTORS = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "TLT": "Government Bonds",
    "GLD": "Commodities",
}


def _fixture_fetch_market_data(
    tickers: Sequence[str],
    years: int = market_data.DEFAULT_YEARS,
    *,
    drift_mode: DriftMode = "shrunk",
    risk_free_rate: float = market_data.DEFAULT_RISK_FREE_RATE,
    cache_dir: Path | None = None,
    sectors_path: Path | None = None,
    now: datetime | None = None,
) -> market_data.MarketDataResult:
    del years, cache_dir, sectors_path, now
    normalized = [str(ticker).strip() for ticker in tickers]
    frame = pd.read_parquet(FIXTURE_PATH)
    missing = [ticker for ticker in normalized if ticker not in frame.columns]
    if missing:
        raise market_data.TickerDataError(f"No fixture data for ticker(s): {', '.join(missing)}")
    returns = frame.loc[:, normalized].astype(np.float64)
    calibration = market_data.calibrate_returns(
        returns,
        drift_mode=drift_mode,
        risk_free_rate=risk_free_rate,
    )
    return market_data.MarketDataResult(
        tickers=tuple(normalized),
        source="synthetic",
        start=calibration.start,
        end=calibration.end,
        n_obs=calibration.n_obs,
        mu=calibration.mu,
        sigma=calibration.sigma,
        corr=calibration.corr,
        cov=calibration.cov,
        sectors=[FIXTURE_SECTORS.get(ticker, "Unknown") for ticker in normalized],
        warnings=["Offline fixture data for Playwright E2E tests."],
        returns=returns,
    )


market_data.fetch_market_data = _fixture_fetch_market_data


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
