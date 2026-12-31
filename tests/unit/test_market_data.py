"""Offline unit tests for market-data calibration, cache and fallbacks."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from engine import market_data
from engine.market_data import (
    InsufficientHistoryError,
    LiveFetchError,
    TickerDataError,
    calibrate_returns,
    fetch_market_data,
    resolve_sectors,
)

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "returns.parquet"
TRADING_DAYS = 252.0
FIXED_NOW = datetime(2025, 6, 2, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def fixture_returns() -> pd.DataFrame:
    return pd.read_parquet(FIXTURE_PATH)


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


def _price_panel(
    tickers: list[str],
    n_rows: int = 300,
    start: str = "2021-01-04",
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_rows, name="Date")
    data: dict[str, np.ndarray] = {}
    for index, ticker in enumerate(tickers):
        time = np.linspace(0.0, 0.5 + 0.1 * index, n_rows)
        data[ticker] = 100.0 * np.exp(time)
    return pd.DataFrame(data, index=dates)


def test_fixture_parquet_is_deterministic_252_plus_4_tickers(
    fixture_returns: pd.DataFrame,
) -> None:
    assert list(fixture_returns.columns) == ["AAPL", "MSFT", "TLT", "GLD"]
    assert len(fixture_returns) >= 252
    assert isinstance(fixture_returns.index, pd.DatetimeIndex)
    assert np.all(np.isfinite(fixture_returns.to_numpy(dtype=np.float64)))


def test_calibrate_returns_math_matches_formulas(fixture_returns: pd.DataFrame) -> None:
    frame = fixture_returns
    calibration = calibrate_returns(frame, drift_mode="historical")

    values = frame.to_numpy(dtype=np.float64)
    expected_sigma = values.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
    expected_corr = np.corrcoef(values, rowvar=False)
    expected_cov = expected_corr * np.outer(expected_sigma, expected_sigma)
    expected_log_drift = values.mean(axis=0) * TRADING_DAYS
    expected_mu = expected_log_drift + 0.5 * expected_sigma**2

    assert calibration.n_obs == len(frame)
    assert calibration.start == frame.index.min().strftime("%Y-%m-%d")
    assert calibration.end == frame.index.max().strftime("%Y-%m-%d")
    np.testing.assert_allclose(calibration.sigma, expected_sigma, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(calibration.corr, expected_corr, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(calibration.cov, expected_cov, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(calibration.mu, expected_mu, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("drift_mode", ["shrunk", "historical", "risk_free"])
def test_calibrate_returns_drift_modes(
    fixture_returns: pd.DataFrame,
    drift_mode: str,
) -> None:
    risk_free_rate = 0.03
    values = fixture_returns.to_numpy(dtype=np.float64)
    sigma = values.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
    mu_historical = values.mean(axis=0) * TRADING_DAYS + 0.5 * sigma**2
    if drift_mode == "historical":
        expected_mu = mu_historical
    elif drift_mode == "shrunk":
        expected_mu = 0.5 * mu_historical + 0.5 * risk_free_rate
    else:
        expected_mu = np.full(values.shape[1], risk_free_rate, dtype=np.float64)

    calibration = calibrate_returns(
        fixture_returns,
        drift_mode=drift_mode,  # type: ignore[arg-type]
        risk_free_rate=risk_free_rate,
    )

    np.testing.assert_allclose(calibration.mu, expected_mu, rtol=1e-12, atol=1e-14)


def test_calibrate_returns_validation(fixture_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="DataFrame"):
        calibrate_returns([1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one column"):
        calibrate_returns(fixture_returns.iloc[:, :0])
    with pytest.raises(ValueError, match="drift_mode"):
        calibrate_returns(fixture_returns, drift_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="risk_free_rate"):
        calibrate_returns(fixture_returns, risk_free_rate=float("nan"))
    with pytest.raises(ValueError, match="at least 2"):
        calibrate_returns(fixture_returns.iloc[:1])
    with pytest.raises(ValueError, match="missing"):
        broken = fixture_returns.copy()
        broken.iloc[3, 1] = np.nan
        calibrate_returns(broken)


def test_fetch_live_inner_joins_dates_and_writes_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = pd.bdate_range("2021-01-04", periods=300, name="Date")
    shared_dates = dates[5:295]
    prices = pd.DataFrame(
        {
            "AAA": pd.Series(100.0 * np.exp(np.linspace(0.0, 0.4, 300)), index=dates),
            "BBB": pd.Series(
                50.0 * np.exp(np.linspace(0.0, 0.2, len(shared_dates))),
                index=shared_dates,
            ),
        },
        index=dates,
    )
    requests: list[tuple[tuple[str, ...], Any, Any]] = []

    def fake_download(
        tickers: tuple[str, ...],
        start: Any,
        end: Any,
    ) -> pd.DataFrame:
        requests.append((tuple(tickers), start, end))
        return prices

    monkeypatch.setattr(market_data, "_download_prices", fake_download)
    cache_dir = tmp_path / "cache"
    sectors_path = _write_sectors(
        tmp_path / "sectors.csv",
        [("AAA", "Alpha"), ("BBB", "Beta")],
    )

    result = fetch_market_data(
        ["BBB", "AAA"],
        years=3,
        drift_mode="historical",
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )

    shared_prices = prices.loc[shared_dates, ["BBB", "AAA"]]
    expected_returns = np.log(shared_prices / shared_prices.shift(1)).dropna(how="any")

    assert result.source == "live"
    assert result.tickers == ("BBB", "AAA")
    assert result.n_obs == len(shared_dates) - 1
    assert result.start == expected_returns.index.min().strftime("%Y-%m-%d")
    assert result.end == expected_returns.index.max().strftime("%Y-%m-%d")
    assert list(result.returns.columns) == ["BBB", "AAA"]
    np.testing.assert_allclose(
        result.returns.to_numpy(dtype=np.float64),
        expected_returns.to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=1e-14,
    )
    assert result.sectors == ["Beta", "Alpha"]
    assert requests and requests[0][0] == ("BBB", "AAA")
    assert len(list(cache_dir.glob("*.parquet"))) == 1


def test_fetch_rejects_insufficient_shared_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _price_panel(["AAA", "BBB"], n_rows=200)
    monkeypatch.setattr(
        market_data,
        "_download_prices",
        lambda tickers, start, end: prices,
    )

    with pytest.raises(InsufficientHistoryError, match="252"):
        fetch_market_data(
            ["AAA", "BBB"],
            cache_dir=tmp_path / "cache",
            sectors_path=_write_sectors(tmp_path / "sectors.csv", []),
            now=FIXED_NOW,
        )


@pytest.mark.parametrize("bad_kind", ["missing", "all_nan"])
def test_fetch_rejects_ticker_with_no_data_by_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_kind: str,
) -> None:
    prices = _price_panel(["AAA"], n_rows=300)
    if bad_kind == "all_nan":
        prices["BAD"] = np.nan
        tickers = ["AAA", "BAD"]
        expected_name = "BAD"
    else:
        tickers = ["AAA", "BAD"]
        expected_name = "BAD"

    monkeypatch.setattr(
        market_data,
        "_download_prices",
        lambda ticker_list, start, end: prices,
    )

    with pytest.raises(TickerDataError, match=expected_name):
        fetch_market_data(
            tickers,
            cache_dir=tmp_path / "cache",
            sectors_path=_write_sectors(tmp_path / "sectors.csv", []),
            now=FIXED_NOW,
        )


def test_fresh_cache_hit_skips_live_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _price_panel(["AAA", "BBB"], n_rows=300)
    download_calls = {"count": 0}

    def fake_download(
        tickers: list[str],
        start: Any,
        end: Any,
    ) -> pd.DataFrame:
        del tickers, start, end
        download_calls["count"] += 1
        return prices

    monkeypatch.setattr(market_data, "_download_prices", fake_download)
    cache_dir = tmp_path / "cache"
    sectors_path = _write_sectors(
        tmp_path / "sectors.csv",
        [("AAA", "Alpha"), ("BBB", "Beta")],
    )
    first = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )
    cache_files = list(cache_dir.glob("*.parquet"))
    assert len(cache_files) == 1
    os.utime(cache_files[0], (FIXED_NOW.timestamp(), FIXED_NOW.timestamp()))

    second = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW + timedelta(hours=11),
    )

    assert first.source == "live"
    assert second.source == "cache"
    assert download_calls["count"] == 1
    assert second.warnings == []
    np.testing.assert_allclose(second.mu, first.mu, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(second.cov, first.cov, rtol=1e-15, atol=0.0)


def test_stale_cache_fallback_is_flagged_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _price_panel(["AAA", "BBB"], n_rows=300)
    monkeypatch.setattr(
        market_data,
        "_download_prices",
        lambda tickers, start, end: prices,
    )
    cache_dir = tmp_path / "cache"
    sectors_path = _write_sectors(
        tmp_path / "sectors.csv",
        [("AAA", "Alpha"), ("BBB", "Beta")],
    )
    live = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )
    cache_file = next(cache_dir.glob("*.parquet"))
    stale_time = FIXED_NOW.timestamp() - 25 * 3600.0
    os.utime(cache_file, (stale_time, stale_time))

    def offline_download(tickers: list[str], start: Any, end: Any) -> pd.DataFrame:
        del tickers, start, end
        raise ConnectionError("network offline")

    monkeypatch.setattr(market_data, "_download_prices", offline_download)

    stale = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )

    assert stale.source == "stale_cache"
    assert any("stale" in warning.lower() for warning in stale.warnings)
    np.testing.assert_allclose(stale.sigma, live.sigma, rtol=1e-15, atol=0.0)


def test_synthetic_fallback_is_flagged_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def offline_download(tickers: list[str], start: Any, end: Any) -> pd.DataFrame:
        del tickers, start, end
        raise LiveFetchError("network offline")

    monkeypatch.setattr(market_data, "_download_prices", offline_download)
    cache_dir = tmp_path / "cache"
    sectors_path = _all_fixture_sectors(tmp_path)

    result = fetch_market_data(
        ["AAPL", "MSFT", "TLT", "GLD"],
        years=3,
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )

    assert result.source == "synthetic"
    assert any("synthetic" in warning.lower() for warning in result.warnings)
    assert result.n_obs >= 252
    assert result.returns.shape == (result.n_obs, 4)
    assert result.tickers == ("AAPL", "MSFT", "TLT", "GLD")
    assert result.sectors == [
        "Technology",
        "Technology",
        "Government Bonds",
        "Commodities",
    ]
    assert np.all(np.isfinite(result.mu))
    assert np.all(np.isfinite(result.sigma))
    assert np.all(np.isfinite(result.corr))
    assert np.all(np.isfinite(result.cov))
    np.testing.assert_allclose(np.diag(result.corr), 1.0, rtol=1e-12)
    assert list(cache_dir.glob("*.parquet")) == []


def test_sector_resolution_order_csv_then_info_then_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sectors_path = _write_sectors(
        tmp_path / "sectors.csv",
        [("AAPL", "Technology"), ("MSFT", "Information Technology")],
    )
    info_map = {
        "AAPL": "WRONG",
        "MSFT": "WRONG",
        "TLT": "Government Bonds",
        "GLD": None,
    }
    looked_up: list[str] = []

    def fake_info(ticker: str) -> str | None:
        looked_up.append(ticker)
        return info_map.get(ticker)

    monkeypatch.setattr(market_data, "_lookup_yfinance_sector", fake_info)

    sectors = resolve_sectors(
        ["AAPL", "MSFT", "TLT", "GLD", "ZZZ"],
        sectors_path=sectors_path,
    )

    assert sectors == [
        "Technology",
        "Information Technology",
        "Government Bonds",
        "Unknown",
        "Unknown",
    ]
    assert looked_up == ["TLT", "GLD", "ZZZ"]


def test_missing_sectors_file_falls_through_to_info_or_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(market_data, "_lookup_yfinance_sector", lambda ticker: None)

    sectors = resolve_sectors(
        ["AAA", "BBB"],
        sectors_path=tmp_path / "does-not-exist.csv",
    )

    assert sectors == ["Unknown", "Unknown"]


def test_fetch_validates_ticker_count_uniqueness_and_years(tmp_path: Path) -> None:
    kwargs = {
        "cache_dir": tmp_path / "cache",
        "sectors_path": tmp_path / "sectors.csv",
        "now": FIXED_NOW,
    }
    with pytest.raises(ValueError, match="between 1 and 20"):
        fetch_market_data([], **kwargs)
    with pytest.raises(ValueError, match="between 1 and 20"):
        fetch_market_data([f"T{i}" for i in range(21)], **kwargs)
    with pytest.raises(ValueError, match="non-empty"):
        fetch_market_data(["   "], **kwargs)
    with pytest.raises(ValueError, match="unique"):
        fetch_market_data(["AAPL", "AAPL"], **kwargs)
    with pytest.raises(ValueError, match="years"):
        fetch_market_data(["AAPL"], years=0, **kwargs)


def test_utcnow_is_timezone_aware_utc() -> None:
    now = market_data._utcnow()
    assert now.tzinfo is UTC


def test_download_prices_requests_auto_adjust_and_parses_multiindex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yfinance as yf

    dates = pd.bdate_range("2024-01-02", periods=3, name="Date")
    columns = pd.MultiIndex.from_product(
        [["Close", "Open"], ["AAA", "BBB"]],
        names=["Price", "Ticker"],
    )
    raw = pd.DataFrame(
        np.arange(12, dtype=np.float64).reshape(3, 4),
        index=dates,
        columns=columns,
    )
    recorded: dict[str, Any] = {}

    def fake_download(tickers: Any, **kwargs: Any) -> pd.DataFrame:
        recorded["tickers"] = tickers
        recorded.update(kwargs)
        return raw

    monkeypatch.setattr(yf, "download", fake_download)

    prices = market_data._download_prices(
        ("AAA", "BBB"),
        date(2024, 1, 2),
        date(2024, 1, 5),
    )

    assert recorded["tickers"] == ["AAA", "BBB"]
    assert recorded["auto_adjust"] is True
    assert recorded["start"] == "2024-01-02"
    assert recorded["end"] == "2024-01-06"
    assert recorded["progress"] is False
    assert list(prices.columns) == ["AAA", "BBB"]
    np.testing.assert_allclose(
        prices.to_numpy(dtype=np.float64),
        raw.xs("Close", axis=1, level="Price").to_numpy(dtype=np.float64),
    )


def test_download_prices_wraps_failures_and_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yfinance as yf

    def failing_download(tickers: Any, **kwargs: Any) -> pd.DataFrame:
        del tickers, kwargs
        raise RuntimeError("network down")

    monkeypatch.setattr(yf, "download", failing_download)
    with pytest.raises(LiveFetchError, match="failed"):
        market_data._download_prices(("AAA",), date(2024, 1, 2), date(2024, 1, 5))

    for raw in (None, pd.DataFrame()):
        monkeypatch.setattr(
            yf,
            "download",
            lambda tickers, _raw=raw, **kwargs: _raw,
        )
        with pytest.raises(LiveFetchError, match="no price data"):
            market_data._download_prices(("AAA",), date(2024, 1, 2), date(2024, 1, 5))


def test_extract_close_prices_handles_plain_and_missing_columns() -> None:
    dates = pd.bdate_range("2024-01-02", periods=2)
    single_plain = pd.DataFrame(
        {"Open": [1.0, 2.0], "Close": [3.0, 4.0]},
        index=dates,
    )
    extracted = market_data._extract_close_prices(single_plain, ("AAA",))
    assert list(extracted.columns) == ["AAA"]
    np.testing.assert_allclose(extracted["AAA"].to_numpy(), [3.0, 4.0])

    with pytest.raises(LiveFetchError, match="no Close"):
        market_data._extract_close_prices(
            pd.DataFrame({"Open": [1.0, 2.0]}, index=dates),
            ("AAA",),
        )

    multi_plain = pd.DataFrame({"AAA": [1.0, 2.0], "BBB": [3.0, 4.0]}, index=dates)
    extracted_multi = market_data._extract_close_prices(multi_plain, ("BBB", "AAA"))
    assert list(extracted_multi.columns) == ["BBB", "AAA"]

    bad_multiindex = pd.DataFrame(
        np.ones((2, 2)),
        index=dates,
        columns=pd.MultiIndex.from_product([["Open"], ["AAA", "BBB"]]),
    )
    with pytest.raises(LiveFetchError, match="no Close"):
        market_data._extract_close_prices(bad_multiindex, ("AAA", "BBB"))


def test_lookup_yfinance_sector_handles_info_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yfinance as yf

    class FakeTicker:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def get_info(self) -> Any:
            if self.ticker == "HIT":
                return {"sector": " Energy "}
            if self.ticker == "NOTDICT":
                return ["not", "a", "dict"]
            if self.ticker == "ERR":
                raise RuntimeError("offline")
            return {"sector": "  "}

    monkeypatch.setattr(yf, "Ticker", FakeTicker)

    assert market_data._lookup_yfinance_sector("HIT") == "Energy"
    assert market_data._lookup_yfinance_sector("NOTDICT") is None
    assert market_data._lookup_yfinance_sector("ERR") is None
    assert market_data._lookup_yfinance_sector("EMPTY") is None


def test_malformed_or_missing_columns_sector_csv_falls_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(market_data, "_lookup_yfinance_sector", lambda ticker: None)
    wrong_columns = _write_sectors(tmp_path / "wrong.csv", []).with_name("wrong.csv")
    wrong_columns.write_text("foo,bar\n1,2\n")

    directory_path = tmp_path / "directory.csv"
    directory_path.mkdir()

    for path in (wrong_columns, directory_path):
        assert resolve_sectors(["AAA"], sectors_path=path) == ["Unknown"]


def test_stale_cache_refreshes_when_live_fetch_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices_one = _price_panel(["AAA", "BBB"], n_rows=300)
    prices_two = pd.DataFrame(
        {
            "AAA": np.linspace(100.0, 140.0, len(prices_one)),
            "BBB": np.linspace(60.0, 50.0, len(prices_one)),
        },
        index=prices_one.index,
    )
    current = {"prices": prices_one, "calls": 0}

    def fake_download(tickers: list[str], start: Any, end: Any) -> pd.DataFrame:
        del tickers, start, end
        current["calls"] += 1
        return current["prices"]

    monkeypatch.setattr(market_data, "_download_prices", fake_download)
    cache_dir = tmp_path / "cache"
    sectors_path = _write_sectors(
        tmp_path / "sectors.csv",
        [("AAA", "Alpha"), ("BBB", "Beta")],
    )
    first = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )
    cache_file = next(cache_dir.glob("*.parquet"))
    stale_time = FIXED_NOW.timestamp() - 25 * 3600.0
    os.utime(cache_file, (stale_time, stale_time))

    current["prices"] = prices_two
    refreshed = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=sectors_path,
        now=FIXED_NOW,
    )

    assert refreshed.source == "live"
    assert current["calls"] == 2
    assert refreshed.n_obs == first.n_obs
    assert not np.allclose(refreshed.mu, first.mu)


@pytest.mark.parametrize("bad_cache", ["corrupt", "missing_column", "nan"])
def test_invalid_cache_is_a_miss_and_falls_back_to_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_cache: str,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    end_date = FIXED_NOW.date()
    start_date = end_date - timedelta(days=365 * 3)
    cache_path = cache_dir / market_data._cache_key(["AAA", "BBB"], start_date, end_date)
    if bad_cache == "corrupt":
        cache_path.write_bytes(b"not a parquet file")
    else:
        index = pd.bdate_range("2022-01-03", periods=300)
        if bad_cache == "missing_column":
            frame = pd.DataFrame({"AAA": np.zeros(300)}, index=index)
        else:
            frame = pd.DataFrame(
                {"AAA": np.zeros(300), "BBB": np.full(300, np.nan)},
                index=index,
            )
        frame.to_parquet(cache_path, engine="pyarrow")

    def offline_download(tickers: list[str], start: Any, end: Any) -> pd.DataFrame:
        del tickers, start, end
        raise ConnectionError("offline")

    monkeypatch.setattr(market_data, "_download_prices", offline_download)
    result = fetch_market_data(
        ["AAA", "BBB"],
        cache_dir=cache_dir,
        sectors_path=_write_sectors(
            tmp_path / "sectors.csv",
            [("AAA", "Alpha"), ("BBB", "Beta")],
        ),
        now=FIXED_NOW,
    )

    assert result.source == "synthetic"
    assert any("synthetic" in warning.lower() for warning in result.warnings)


def test_normalize_prices_removes_timezone_and_sorts() -> None:
    dates = pd.date_range("2024-01-02", periods=3, tz="UTC")
    frame = pd.DataFrame({"AAA": [3.0, 1.0, 2.0]}, index=dates).iloc[::-1]
    normalized = market_data._normalize_prices(frame)
    assert normalized.index.tz is None
    assert normalized.index.is_monotonic_increasing


@pytest.mark.network
def test_optional_live_yfinance_fetch(tmp_path: Path) -> None:
    result = fetch_market_data(
        ["AAPL"],
        years=3,
        cache_dir=tmp_path / "cache",
        sectors_path=tmp_path / "sectors.csv",
    )
    assert result.source in {"live", "cache", "stale_cache"}
    assert result.n_obs >= 252
    assert result.tickers == ("AAPL",)
