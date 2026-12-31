"""Market data download, Parquet cache, calibration and explicit fallbacks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from engine.types import DataSource, DriftMode

DEFAULT_YEARS = 3
MIN_YEARS = 1
MIN_TICKERS = 1
MAX_TICKERS = 20
MIN_OBSERVATIONS = 252
TRADING_DAYS_PER_YEAR = 252.0
CACHE_TTL_HOURS = 24
CACHE_TTL_SECONDS = CACHE_TTL_HOURS * 60 * 60
DEFAULT_RISK_FREE_RATE = 0.04

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_CACHE_DIR = _DATA_DIR / "cache"
DEFAULT_SECTORS_PATH = _DATA_DIR / "sectors.csv"

_DAYS_PER_YEAR = 365
_DEFAULT_SECTOR = "Unknown"
_SYNTHETIC_SEED = 20_240_601
_SYNTHETIC_DRIFT = 0.05
_SYNTHETIC_SIGMA = 0.20
_SYNTHETIC_CORRELATION = 0.25
_VALID_DRIFT_MODES: tuple[DriftMode, ...] = ("shrunk", "historical", "risk_free")


class MarketDataError(RuntimeError):
    """Base error for market-data failures."""


class LiveFetchError(MarketDataError):
    """Raised when the live download source is unavailable or returns nothing."""


class TickerDataError(MarketDataError):
    """Raised when one or more requested tickers have no usable data."""


class InsufficientHistoryError(MarketDataError):
    """Raised when fewer than 252 shared daily observations are available."""


@dataclass(slots=True)
class Calibration:
    """Calibrated annualized drift, volatility, correlation and covariance."""

    start: str
    end: str
    n_obs: int
    mu: NDArray[np.float64]
    sigma: NDArray[np.float64]
    corr: NDArray[np.float64]
    cov: NDArray[np.float64]


@dataclass(slots=True)
class MarketDataResult:
    """Calibrated portfolio inputs plus source provenance and sectors."""

    tickers: tuple[str, ...]
    source: DataSource
    start: str
    end: str
    n_obs: int
    mu: NDArray[np.float64]
    sigma: NDArray[np.float64]
    corr: NDArray[np.float64]
    cov: NDArray[np.float64]
    sectors: list[str]
    warnings: list[str]
    returns: pd.DataFrame


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC time."""
    return datetime.now(UTC)


def _normalize_tickers(tickers: Sequence[str]) -> list[str]:
    """Validate the ticker count and uniqueness and normalize whitespace."""
    normalized = [str(ticker).strip() for ticker in tickers]
    if not MIN_TICKERS <= len(normalized) <= MAX_TICKERS:
        raise ValueError(f"tickers must contain between {MIN_TICKERS} and {MAX_TICKERS} symbols.")
    if any(not ticker for ticker in normalized):
        raise ValueError("tickers must be non-empty strings.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("tickers must be unique.")
    return normalized


def calibrate_returns(
    returns: pd.DataFrame,
    *,
    drift_mode: DriftMode = "shrunk",
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> Calibration:
    """Calibrate drift, volatility and covariance from daily log returns."""
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("returns must be a pandas DataFrame.")
    if returns.shape[1] < 1:
        raise ValueError("returns must contain at least one column.")
    if len(returns) < 2:
        raise ValueError("returns must contain at least 2 observations.")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")
    if drift_mode not in _VALID_DRIFT_MODES:
        raise ValueError(f"Unsupported drift_mode: {drift_mode!r}")

    frame = returns.copy()
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index().astype(np.float64)
    values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
    if bool(frame.isna().to_numpy().any()) or not bool(np.all(np.isfinite(values))):
        raise ValueError("returns contain missing or non-finite values.")

    sigma = np.asarray(
        frame.std(axis=0, ddof=1).to_numpy(dtype=np.float64), dtype=np.float64
    ) * math.sqrt(TRADING_DAYS_PER_YEAR)
    corr = np.asarray(
        frame.corr(method="pearson").to_numpy(dtype=np.float64),
        dtype=np.float64,
    )
    cov = corr * np.outer(sigma, sigma)

    mean_daily = np.asarray(frame.mean(axis=0).to_numpy(dtype=np.float64), dtype=np.float64)
    mu_historical = mean_daily * TRADING_DAYS_PER_YEAR + 0.5 * sigma**2
    if drift_mode == "historical":
        mu = mu_historical
    elif drift_mode == "shrunk":
        mu = 0.5 * mu_historical + 0.5 * risk_free_rate
    else:
        mu = np.full(sigma.shape[0], risk_free_rate, dtype=np.float64)

    return Calibration(
        start=frame.index.min().strftime("%Y-%m-%d"),
        end=frame.index.max().strftime("%Y-%m-%d"),
        n_obs=int(len(frame)),
        mu=np.asarray(mu, dtype=np.float64),
        sigma=sigma,
        corr=corr,
        cov=cov,
    )


def _extract_close_prices(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Extract a wide adjusted-close frame from a yfinance download result."""
    columns = raw.columns
    if isinstance(columns, pd.MultiIndex):
        close_level: int | None = None
        for level in range(columns.nlevels):
            if "Close" in columns.get_level_values(level):
                close_level = level
                break
        if close_level is None:
            raise LiveFetchError("Downloaded data contains no Close column.")
        extracted = raw.xs("Close", axis=1, level=close_level)
        if isinstance(extracted, pd.Series):
            prices = extracted.to_frame(name=tickers[0] if len(tickers) == 1 else extracted.name)
        else:
            prices = extracted.copy()
    elif len(tickers) == 1:
        if "Close" not in columns:
            raise LiveFetchError("Downloaded data contains no Close column.")
        prices = raw.loc[:, ["Close"]].copy()
        prices.columns = pd.Index([tickers[0]])
    elif all(ticker in columns for ticker in tickers):
        prices = raw.loc[:, list(tickers)].copy()
    else:
        prices = raw.copy()
    prices.columns = pd.Index([str(column) for column in prices.columns])
    return prices


def _download_prices(
    tickers: tuple[str, ...],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Download adjusted daily closes from yfinance with auto_adjust=True."""
    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - dependency is installed in tests
        raise LiveFetchError("yfinance is not installed.") from exc
    try:
        raw = cast(
            pd.DataFrame | None,
            yf.download(
                list(tickers),
                start=start_date.isoformat(),
                end=(end_date + timedelta(days=1)).isoformat(),
                auto_adjust=True,
                progress=False,
                group_by="column",
                threads=True,
            ),
        )
    except Exception as exc:  # yfinance/network libraries raise varied errors
        raise LiveFetchError(f"yfinance download failed: {exc}") from exc
    if raw is None or raw.empty:
        raise LiveFetchError("yfinance returned no price data.")
    return _extract_close_prices(raw, tickers)


def _normalize_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalize timestamps to sorted timezone-naive DatetimeIndex."""
    frame = prices.copy()
    frame.columns = pd.Index([str(column) for column in frame.columns])
    index = pd.to_datetime(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index
    return frame.sort_index()


def _fetch_live_returns(
    tickers: list[str],
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Download prices, reject missing tickers, inner-join dates and compute returns."""
    prices = _normalize_prices(_download_prices(tuple(tickers), start_date, end_date))
    no_data: list[str] = []
    for ticker in tickers:
        if ticker not in prices.columns:
            no_data.append(ticker)
            continue
        numeric = pd.to_numeric(prices[ticker], errors="coerce")
        if not bool(numeric.notna().any()):
            no_data.append(ticker)
        else:
            prices[ticker] = numeric
    if no_data:
        raise TickerDataError(f"No market data returned for ticker(s): {', '.join(no_data)}")

    panel = prices.loc[:, list(tickers)].apply(pd.to_numeric, errors="coerce")
    panel = panel.dropna(how="any")
    if len(panel) < MIN_OBSERVATIONS:
        raise InsufficientHistoryError(
            f"At least {MIN_OBSERVATIONS} shared daily rows are required; got {len(panel)}."
        )
    log_returns = np.log(panel / panel.shift(1)).dropna(how="any")
    return cast(pd.DataFrame, log_returns.astype(np.float64))


def _cache_key(
    sorted_tickers: list[str],
    start_date: date,
    end_date: date,
) -> str:
    """Build a deterministic cache filename from sorted tickers and date range."""
    safe_tickers = "_".join(re.sub(r"[^A-Za-z0-9.-]+", "-", ticker) for ticker in sorted_tickers)
    return f"{safe_tickers}_{start_date.isoformat()}_{end_date.isoformat()}.parquet"


def _select_returns(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame | None:
    """Return cached or live columns in requested order, or None if invalid."""
    frame = frame.copy()
    frame.columns = pd.Index([str(column) for column in frame.columns])
    if any(ticker not in frame.columns for ticker in tickers):
        return None
    selected = frame.loc[:, list(tickers)].astype(np.float64)
    if bool(selected.isna().to_numpy().any()):
        return None
    selected.index = pd.to_datetime(selected.index)
    return selected.sort_index()


def _read_cache(path: Path, tickers: list[str]) -> pd.DataFrame | None:
    """Read a cached returns frame, returning None when absent or invalid."""
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
    except Exception:  # corrupt/unreadable cache is treated as a miss
        return None
    return _select_returns(frame, tickers)


def _write_cache(path: Path, returns: pd.DataFrame) -> None:
    """Write returns to Parquet cache, keyed columns in sorted ticker order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_columns = sorted(str(column) for column in returns.columns)
    cache_frame = returns.loc[:, sorted_columns].copy()
    cache_frame.to_parquet(path, engine="pyarrow")


def _synthetic_returns(tickers: list[str], years: int, end_date: date) -> pd.DataFrame:
    """Generate deterministic correlated synthetic log returns when offline."""
    n_obs = max(MIN_OBSERVATIONS, int(TRADING_DAYS_PER_YEAR) * years)
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=n_obs, name="Date")
    n_assets = len(tickers)
    corr = np.full((n_assets, n_assets), _SYNTHETIC_CORRELATION, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    factor = np.linalg.cholesky(corr)
    rng = np.random.default_rng(_SYNTHETIC_SEED)
    z = rng.standard_normal((n_obs, n_assets)) @ factor.T
    dt = 1.0 / TRADING_DAYS_PER_YEAR
    log_returns = (
        _SYNTHETIC_DRIFT - 0.5 * _SYNTHETIC_SIGMA**2
    ) * dt + _SYNTHETIC_SIGMA * math.sqrt(dt) * z
    return pd.DataFrame(
        log_returns,
        index=dates,
        columns=list(tickers),
        dtype=np.float64,
    )


def _load_sector_map(sectors_path: Path) -> dict[str, str]:
    """Load ticker-to-sector mappings from the editable CSV if present."""
    if not sectors_path.exists():
        return {}
    try:
        frame = pd.read_csv(sectors_path, dtype=str).fillna("")
    except Exception:  # malformed optional CSV falls through to info/Unknown
        return {}
    if "ticker" not in frame.columns or "sector" not in frame.columns:
        return {}
    mapping: dict[str, str] = {}
    for raw_ticker, raw_sector in zip(
        frame["ticker"],
        frame["sector"],
        strict=True,
    ):
        ticker = str(raw_ticker).strip()
        sector = str(raw_sector).strip()
        if ticker and sector:
            mapping[ticker] = sector
    return mapping


def _lookup_yfinance_sector(ticker: str) -> str | None:
    """Look up a ticker sector from yfinance info, returning None on failure."""
    try:
        import yfinance as yf
    except ImportError:  # pragma: no cover - dependency is installed in tests
        return None
    try:
        info = yf.Ticker(ticker).get_info()
    except Exception:  # yfinance/network libraries raise varied errors
        return None
    if not isinstance(info, dict):
        return None
    sector = info.get("sector")
    if isinstance(sector, str) and sector.strip():
        return sector.strip()
    return None


def resolve_sectors(
    tickers: Sequence[str],
    *,
    sectors_path: Path = DEFAULT_SECTORS_PATH,
) -> list[str]:
    """Resolve sectors from CSV first, then yfinance info, else Unknown."""
    mapping = _load_sector_map(sectors_path)
    resolved: list[str] = []
    for ticker in tickers:
        sector = mapping.get(ticker)
        if not sector:
            sector = _lookup_yfinance_sector(ticker)
        resolved.append(sector if sector else _DEFAULT_SECTOR)
    return resolved


def fetch_market_data(
    tickers: Sequence[str],
    years: int = DEFAULT_YEARS,
    *,
    drift_mode: DriftMode = "shrunk",
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    sectors_path: Path = DEFAULT_SECTORS_PATH,
    now: datetime | None = None,
) -> MarketDataResult:
    """Fetch, cache or synthesize returns and return calibrated market inputs.

    Order of provenance: fresh cache within 24h, then live yfinance, then a
    flagged stale cache, then flagged synthetic data. Missing ticker data and
    insufficient shared history are rejected rather than silently replaced.
    """
    normalized = _normalize_tickers(tickers)
    if years < MIN_YEARS:
        raise ValueError(f"years must be at least {MIN_YEARS}.")

    reference_now = _utcnow() if now is None else now
    end_date = reference_now.date()
    start_date = end_date - timedelta(days=_DAYS_PER_YEAR * years)
    cache_path = cache_dir / _cache_key(sorted(normalized), start_date, end_date)

    warnings: list[str] = []
    cached = _read_cache(cache_path, normalized)
    returns: pd.DataFrame
    source: DataSource
    if cached is not None:
        age_seconds = reference_now.timestamp() - cache_path.stat().st_mtime
        if age_seconds <= CACHE_TTL_SECONDS:
            returns = cached
            source = "cache"
        else:
            try:
                live_returns = _fetch_live_returns(normalized, start_date, end_date)
            except (LiveFetchError, OSError):
                returns = cached
                source = "stale_cache"
                warnings.append(
                    "Live market data unavailable; using stale cache older than "
                    f"{CACHE_TTL_HOURS} hours."
                )
            else:
                returns = live_returns
                source = "live"
                _write_cache(cache_path, returns)
    else:
        try:
            live_returns = _fetch_live_returns(normalized, start_date, end_date)
        except (LiveFetchError, OSError):
            returns = _synthetic_returns(normalized, years, end_date)
            source = "synthetic"
            warnings.append(
                "Live market data unavailable and no cache found; using synthetic data."
            )
        else:
            returns = live_returns
            source = "live"
            _write_cache(cache_path, returns)

    calibration = calibrate_returns(
        returns,
        drift_mode=drift_mode,
        risk_free_rate=risk_free_rate,
    )
    sectors = resolve_sectors(normalized, sectors_path=sectors_path)
    return MarketDataResult(
        tickers=tuple(normalized),
        source=source,
        start=calibration.start,
        end=calibration.end,
        n_obs=calibration.n_obs,
        mu=calibration.mu,
        sigma=calibration.sigma,
        corr=calibration.corr,
        cov=calibration.cov,
        sectors=sectors,
        warnings=warnings,
        returns=returns,
    )
