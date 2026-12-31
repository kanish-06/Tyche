"""Portfolio data fetch route."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Request

from api.exceptions import DataUnavailableError, ValidationException
from api.schemas import FetchDataRequest, FetchDataResponse
from engine.market_data import (
    InsufficientHistoryError,
    LiveFetchError,
    TickerDataError,
    fetch_market_data,
)

router = APIRouter()

# Single-thread executor for offloading synchronous market data fetch
_executor: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    """Get or create the thread pool executor."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="portfolio-fetch")
    return _executor


@router.post("/portfolio/fetch-data", response_model=FetchDataResponse)
def fetch_portfolio_data(request: Request, body: FetchDataRequest) -> FetchDataResponse:
    """Fetch and calibrate market data for a list of tickers.

    Delegates all downloading, caching, alignment and calibration to
    engine.market_data.fetch_market_data. Runs off the event loop to avoid
    blocking /health and other requests.

    Error mapping (Section 9.3, 9.8):
    - TickerDataError / unknown ticker -> DATA_UNAVAILABLE (502)
    - InsufficientHistoryError -> VALIDATION (422) per Section 9.3
    - LiveFetchError -> DATA_UNAVAILABLE (502)
    - ValueError (validation) -> VALIDATION (422)
    """
    run_id = getattr(request.state, "run_id", "unknown")

    try:
        result = (
            _get_executor()
            .submit(
                fetch_market_data,
                tickers=body.tickers,
                years=body.years,
                drift_mode=body.drift_mode,
            )
            .result()
        )
    except TickerDataError as exc:
        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc
    except InsufficientHistoryError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.tickers, "min_observations": 252, "run_id": run_id},
        ) from exc
    except LiveFetchError as exc:
        raise DataUnavailableError(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc
    except ValueError as exc:
        raise ValidationException(
            str(exc),
            details={"tickers": body.tickers, "run_id": run_id},
        ) from exc

    return FetchDataResponse(
        tickers=list(result.tickers),
        source=result.source,
        start=result.start,
        end=result.end,
        n_obs=result.n_obs,
        mu=result.mu.tolist(),
        sigma=result.sigma.tolist(),
        corr=result.corr.tolist(),
        cov=result.cov.tolist(),
        sectors=result.sectors,
        warnings=result.warnings,
    )
