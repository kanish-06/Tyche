"""Benchmark route: GET /benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from api.exceptions import NotFoundError, TycheException
from api.schemas import BenchmarkResponse

router = APIRouter()

# Benchmark results directory
RESULTS_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "results"


@router.get("/benchmark", response_model=BenchmarkResponse)
async def get_benchmark() -> BenchmarkResponse:
    """Return the newest benchmark result file.

    Returns the most recent JSON file from benchmarks/results/,
    or 404 with "Run make bench first" if no results exist.
    """
    if not RESULTS_DIR.exists():
        raise NotFoundError("Run make bench first")

    # Find all JSON benchmark result files
    json_files = list(RESULTS_DIR.glob("bench_*.json"))
    if not json_files:
        raise NotFoundError("Run make bench first")

    # Get the newest file by modification time
    newest_file = max(json_files, key=lambda f: f.stat().st_mtime)

    try:
        content = newest_file.read_text(encoding="utf-8")
        data = json.loads(content)
    except (json.JSONDecodeError, OSError) as exc:
        raise TycheException(
            "INTERNAL",
            "Failed to read benchmark result",
            details={"file": str(newest_file), "error": str(exc)},
            status_code=500,
        ) from exc

    return BenchmarkResponse.model_validate(data)
