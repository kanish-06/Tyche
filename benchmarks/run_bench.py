"""Benchmark NumPy CPU vs CuPy GPU simulations and write a JSON result.

The benchmark runs 4 assets over 252 steps in float32 at 100k, 1M and 10M paths.
Every configuration gets one untimed warm-up followed by a median of five
end-to-end runs, except the slow CPU 10M case which uses one flagged run (and
can be skipped with ``--skip-slow``). End-to-end timing includes random number
generation, chunking, metrics and histograms via :func:`engine.run.simulate`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.backend import get_device_info  # noqa: E402
from engine.run import simulate  # noqa: E402
from engine.types import MarketModel, SimConfig  # noqa: E402

RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"
N_ASSETS = 4
N_STEPS = 252
DTYPE = "float32"
SEED = 42
INITIAL_VALUE = 100_000.0
WARMUP_RUNS = 1
MEASURED_RUNS = 5
SLOW_CPU_PATHS = 10_000_000
PATH_LABELS: dict[int, str] = {
    100_000: "100k",
    1_000_000: "1M",
    10_000_000: "10M",
}
BENCHMARK_PATHS = (100_000, 1_000_000, 10_000_000)


@dataclass(slots=True)
class DeviceMeasurement:
    """Timed runs and telemetry summary for one device/configuration."""

    seconds: list[float]
    peak_vram_mib: float
    chunk_size: int
    n_chunks: int


def _benchmark_market() -> MarketModel:
    """Return the deterministic 4-asset market used for all benchmark runs."""
    weights: NDArray[np.float64] = np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float64)
    mu: NDArray[np.float64] = np.array([0.09, 0.08, 0.04, 0.03], dtype=np.float64)
    sigma: NDArray[np.float64] = np.array([0.25, 0.22, 0.12, 0.15], dtype=np.float64)
    corr: NDArray[np.float64] = np.array(
        [
            [1.0, 0.55, 0.05, 0.10],
            [0.55, 1.0, 0.10, 0.05],
            [0.05, 0.10, 1.0, 0.25],
            [0.10, 0.05, 0.25, 1.0],
        ],
        dtype=np.float64,
    )
    return MarketModel(
        tickers=("AAPL", "MSFT", "TLT", "GLD"),
        weights=weights,
        mu=mu,
        sigma=sigma,
        corr=corr,
    )


def _cpu_name() -> str:
    """Read the CPU model name from /proc/cpuinfo with platform fallbacks."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                value = line.split(":", 1)[1].strip()
                if value:
                    return value
    return platform.processor() or platform.uname().processor or "unknown"


def _gpu_driver_version() -> str:
    """Read the NVIDIA driver version from nvidia-smi when available."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if completed.returncode == 0:
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if lines:
            return lines[0]
    return "unknown"


def _blas_metadata() -> tuple[int, str]:
    """Return the active BLAS thread count and library description."""
    try:
        import threadpoolctl
    except ImportError:
        threadpoolctl = None
    if threadpoolctl is not None:
        try:
            pools = [
                pool for pool in threadpoolctl.threadpool_info() if pool.get("user_api") == "blas"
            ]
        except Exception:
            pools = []
        if pools:
            pool = pools[0]
            threads = int(pool.get("num_threads", 0))
            library = " ".join(
                str(part)
                for part in (pool.get("internal_api", "unknown"), pool.get("version", ""))
                if part
            )
            if threads > 0:
                return threads, library or "unknown"
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        raw = os.environ.get(key)
        if raw and raw.isdigit() and int(raw) > 0:
            return int(raw), f"env:{key}"
    return os.cpu_count() or 0, "unknown"


def collect_environment() -> dict[str, Any]:
    """Collect GPU driver, CuPy, CUDA, CPU name and BLAS-thread metadata."""
    device_info = get_device_info()
    blas_threads, blas_library = _blas_metadata()
    return {
        "gpu_name": device_info["device_name"],
        "gpu_driver": _gpu_driver_version(),
        "cupy_version": device_info["cupy_version"],
        "cuda_version": device_info["cuda_version"],
        "cpu_name": _cpu_name(),
        "blas_threads": blas_threads,
        "blas_library": blas_library,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


def _synchronize_gpu() -> None:
    """Wait for all queued GPU work before stopping the timer."""
    import cupy as cp

    cp.cuda.Device().synchronize()


def _measure_config(
    config: SimConfig,
    market: MarketModel,
    *,
    warmup_runs: int,
    measured_runs: int,
) -> DeviceMeasurement:
    """Run warm-ups and timed end-to-end simulations for one configuration."""
    peak_vram_mib = 0.0
    chunk_size = 0
    n_chunks = 0
    for _ in range(warmup_runs):
        warmup_result = simulate(config, market)
        if config.device == "gpu":
            _synchronize_gpu()
        telemetry = warmup_result.telemetry
        peak_vram_mib = max(peak_vram_mib, telemetry.peak_vram_mb)
        chunk_size = telemetry.chunk_size
        n_chunks = telemetry.n_chunks

    seconds: list[float] = []
    for _ in range(measured_runs):
        if config.device == "gpu":
            _synchronize_gpu()
        started = time.perf_counter()
        result = simulate(config, market)
        if config.device == "gpu":
            _synchronize_gpu()
        elapsed = time.perf_counter() - started
        if not math.isfinite(elapsed) or elapsed <= 0.0:
            raise RuntimeError(f"Invalid benchmark elapsed time: {elapsed!r}")
        seconds.append(elapsed)
        telemetry = result.telemetry
        peak_vram_mib = max(peak_vram_mib, telemetry.peak_vram_mb)
        chunk_size = telemetry.chunk_size
        n_chunks = telemetry.n_chunks

    return DeviceMeasurement(
        seconds=seconds,
        peak_vram_mib=peak_vram_mib,
        chunk_size=chunk_size,
        n_chunks=n_chunks,
    )


def _format_markdown_table(
    results: list[dict[str, Any]],
    environment: dict[str, Any],
    *,
    skip_slow: bool,
) -> str:
    """Format the Section 14.3 Markdown benchmark table and hardware notes."""
    lines = [
        "| Paths | NumPy CPU (s) | CuPy GPU (s) | Speedup | GPU paths/s | Peak VRAM (MiB) |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        label = str(result["paths_label"])
        gpu_seconds = float(result["gpu_seconds"])
        gpu_paths_per_sec = float(result["gpu_paths_per_sec"])
        peak_vram_mib = float(result["peak_vram_mib"])
        if bool(result["cpu_skipped"]) or result["cpu_seconds"] is None:
            cpu_text = "skipped"
            speedup_text = "—"
        else:
            cpu_seconds = float(result["cpu_seconds"])
            cpu_text = f"{cpu_seconds:.4f}"
            if bool(result["cpu_single_run"]):
                cpu_text += "*"
            speedup = float(result["speedup"])
            speedup_text = f"{speedup:.2f}×"
        lines.append(
            f"| {label} | {cpu_text} | {gpu_seconds:.4f} | {speedup_text} | "
            f"{gpu_paths_per_sec:,.0f} | {peak_vram_mib:.1f} |"
        )

    lines.extend(
        [
            "",
            (
                f"Hardware: {environment['gpu_name']} (driver {environment['gpu_driver']}), "
                f"{environment['cpu_name']}, BLAS threads {environment['blas_threads']} "
                f"({environment['blas_library']})."
            ),
            (
                f"Software: CuPy {environment['cupy_version']}, CUDA "
                f"{environment['cuda_version']}, NumPy {environment['numpy_version']}, "
                f"Python {environment['python_version']}."
            ),
            (
                f"Settings: {N_ASSETS} assets, {N_STEPS} steps, {DTYPE}, seed {SEED}, "
                f"{WARMUP_RUNS} warm-up run, median of {MEASURED_RUNS} runs "
                "(CPU 10M: 1 run, flagged with `*`)."
            ),
            "The CPU baseline is NumPy, not an optimised Numba or C++ version.",
        ]
    )
    if any(bool(result["cpu_single_run"]) for result in results):
        lines.append("* Single measured CPU run for the slow 10M case.")
    if skip_slow:
        lines.append("CPU 10M was skipped with `--skip-slow`.")
    return "\n".join(lines)


def run_benchmark(*, skip_slow: bool) -> dict[str, Any]:
    """Run the full benchmark suite and return the JSON-serializable payload."""
    environment = collect_environment()
    if environment["gpu_name"] == "cpu":
        raise RuntimeError("GPU benchmark requires a usable CuPy/CUDA device.")
    market = _benchmark_market()
    results: list[dict[str, Any]] = []

    for n_paths in BENCHMARK_PATHS:
        label = PATH_LABELS[n_paths]
        cpu_seconds: float | None = None
        cpu_measurements: list[float] = []
        cpu_single_run = False
        cpu_skipped = False
        if skip_slow and n_paths == SLOW_CPU_PATHS:
            cpu_skipped = True
        else:
            cpu_single_run = n_paths == SLOW_CPU_PATHS
            cpu_measured_runs = 1 if cpu_single_run else MEASURED_RUNS
            cpu_config = SimConfig(
                n_paths=n_paths,
                n_steps=N_STEPS,
                initial_value=INITIAL_VALUE,
                dtype=DTYPE,
                device="cpu",
                seed=SEED,
            )
            cpu_measurement = _measure_config(
                cpu_config,
                market,
                warmup_runs=WARMUP_RUNS,
                measured_runs=cpu_measured_runs,
            )
            cpu_measurements = cpu_measurement.seconds
            cpu_seconds = statistics.median(cpu_measurements)

        gpu_config = SimConfig(
            n_paths=n_paths,
            n_steps=N_STEPS,
            initial_value=INITIAL_VALUE,
            dtype=DTYPE,
            device="gpu",
            seed=SEED,
        )
        gpu_measurement = _measure_config(
            gpu_config,
            market,
            warmup_runs=WARMUP_RUNS,
            measured_runs=MEASURED_RUNS,
        )
        gpu_seconds = statistics.median(gpu_measurement.seconds)
        speedup = None if cpu_seconds is None else cpu_seconds / gpu_seconds
        gpu_paths_per_sec = float(n_paths) / gpu_seconds

        results.append(
            {
                "n_paths": n_paths,
                "paths_label": label,
                "cpu_seconds": cpu_seconds,
                "cpu_measurements_seconds": cpu_measurements,
                "cpu_measured_runs": len(cpu_measurements),
                "cpu_single_run": cpu_single_run,
                "cpu_skipped": cpu_skipped,
                "gpu_seconds": gpu_seconds,
                "gpu_measurements_seconds": gpu_measurement.seconds,
                "gpu_measured_runs": len(gpu_measurement.seconds),
                "speedup": speedup,
                "gpu_paths_per_sec": gpu_paths_per_sec,
                "peak_vram_mib": gpu_measurement.peak_vram_mib,
                "gpu_chunk_size": gpu_measurement.chunk_size,
                "gpu_n_chunks": gpu_measurement.n_chunks,
            }
        )

    markdown = _format_markdown_table(results, environment, skip_slow=skip_slow)
    timestamp = datetime.now(UTC)
    return {
        "schema_version": 1,
        "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
        "environment": environment,
        "settings": {
            "n_assets": N_ASSETS,
            "n_steps": N_STEPS,
            "dtype": DTYPE,
            "seed": SEED,
            "initial_value": INITIAL_VALUE,
            "warmup_runs": WARMUP_RUNS,
            "measured_runs": MEASURED_RUNS,
            "slow_cpu_single_run": True,
            "skip_slow": skip_slow,
        },
        "results": results,
        "markdown": markdown,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``make bench`` / ``benchmarks/run_bench.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="skip the slow single-run CPU 10M benchmark",
    )
    args = parser.parse_args(argv)
    payload = run_benchmark(skip_slow=bool(args.skip_slow))
    timestamp = datetime.fromisoformat(str(payload["timestamp"]).replace("Z", "+00:00"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"bench_{timestamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(str(payload["markdown"]))
    print()
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
