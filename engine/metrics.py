"""Vectorized risk metrics, tail statistics, histograms and fan summaries."""

from __future__ import annotations

import importlib
import math
from types import ModuleType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.kernel import MAX_FAN_TIME_POINTS
from engine.types import FanData, Histogram, RiskMetrics

HISTOGRAM_BINS = 100
DEFAULT_RUIN_THRESHOLD = 0.5
_ALPHA_95 = 0.95
_ALPHA_99 = 0.99
_ORDER_STAT_EPSILON = 1e-9
_TERMINAL_QUANTILES = (0.10, 0.50, 0.90)
_MDD_QUANTILES = (0.50, 0.95, 0.99)
_FAN_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_MAX_SAMPLE_PATHS = 50


def _resolve_xp(values: Any, xp: ModuleType | None) -> ModuleType:
    """Return the explicit backend or infer NumPy/CuPy from an array input."""
    if xp is not None:
        return xp
    if isinstance(values, np.ndarray):
        return np
    module_name = getattr(type(values), "__module__", "")
    if module_name.startswith("cupy"):
        return importlib.import_module("cupy")
    return np


def _host_scalar(xp: ModuleType, value: Any) -> float:
    """Convert a backend scalar to a Python float."""
    if isinstance(value, (int, float)):
        return float(value)
    if xp is np:
        return float(np.asarray(value))
    return float(xp.asnumpy(value))


def _host_array(
    xp: ModuleType,
    value: Any,
    *,
    dtype: Any | None = None,
) -> NDArray[Any]:
    """Copy a backend array to a host NumPy array."""
    host = np.asarray(value) if xp is np else np.asarray(xp.asnumpy(value))
    if dtype is not None:
        host = host.astype(dtype, copy=False)
    return host


def _as_1d_float64(xp: ModuleType, values: Any, name: str) -> Any:
    """Validate a one-dimensional non-empty array and cast it to float64."""
    array = xp.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if int(array.shape[0]) == 0:
        raise ValueError(f"{name} must be non-empty.")
    return array.astype(xp.float64, copy=False)


def _validate_alpha(alpha: float) -> None:
    """Validate a tail probability in the open unit interval."""
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")


def order_statistic_index(n_paths: int, alpha: float) -> int:
    """Return the 1-based tail count ``k = max(1, ceil((1-alpha) N - 1e-9))``."""
    if n_paths < 1:
        raise ValueError("n_paths must be at least 1.")
    _validate_alpha(alpha)
    tail_count = (1.0 - alpha) * float(n_paths) - _ORDER_STAT_EPSILON
    return max(1, math.ceil(tail_count))


def var_cvar(
    losses: Any,
    alpha: float,
    *,
    xp: ModuleType | None = None,
) -> tuple[float, float]:
    """Return exact order-statistic VaR and CVaR for losses in float64.

    Losses are sorted ascending and ``k = max(1, ceil((1-alpha)N - 1e-9))``.
    ``VaR`` is the ``(N-k+1)``-th order statistic and ``CVaR`` is the mean of
    the ``k`` largest losses, so ``CVaR >= VaR`` by construction.
    """
    resolved = _resolve_xp(losses, xp)
    _validate_alpha(alpha)
    array = _as_1d_float64(resolved, losses, "losses")
    n_paths = int(array.shape[0])
    tail_count = order_statistic_index(n_paths, alpha)
    tail_start = n_paths - tail_count
    partitioned = resolved.partition(array, tail_start)
    var = _host_scalar(resolved, partitioned[tail_start])
    tail_sum = resolved.sum(partitioned[tail_start:], dtype=resolved.float64)
    cvar = _host_scalar(resolved, tail_sum) / float(tail_count)
    return var, cvar


def prob_loss(
    terminal_values: Any,
    initial_value: float,
    *,
    xp: ModuleType | None = None,
) -> float:
    """Return ``mean(V_T < V0)`` using exact integer counts and float64 division."""
    resolved = _resolve_xp(terminal_values, xp)
    if not math.isfinite(initial_value):
        raise ValueError("initial_value must be finite.")
    array = _as_1d_float64(resolved, terminal_values, "terminal_values")
    count = int(resolved.count_nonzero(array < initial_value))
    return float(count) / float(int(array.shape[0]))


def prob_ruin(
    min_value_ratio: Any,
    threshold: float = DEFAULT_RUIN_THRESHOLD,
    *,
    xp: ModuleType | None = None,
) -> float:
    """Return ``mean(min_t V_t / V_0 <= threshold)``."""
    resolved = _resolve_xp(min_value_ratio, xp)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive and finite.")
    array = _as_1d_float64(resolved, min_value_ratio, "min_value_ratio")
    count = int(resolved.count_nonzero(array <= threshold))
    return float(count) / float(int(array.shape[0]))


def _quantiles(
    resolved: ModuleType,
    values: Any,
    quantiles: tuple[float, ...],
    name: str,
) -> list[float]:
    """Compute linear-interpolation quantiles after casting to float64."""
    array = _as_1d_float64(resolved, values, name)
    result = resolved.quantile(array, list(quantiles))
    host = _host_array(resolved, result, dtype=np.float64)
    return [float(value) for value in host]


def terminal_percentiles(
    terminal_values: Any,
    *,
    xp: ModuleType | None = None,
) -> tuple[float, float, float]:
    """Return terminal-value percentiles ``P10, P50, P90``."""
    resolved = _resolve_xp(terminal_values, xp)
    p10, p50, p90 = _quantiles(
        resolved,
        terminal_values,
        _TERMINAL_QUANTILES,
        "terminal_values",
    )
    return p10, p50, p90


def max_drawdown_percentiles(
    max_drawdown: Any,
    *,
    xp: ModuleType | None = None,
) -> tuple[float, float, float]:
    """Return max-drawdown percentiles ``P50, P95, P99``."""
    resolved = _resolve_xp(max_drawdown, xp)
    p50, p95, p99 = _quantiles(
        resolved,
        max_drawdown,
        _MDD_QUANTILES,
        "max_drawdown",
    )
    return p50, p95, p99


def _histogram(
    resolved: ModuleType,
    values: Any,
    *,
    bins: int,
    name: str,
) -> Histogram:
    """Build a host-side histogram from a float64 root."""
    if bins < 1:
        raise ValueError("bins must be at least 1.")
    array = _as_1d_float64(resolved, values, name)
    counts, edges = resolved.histogram(array, bins=bins)
    host_counts = cast(
        NDArray[np.int64],
        _host_array(resolved, counts, dtype=np.int64),
    )
    host_edges = cast(
        NDArray[np.float64],
        _host_array(resolved, edges, dtype=np.float64),
    )
    return Histogram(edges=host_edges, counts=host_counts)


def loss_histogram(
    losses: Any,
    *,
    bins: int = HISTOGRAM_BINS,
    xp: ModuleType | None = None,
) -> Histogram:
    """Return a histogram over loss values with ``bins`` bins (default 100)."""
    resolved = _resolve_xp(losses, xp)
    return _histogram(resolved, losses, bins=bins, name="losses")


def drawdown_histogram(
    max_drawdown: Any,
    *,
    bins: int = HISTOGRAM_BINS,
    xp: ModuleType | None = None,
) -> Histogram:
    """Return a histogram over max drawdowns with ``bins`` bins (default 100)."""
    resolved = _resolve_xp(max_drawdown, xp)
    return _histogram(resolved, max_drawdown, bins=bins, name="max_drawdown")


def compute_risk_metrics(
    terminal_value: Any,
    max_drawdown: Any,
    min_value_ratio: Any,
    *,
    initial_value: float,
    ruin_threshold: float = DEFAULT_RUIN_THRESHOLD,
    xp: ModuleType | None = None,
    compute_mean_terminal: bool = True,
) -> RiskMetrics:
    """Aggregate all scalar risk metrics for one simulation run.

    When ``compute_mean_terminal`` is false, ``mean_terminal`` is returned as
    ``None`` (used by Student-t runs whose terminal mean is not finite).
    """
    resolved = _resolve_xp(terminal_value, xp)
    if not math.isfinite(initial_value) or initial_value <= 0.0:
        raise ValueError("initial_value must be positive and finite.")
    terminal = _as_1d_float64(resolved, terminal_value, "terminal_value")
    drawdown = _as_1d_float64(resolved, max_drawdown, "max_drawdown")
    min_ratio = _as_1d_float64(resolved, min_value_ratio, "min_value_ratio")
    n_paths = int(terminal.shape[0])
    if int(drawdown.shape[0]) != n_paths or int(min_ratio.shape[0]) != n_paths:
        raise ValueError(
            "terminal_value, max_drawdown and min_value_ratio must have the same length."
        )

    losses = resolved.asarray(initial_value, dtype=resolved.float64) - terminal
    var_95, cvar_95 = var_cvar(losses, _ALPHA_95, xp=resolved)
    var_99, cvar_99 = var_cvar(losses, _ALPHA_99, xp=resolved)
    p10, p50, p90 = terminal_percentiles(terminal, xp=resolved)
    mdd_p50, mdd_p95, mdd_p99 = max_drawdown_percentiles(drawdown, xp=resolved)
    mean_terminal: float | None = None
    if compute_mean_terminal:
        mean_terminal = _host_scalar(
            resolved,
            resolved.sum(terminal, dtype=resolved.float64),
        ) / float(n_paths)

    return RiskMetrics(
        p10=p10,
        p50=p50,
        p90=p90,
        mean_terminal=mean_terminal,
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        prob_loss=prob_loss(terminal, initial_value, xp=resolved),
        prob_ruin=prob_ruin(min_ratio, ruin_threshold, xp=resolved),
        mdd_p50=mdd_p50,
        mdd_p95=mdd_p95,
        mdd_p99=mdd_p99,
    )


def summarize_fan(
    xp: ModuleType,
    buffer: Any,
    *,
    initial_value: float,
    n_steps: int,
    paths_used: int | None = None,
    max_sample_paths: int = _MAX_SAMPLE_PATHS,
) -> FanData:
    """Summarize the fan buffer into daily percentile bands and sample paths.

    The returned series start at day 0 with ``initial_value`` followed by the
    recorded rows mapped to their day indices. At most 253 points and at most
    ``max_sample_paths`` sample paths are returned.
    """
    if not math.isfinite(initial_value) or initial_value <= 0.0:
        raise ValueError("initial_value must be positive and finite.")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    if max_sample_paths < 0:
        raise ValueError("max_sample_paths must be non-negative.")
    array = xp.asarray(buffer)
    if array.ndim != 2:
        raise ValueError("fan buffer must be two-dimensional.")
    rows, cols = int(array.shape[0]), int(array.shape[1])
    if rows == 0 or cols == 0:
        raise ValueError("fan buffer must not be empty.")
    used = cols if paths_used is None else min(int(paths_used), cols)
    if used < 1:
        raise ValueError("fan buffer must contain at least one used path.")
    max_rows = min(rows, MAX_FAN_TIME_POINTS - 1)
    values = xp.asarray(array[:max_rows, :used], dtype=xp.float64)

    stride = max(
        1,
        (n_steps + MAX_FAN_TIME_POINTS - 1) // MAX_FAN_TIME_POINTS,
    )
    days = [0] + [min((row + 1) * stride, n_steps) for row in range(max_rows)]
    quantiles = xp.quantile(values, list(_FAN_QUANTILES), axis=1)
    host_quantiles = _host_array(xp, quantiles, dtype=np.float64)
    host_quantiles = np.asarray(host_quantiles, dtype=np.float64).reshape(
        len(_FAN_QUANTILES),
        max_rows,
    )

    def _series(row_index: int) -> list[float]:
        return [float(initial_value)] + [float(value) for value in host_quantiles[row_index, :]]

    n_samples = min(used, max_sample_paths)
    host_samples = _host_array(
        xp,
        values[:, :n_samples],
        dtype=np.float64,
    )
    host_samples = np.asarray(host_samples, dtype=np.float64).reshape(max_rows, n_samples)
    sample_paths = [
        [float(initial_value)] + [float(host_samples[row, path]) for row in range(max_rows)]
        for path in range(n_samples)
    ]

    return FanData(
        days=days,
        p5=_series(0),
        p10=_series(1),
        p25=_series(2),
        p50=_series(3),
        p75=_series(4),
        p90=_series(5),
        p95=_series(6),
        sample_paths=sample_paths,
        paths_used=used,
    )
