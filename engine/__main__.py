"""Command-line demo for the Tyche Gaussian risk engine."""

from __future__ import annotations

import numpy as np

from engine import backend, run
from engine.types import MarketModel, SimConfig

TRADING_DAYS_PER_YEAR = 252
DEMO_INITIAL_VALUE = 100_000.0
DEMO_N_PATHS = 100_000
DEMO_SEED = 42

_DEMO_MARKET = MarketModel(
    tickers=("AAPL", "MSFT", "TLT", "GLD"),
    weights=np.array([0.35, 0.30, 0.20, 0.15], dtype=np.float64),
    mu=np.array([0.09, 0.08, 0.04, 0.03], dtype=np.float64),
    sigma=np.array([0.25, 0.22, 0.12, 0.15], dtype=np.float64),
    corr=np.array(
        [
            [1.0, 0.55, 0.05, 0.10],
            [0.55, 1.0, 0.10, 0.05],
            [0.05, 0.10, 1.0, 0.25],
            [0.10, 0.05, 0.25, 1.0],
        ],
        dtype=np.float64,
    ),
)

_DEMO_CONFIG = SimConfig(
    n_paths=DEMO_N_PATHS,
    n_steps=TRADING_DAYS_PER_YEAR,
    initial_value=DEMO_INITIAL_VALUE,
    dtype="float32",
    device="auto",
    seed=DEMO_SEED,
)


def _format_market(market: MarketModel) -> str:
    """Format ticker weights for the demo header."""
    return ", ".join(
        f"{ticker} {weight:.0%}"
        for ticker, weight in zip(market.tickers, market.weights, strict=True)
    )


def main() -> int:
    """Run the hand-written four-asset demo and print its risk metrics."""
    config = _DEMO_CONFIG
    market = _DEMO_MARKET
    result = run.simulate(config, market)
    device_info = backend.get_device_info()
    metrics = result.metrics
    telemetry = result.telemetry

    lines = [
        "Tyche demo simulation",
        "=====================",
        f"Portfolio: {_format_market(market)}",
        f"Initial value: ${config.initial_value:,.2f}",
        f"Horizon: {config.n_steps} trading days",
        f"Paths: {config.n_paths:,}",
        f"Precision: {config.dtype}",
        f"Seed: {config.seed}",
        f"Device: {telemetry.device}",
        f"Device name: {device_info['device_name'] if device_info['gpu_available'] else 'cpu'}",
        f"Elapsed: {telemetry.elapsed_ms:,.2f} ms ({telemetry.paths_per_sec:,.0f} paths/s)",
        "",
        "Terminal value percentiles",
        f"  P10: ${metrics.p10:,.2f}",
        f"  P50: ${metrics.p50:,.2f}",
        f"  P90: ${metrics.p90:,.2f}",
        "",
        "Tail risk (loss = V0 - V_T)",
        f"  VaR 95%:  ${metrics.var_95:,.2f}",
        f"  CVaR 95%: ${metrics.cvar_95:,.2f}",
        f"  VaR 99%:  ${metrics.var_99:,.2f}",
        f"  CVaR 99%: ${metrics.cvar_99:,.2f}",
        "",
        "Event probabilities",
        f"  P(Loss): {metrics.prob_loss:.2%}",
        f"  P(Ruin): {metrics.prob_ruin:.2%}",
        "",
        "Max drawdown percentiles",
        f"  MDD P50: {metrics.mdd_p50:.2%}",
        f"  MDD P95: {metrics.mdd_p95:.2%}",
        f"  MDD P99: {metrics.mdd_p99:.2%}",
    ]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
