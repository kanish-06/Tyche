"""GPU marker tests for engine.kernel and engine.run."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.run import run_simulation  # noqa: E402
from engine.types import MarketModel, SimConfig  # noqa: E402

pytestmark = pytest.mark.gpu

TRADING_DAYS = 252.0


def _market() -> MarketModel:
    return MarketModel(
        tickers=("A0", "A1"),
        weights=np.array([0.6, 0.4], dtype=np.float64),
        mu=np.array([0.07, 0.04], dtype=np.float64),
        sigma=np.array([0.2, 0.15], dtype=np.float64),
        corr=np.array([[1.0, 0.3], [0.3, 1.0]], dtype=np.float64),
    )


def test_gpu_zero_volatility_terminal_matches_closed_form() -> None:
    config = SimConfig(
        n_paths=128,
        n_steps=5,
        initial_value=100_000.0,
        dtype="float64",
        device="gpu",
        seed=123,
    )
    market = MarketModel(
        tickers=("A0", "A1"),
        weights=np.array([0.6, 0.4], dtype=np.float64),
        mu=np.array([0.07, 0.04], dtype=np.float64),
        sigma=np.array([0.0, 0.0], dtype=np.float64),
        corr=np.eye(2, dtype=np.float64),
    )

    output = run_simulation(config, market)

    assert isinstance(output.terminal_value, cp.ndarray)
    tau = config.n_steps / TRADING_DAYS
    expected = float(config.initial_value * np.sum(market.weights * np.exp(market.mu * tau)))
    np.testing.assert_allclose(cp.asnumpy(output.terminal_value), expected, rtol=1e-12)
    assert output.pnl.shape == (128, 2)


def test_gpu_accounting_invariant_and_shapes_are_finite() -> None:
    config = SimConfig(
        n_paths=256,
        n_steps=4,
        initial_value=100_000.0,
        dtype="float32",
        device="gpu",
        seed=42,
    )
    market = _market()

    output = run_simulation(config, market)

    terminal = cp.asnumpy(output.terminal_value)
    max_dd = cp.asnumpy(output.max_drawdown)
    min_ratio = cp.asnumpy(output.min_value_ratio)
    fan_buffer = cp.asnumpy(output.fan.buffer)

    assert terminal.shape == (256,)
    assert max_dd.shape == (256,)
    assert min_ratio.shape == (256,)
    assert output.pnl.shape == (256, 2)
    assert fan_buffer.shape == (4, 256)
    assert np.all(np.isfinite(terminal))
    assert np.all(np.isfinite(max_dd))
    assert np.all(np.isfinite(min_ratio))
    assert np.all(np.isfinite(output.pnl))
    assert np.all(np.isfinite(fan_buffer))
    assert np.all(max_dd >= 0.0)
    assert np.all(max_dd <= 1.0)
    assert np.all(min_ratio > 0.0)
    # float32 values near V0 have an ULP of ~0.008 at 100k; allow 8 ULPs.
    float32_bound = 8.0 * float(np.finfo(np.float32).eps) * config.initial_value
    np.testing.assert_allclose(
        output.pnl.sum(axis=1),
        terminal.astype(np.float64) - config.initial_value,
        rtol=0.0,
        atol=float32_bound,
    )
    np.testing.assert_array_equal(fan_buffer[-1], terminal)


def test_gpu_simulate_is_deterministic_for_same_seed() -> None:
    config = SimConfig(
        n_paths=256,
        n_steps=4,
        dtype="float64",
        device="gpu",
        seed=77,
    )
    market = _market()

    first = run_simulation(config, market)
    second = run_simulation(config, market)
    other_seed = run_simulation(
        SimConfig(
            n_paths=256,
            n_steps=4,
            dtype="float64",
            device="gpu",
            seed=78,
        ),
        market,
    )

    assert bool(cp.array_equal(first.terminal_value, second.terminal_value))
    assert bool(cp.array_equal(first.max_drawdown, second.max_drawdown))
    assert bool(cp.array_equal(first.min_value_ratio, second.min_value_ratio))
    assert bool(cp.array_equal(first.fan.buffer, second.fan.buffer))
    np.testing.assert_array_equal(first.pnl, second.pnl)
    assert not bool(cp.array_equal(first.terminal_value, other_seed.terminal_value))
