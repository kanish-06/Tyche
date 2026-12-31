"""Tests for engine.kernel and engine.run on CPU."""

from __future__ import annotations

import numpy as np
import pytest

from engine.kernel import (
    MAX_FAN_PATHS,
    MAX_FAN_TIME_POINTS,
    FanRecorder,
    GaussianReturnSampler,
    run_chunk,
)
from engine.models import ShockSpec
from engine.noise import BLOCK_SIZE
from engine.run import run_simulation, simulate
from engine.types import MarketModel, SimConfig

TRADING_DAYS = 252.0


def _market(
    *,
    mu: tuple[float, ...] = (0.07, 0.04),
    sigma: tuple[float, ...] = (0.2, 0.15),
    weights: tuple[float, ...] = (0.6, 0.4),
    corr: list[list[float]] | None = None,
    price_gap: tuple[float, ...] | None = None,
) -> MarketModel:
    n_assets = len(mu)
    correlation = (
        np.eye(n_assets, dtype=np.float64) if corr is None else np.array(corr, dtype=np.float64)
    )
    gap = (
        np.zeros(n_assets, dtype=np.float64)
        if price_gap is None
        else np.array(price_gap, dtype=np.float64)
    )
    return MarketModel(
        tickers=tuple(f"A{i}" for i in range(n_assets)),
        weights=np.array(weights, dtype=np.float64),
        mu=np.array(mu, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        corr=correlation,
        price_gap=gap,
    )


def _zero_vol_expected(config: SimConfig, market: MarketModel) -> float:
    tau = config.n_steps / TRADING_DAYS
    return float(config.initial_value * np.sum(market.weights * np.exp(market.mu * tau)))


@pytest.mark.parametrize(
    ("dtype", "rtol"),
    [("float64", 1e-12), ("float32", 1e-5)],
)
def test_zero_volatility_terminal_matches_closed_form(dtype: str, rtol: float) -> None:
    config = SimConfig(
        n_paths=128,
        n_steps=21,
        initial_value=100_000.0,
        dtype=dtype,
        device="cpu",
        seed=123,
    )
    market = _market(mu=(0.07, 0.04), sigma=(0.0, 0.0), weights=(0.6, 0.4))

    output = run_simulation(config, market)

    expected = _zero_vol_expected(config, market)
    assert output.terminal_value.shape == (config.n_paths,)
    assert output.terminal_value.dtype == getattr(np, dtype)
    np.testing.assert_allclose(output.terminal_value, expected, rtol=rtol)


def test_run_chunk_zero_volatility_and_chunk_result() -> None:
    config = SimConfig(
        n_paths=64,
        n_steps=10,
        initial_value=50_000.0,
        dtype="float64",
        device="cpu",
        seed=5,
    )
    market = _market(mu=(0.05, 0.02, 0.01), sigma=(0.0, 0.0, 0.0), weights=(0.5, 0.3, 0.2))
    fan = FanRecorder(np, n_steps=config.n_steps, n_paths=config.n_paths, dtype=config.dtype)
    sampler = GaussianReturnSampler(
        np,
        config,
        market,
        block_id=0,
        batch_size=config.n_paths,
    )

    result = run_chunk(np, config, market, sampler, fan, config.n_paths)

    expected = _zero_vol_expected(config, market)
    np.testing.assert_allclose(result.terminal_value, expected, rtol=1e-12)
    assert result.terminal_value.shape == (config.n_paths,)
    assert result.max_drawdown.shape == (config.n_paths,)
    assert result.min_value_ratio.shape == (config.n_paths,)
    assert result.pnl.shape == (config.n_paths, market.n_assets)
    np.testing.assert_allclose(result.min_value_ratio, 1.0, rtol=1e-12)
    np.testing.assert_allclose(fan.buffer[-1], result.terminal_value, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rebalance_every", [None, 2])
def test_accounting_invariant_pnl_sums_to_terminal_minus_initial(
    dtype: str,
    rebalance_every: int | None,
) -> None:
    config = SimConfig(
        n_paths=512,
        n_steps=6,
        initial_value=100_000.0,
        dtype=dtype,
        device="cpu",
        seed=42,
        rebalance_every=rebalance_every,
    )
    market = _market(
        mu=(0.08, 0.03, -0.01),
        sigma=(0.2, 0.3, 0.1),
        weights=(0.5, 0.3, 0.2),
        corr=[[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]],
    )

    output = run_simulation(config, market)

    total_pnl = output.pnl.sum(axis=1)
    terminal_gain = np.asarray(output.terminal_value, dtype=np.float64) - config.initial_value
    if dtype == "float64":
        np.testing.assert_allclose(total_pnl, terminal_gain, rtol=1e-10, atol=1e-8)
    else:
        # float32 values near V0 have an ULP of ~0.008 at 100k; allow 8 ULPs.
        float32_bound = 8.0 * float(np.finfo(np.float32).eps) * config.initial_value
        np.testing.assert_allclose(total_pnl, terminal_gain, rtol=0.0, atol=float32_bound)


def test_monthly_rebalancing_aligns_holdings_and_preserves_pnl_sum() -> None:
    initial_value = 100_000.0
    mu = np.array([0.12, 0.02], dtype=np.float64)
    weights = np.array([0.8, 0.2], dtype=np.float64)
    n_steps = 45
    rebalance_every = 21
    config = SimConfig(
        n_paths=16,
        n_steps=n_steps,
        initial_value=initial_value,
        dtype="float64",
        device="cpu",
        seed=3,
        rebalance_every=rebalance_every,
    )
    market = MarketModel(
        tickers=("A0", "A1"),
        weights=weights,
        mu=mu,
        sigma=np.zeros(2, dtype=np.float64),
        corr=np.eye(2, dtype=np.float64),
    )

    output = run_simulation(config, market)

    dt = 1.0 / TRADING_DAYS
    log_returns = mu * dt
    holdings = weights * initial_value
    reference_pnl = np.zeros(2, dtype=np.float64)
    for step in range(n_steps):
        gains = holdings * (np.exp(log_returns) - 1.0)
        reference_pnl += gains
        holdings = holdings + gains
        if (step + 1) % rebalance_every == 0:
            holdings = holdings.sum() * weights
    reference_terminal = float(holdings.sum())

    np.testing.assert_allclose(output.terminal_value, reference_terminal, rtol=1e-12)
    expected_pnl = np.broadcast_to(reference_pnl, output.pnl.shape)
    np.testing.assert_allclose(output.pnl, expected_pnl, rtol=1e-12, atol=1e-9)
    total_pnl = output.pnl.sum(axis=1)
    np.testing.assert_allclose(
        total_pnl,
        np.asarray(output.terminal_value, dtype=np.float64) - initial_value,
        rtol=1e-10,
        atol=1e-8,
    )

    # Without monthly rebalancing the deterministic terminal differs.
    holdings_no_rebalance = weights * initial_value
    for _ in range(n_steps):
        holdings_no_rebalance = holdings_no_rebalance * np.exp(log_returns)
    assert not np.isclose(reference_terminal, float(holdings_no_rebalance.sum()))


def test_fan_buffer_records_up_to_100k_paths_across_chunks_and_steps() -> None:
    config = SimConfig(
        n_paths=70_000,
        n_steps=3,
        dtype="float32",
        device="cpu",
        seed=13,
    )
    market = _market()

    output = run_simulation(config, market)

    assert output.fan.paths_used == 70_000
    assert output.fan.buffer.shape == (3, 70_000)
    assert np.all(np.isfinite(output.fan.buffer))
    np.testing.assert_array_equal(output.fan.buffer[-1], output.terminal_value[:70_000])

    capped = FanRecorder(np, n_steps=2, n_paths=150_000, dtype="float32")
    assert capped.paths_used == MAX_FAN_PATHS == 100_000
    assert capped.buffer.shape == (2, MAX_FAN_PATHS)
    first_chunk = np.arange(BLOCK_SIZE, dtype=np.float32)
    second_chunk = np.arange(BLOCK_SIZE, dtype=np.float32) + BLOCK_SIZE
    third_chunk = np.arange(18_928, dtype=np.float32) + 2 * BLOCK_SIZE
    capped.begin_chunk(0, BLOCK_SIZE)
    capped.record(0, first_chunk)
    capped.begin_chunk(BLOCK_SIZE, BLOCK_SIZE)
    capped.record(0, second_chunk)
    capped.begin_chunk(2 * BLOCK_SIZE, 18_928)
    capped.record(0, third_chunk)
    np.testing.assert_array_equal(capped.buffer[0, :BLOCK_SIZE], first_chunk)
    np.testing.assert_array_equal(
        capped.buffer[0, BLOCK_SIZE:],
        second_chunk[: MAX_FAN_PATHS - BLOCK_SIZE],
    )


def test_fan_recorder_caps_time_points_on_long_horizons() -> None:
    fan = FanRecorder(np, n_steps=2_520, n_paths=10, dtype="float32")
    assert 0 < fan.n_recorded_steps <= MAX_FAN_TIME_POINTS
    fan.record(0, np.ones(10, dtype=np.float32))
    fan.record(10, np.full(10, 2.0, dtype=np.float32))
    fan.record(1, np.full(10, 99.0, dtype=np.float32))
    np.testing.assert_array_equal(fan.buffer[0], np.ones(10, dtype=np.float32))
    np.testing.assert_array_equal(fan.buffer[1], np.full(10, 2.0, dtype=np.float32))


@pytest.mark.parametrize("n_steps", [1, 5])
def test_single_step_and_multi_step_shapes_are_finite(n_steps: int) -> None:
    config = SimConfig(
        n_paths=300,
        n_steps=n_steps,
        dtype="float32",
        device="cpu",
        seed=9,
    )
    market = _market(
        mu=(0.07, -0.02),
        sigma=(0.2, 0.15),
        weights=(0.5, 0.5),
        corr=[[1.0, 0.3], [0.3, 1.0]],
    )

    output = run_simulation(config, market)

    assert output.terminal_value.shape == (300,)
    assert output.max_drawdown.shape == (300,)
    assert output.min_value_ratio.shape == (300,)
    assert output.pnl.shape == (300, 2)
    assert output.fan.buffer.shape == (n_steps, 300)
    assert output.n_chunks == 1
    assert output.chunk_size == BLOCK_SIZE
    assert np.all(np.isfinite(output.terminal_value))
    assert np.all(np.isfinite(output.max_drawdown))
    assert np.all(np.isfinite(output.min_value_ratio))
    assert np.all(np.isfinite(output.pnl))
    assert np.all(np.isfinite(output.fan.buffer))
    assert np.all(output.terminal_value > 0.0)
    assert np.all(output.max_drawdown >= 0.0)
    assert np.all(output.max_drawdown <= 1.0)
    assert np.all(output.min_value_ratio > 0.0)


def test_simulate_is_deterministic_for_same_seed() -> None:
    config = SimConfig(
        n_paths=256,
        n_steps=4,
        dtype="float64",
        device="cpu",
        seed=77,
    )
    market = _market(
        mu=(0.07, 0.04),
        sigma=(0.2, 0.15),
        weights=(0.6, 0.4),
        corr=[[1.0, 0.35], [0.35, 1.0]],
    )

    first = run_simulation(config, market)
    second = run_simulation(config, market)
    other_seed = run_simulation(
        SimConfig(
            n_paths=256,
            n_steps=4,
            dtype="float64",
            device="cpu",
            seed=78,
        ),
        market,
    )

    np.testing.assert_array_equal(first.terminal_value, second.terminal_value)
    np.testing.assert_array_equal(first.max_drawdown, second.max_drawdown)
    np.testing.assert_array_equal(first.min_value_ratio, second.min_value_ratio)
    np.testing.assert_array_equal(first.pnl, second.pnl)
    np.testing.assert_array_equal(first.fan.buffer, second.fan.buffer)
    assert not np.array_equal(first.terminal_value, other_seed.terminal_value)


def test_invalid_kernel_and_run_arguments_raise() -> None:
    config = SimConfig(
        n_paths=16,
        n_steps=2,
        dtype="float32",
        device="cpu",
        seed=1,
    )
    market = _market()
    fan = FanRecorder(np, n_steps=config.n_steps, n_paths=config.n_paths, dtype=config.dtype)
    sampler = GaussianReturnSampler(np, config, market, batch_size=config.n_paths)

    with pytest.raises(ValueError, match="batch_size"):
        GaussianReturnSampler(np, config, market, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        run_chunk(np, config, market, sampler, fan, 0)
    with pytest.raises(ValueError, match="batch_size"):
        run_chunk(np, config, market, sampler, fan, BLOCK_SIZE + 1)
    with pytest.raises(ValueError, match="n_paths"):
        run_simulation(SimConfig(n_paths=0, n_steps=1, device="cpu"), market)
    with pytest.raises(ValueError, match="n_steps"):
        run_simulation(SimConfig(n_paths=1, n_steps=0, device="cpu"), market)

    identity_result = simulate(config, market, ShockSpec.model_validate({}))
    assert identity_result.psd_repaired is False
    assert identity_result.repair_distance == 0.0
