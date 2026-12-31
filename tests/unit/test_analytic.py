"""Tests for engine.analytic closed-form baselines."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pytest

from engine.analytic import (
    gaussian_multi_asset_moments,
    gaussian_single_asset_var_cvar,
)

_NORMAL = NormalDist()


@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_single_asset_gaussian_var_cvar_matches_closed_form(alpha: float) -> None:
    v0 = 100_000.0
    mu = 0.07
    sigma = 0.2
    tau = 1.0
    p = 1.0 - alpha
    z_p = _NORMAL.inv_cdf(p)
    log_drift = mu - 0.5 * sigma**2

    expected_var = v0 * (1.0 - math.exp(log_drift * tau + sigma * math.sqrt(tau) * z_p))
    expected_cvar = v0 * (1.0 - math.exp(mu * tau) * _NORMAL.cdf(z_p - sigma * math.sqrt(tau)) / p)

    var, cvar = gaussian_single_asset_var_cvar(v0, mu, sigma, tau, alpha)

    assert var == pytest.approx(expected_var, rel=1e-12, abs=1e-9)
    assert cvar == pytest.approx(expected_cvar, rel=1e-12, abs=1e-9)
    assert cvar >= var


def test_single_asset_positive_volatility_never_makes_cvar_below_var() -> None:
    for alpha in (0.95, 0.99):
        var, cvar = gaussian_single_asset_var_cvar(
            initial_value=100_000.0,
            mu=0.07,
            sigma=0.2,
            tau=1.0,
            alpha=alpha,
        )
        assert cvar >= var
        assert math.isfinite(var)
        assert math.isfinite(cvar)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"initial_value": 0.0}, "initial_value"),
        ({"initial_value": -1.0}, "initial_value"),
        ({"sigma": -0.1}, "sigma"),
        ({"tau": -1.0}, "tau"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.0}, "alpha"),
        ({"mu": float("nan")}, "finite"),
    ],
)
def test_single_asset_invalid_arguments_raise(kwargs: dict[str, float], message: str) -> None:
    arguments = {
        "initial_value": 100_000.0,
        "mu": 0.07,
        "sigma": 0.2,
        "tau": 1.0,
        "alpha": 0.95,
    } | kwargs
    with pytest.raises(ValueError, match=message):
        gaussian_single_asset_var_cvar(**arguments)  # type: ignore[arg-type]


def test_single_asset_zero_volatility_var_is_deterministic_loss() -> None:
    v0 = 100_000.0
    mu = 0.07
    tau = 1.0
    expected_loss = v0 * (1.0 - math.exp(mu * tau))
    var, cvar = gaussian_single_asset_var_cvar(v0, mu, 0.0, tau, 0.95)
    assert var == pytest.approx(expected_loss, rel=1e-12)
    assert math.isfinite(cvar)


def test_multi_asset_gaussian_moments_match_explicit_double_sum() -> None:
    v0 = 100_000.0
    weights = np.array([0.3, 0.3, 0.2, 0.2], dtype=np.float64)
    mu = np.array([0.07, 0.05, 0.03, 0.04], dtype=np.float64)
    corr = np.array(
        [
            [1.0, 0.3, 0.1, 0.2],
            [0.3, 1.0, 0.2, 0.15],
            [0.1, 0.2, 1.0, 0.25],
            [0.2, 0.15, 0.25, 1.0],
        ],
        dtype=np.float64,
    )
    sigma = np.array([0.2, 0.15, 0.25, 0.1], dtype=np.float64)
    cov = corr * np.outer(sigma, sigma)
    tau = 1.0

    expected_mean = v0 * float(np.sum(weights * np.exp(mu * tau)))
    expected_variance = 0.0
    for i in range(4):
        for j in range(4):
            expected_variance += (
                v0**2
                * weights[i]
                * weights[j]
                * math.exp((mu[i] + mu[j]) * tau)
                * math.expm1(cov[i, j] * tau)
            )

    mean, variance = gaussian_multi_asset_moments(v0, weights, mu, cov, tau)

    assert mean == pytest.approx(expected_mean, rel=1e-12)
    assert variance == pytest.approx(expected_variance, rel=1e-12)


def test_multi_asset_single_asset_reduces_to_lognormal_moments() -> None:
    v0 = 100_000.0
    mu = 0.07
    sigma = 0.2
    tau = 1.0
    mean, variance = gaussian_multi_asset_moments(
        v0,
        np.array([1.0]),
        np.array([mu]),
        np.array([[sigma**2]]),
        tau,
    )
    expected_mean = v0 * math.exp(mu * tau)
    expected_variance = v0**2 * math.exp(2.0 * mu * tau) * math.expm1(sigma**2 * tau)
    assert mean == pytest.approx(expected_mean, rel=1e-12)
    assert variance == pytest.approx(expected_variance, rel=1e-12)


@pytest.mark.parametrize(
    ("weights", "mu", "cov", "message"),
    [
        (np.array([]), np.array([]), np.empty((0, 0)), "non-empty"),
        (np.array([0.5, 0.5]), np.array([0.1]), np.eye(2), "match"),
        (np.array([0.5, 0.5]), np.array([0.1, 0.2]), np.eye(3), "square"),
        (
            np.array([0.5, 0.5]),
            np.array([0.1, 0.2]),
            np.array([[1.0, np.nan], [0.0, 1.0]]),
            "finite",
        ),
    ],
)
def test_multi_asset_invalid_arguments_raise(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        gaussian_multi_asset_moments(100_000.0, weights, mu, cov, 1.0)


def test_multi_asset_invalid_scale_arguments_raise() -> None:
    weights = np.array([1.0])
    mu = np.array([0.07])
    cov = np.array([[0.04]])
    with pytest.raises(ValueError, match="initial_value"):
        gaussian_multi_asset_moments(0.0, weights, mu, cov, 1.0)
    with pytest.raises(ValueError, match="tau"):
        gaussian_multi_asset_moments(100_000.0, weights, mu, cov, -1.0)
