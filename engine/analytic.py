"""Closed-form Gaussian risk baselines for validation of Monte Carlo results."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np

_STANDARD_NORMAL = NormalDist()


def _validate_single_asset_inputs(
    initial_value: float,
    mu: float,
    sigma: float,
    tau: float,
    alpha: float,
) -> None:
    """Validate scalar single-asset GBM baseline inputs."""
    for name, value in (
        ("initial_value", initial_value),
        ("mu", mu),
        ("sigma", sigma),
        ("tau", tau),
        ("alpha", alpha),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if initial_value <= 0.0:
        raise ValueError("initial_value must be positive.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if tau < 0.0:
        raise ValueError("tau must be non-negative.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")


def gaussian_single_asset_var_cvar(
    initial_value: float,
    mu: float,
    sigma: float,
    tau: float,
    alpha: float,
) -> tuple[float, float]:
    """Return closed-form Gaussian ``(VaR_alpha, CVaR_alpha)`` for one asset.

    Uses ``m = mu - sigma^2 / 2``, ``p = 1 - alpha`` and ``z_p = Phi^{-1}(p)``:
    ``VaR = V0 (1 - exp(m tau + sigma sqrt(tau) z_p))`` and
    ``CVaR = V0 (1 - exp(mu tau) Phi(z_p - sigma sqrt(tau)) / p)``.
    """
    _validate_single_asset_inputs(initial_value, mu, sigma, tau, alpha)
    p = 1.0 - alpha
    z_p = _STANDARD_NORMAL.inv_cdf(p)
    root_tau = math.sqrt(tau)
    log_drift = mu - 0.5 * sigma**2
    var = initial_value * (1.0 - math.exp(log_drift * tau + sigma * root_tau * z_p))
    cvar = initial_value * (
        1.0 - math.exp(mu * tau) * _STANDARD_NORMAL.cdf(z_p - sigma * root_tau) / p
    )
    return float(var), float(cvar)


def gaussian_multi_asset_moments(
    initial_value: float,
    weights: Any,
    mu: Any,
    cov: Any,
    tau: float,
) -> tuple[float, float]:
    """Return exact buy-and-hold Gaussian terminal mean and variance.

    For arithmetic drifts ``mu`` and covariance ``Sigma`` over horizon ``tau``:
    ``E[V_T] = V0 sum_i w_i exp(mu_i tau)`` and
    ``Var[V_T] = V0^2 sum_ij w_i w_j exp((mu_i+mu_j)tau) (exp(Sigma_ij tau)-1)``.
    """
    if not math.isfinite(initial_value):
        raise ValueError("initial_value must be finite.")
    if initial_value <= 0.0:
        raise ValueError("initial_value must be positive.")
    if not math.isfinite(tau):
        raise ValueError("tau must be finite.")
    if tau < 0.0:
        raise ValueError("tau must be non-negative.")

    weight_array = np.asarray(weights, dtype=np.float64)
    mu_array = np.asarray(mu, dtype=np.float64)
    cov_array = np.asarray(cov, dtype=np.float64)
    if weight_array.ndim != 1 or weight_array.size == 0:
        raise ValueError("weights must be a non-empty one-dimensional array.")
    if mu_array.ndim != 1 or mu_array.shape != weight_array.shape:
        raise ValueError("mu and weights must match in shape.")
    if (
        cov_array.ndim != 2
        or cov_array.shape[0] != cov_array.shape[1]
        or cov_array.shape != (weight_array.size, weight_array.size)
    ):
        raise ValueError("cov must be a square matrix matching weights.")
    for name, array in (
        ("weights", weight_array),
        ("mu", mu_array),
        ("cov", cov_array),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values.")

    mean = initial_value * float(np.sum(weight_array * np.exp(mu_array * tau)))
    pair_growth = np.exp(np.add.outer(mu_array, mu_array) * tau)
    covariance_term = np.expm1(cov_array * tau)
    variance = initial_value**2 * float(
        np.sum(np.outer(weight_array, weight_array) * pair_growth * covariance_term)
    )
    return float(mean), float(variance)
