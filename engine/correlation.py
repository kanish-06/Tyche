"""Correlation matrix blending, nearest-PSD repair and host Cholesky factorization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

REPAIR_TOLERANCE = 1e-10
MAX_REPAIR_ITERATIONS = 200
EIGENVALUE_FLOOR = 1e-8
MAX_REPAIR_DISTANCE = 0.25
_SYMMETRY_ATOL = 1e-12
_FLOAT64_EPS = float(np.finfo(np.float64).eps)


class CorrelationError(ValueError):
    """Base typed error for invalid or unrepairable correlation matrices."""


class CorrelationNotPositiveDefiniteError(CorrelationError):
    """Raised when a Cholesky factorization fails on a non-PD matrix."""


class CorrelationRepairError(CorrelationError):
    """Raised when a correlation repair exceeds the allowed distance."""

    def __init__(
        self,
        message: str,
        *,
        repair_distance: float,
        max_repair_distance: float,
    ) -> None:
        super().__init__(message)
        self.repair_distance = repair_distance
        self.max_repair_distance = max_repair_distance


@dataclass(frozen=True, slots=True)
class RepairedCorrelation:
    """Result of nearest-correlation-matrix repair."""

    corr: NDArray[np.float64]
    repair_distance: float
    psd_repaired: bool
    iterations: int


def _as_matrix(correlation: ArrayLike) -> NDArray[np.float64]:
    """Validate and copy a correlation matrix as a host ``float64`` array."""
    matrix = cast(
        NDArray[np.float64],
        np.array(correlation, dtype=np.float64, copy=True),
    )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise CorrelationError("Correlation matrix must be a non-empty square matrix.")
    if not np.all(np.isfinite(matrix)):
        raise CorrelationError("Correlation matrix must contain only finite values.")
    return matrix


def _symmetrize(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the symmetric part ``(A + A.T) / 2`` as ``float64``."""
    return 0.5 * (matrix + matrix.T)


def _would_be_valid(
    matrix: NDArray[np.float64],
    *,
    tolerance: float,
    eigenvalue_floor: float,
) -> bool:
    """Return whether a symmetric matrix already has unit diagonal and is PD."""
    if not np.allclose(np.diag(matrix), 1.0, atol=tolerance, rtol=0.0):
        return False
    return bool(float(np.linalg.eigvalsh(matrix)[0]) > eigenvalue_floor)


def _floor_and_normalize(
    matrix: NDArray[np.float64],
    eigenvalue_floor: float,
) -> NDArray[np.float64]:
    """Floor eigenvalues, reconstruct, rescale to unit diagonal and symmetrize."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    floored = np.maximum(eigvals, eigenvalue_floor)
    reconstructed = _symmetrize(cast(NDArray[np.float64], (eigvecs * floored) @ eigvecs.T))
    diagonal = np.sqrt(np.diag(reconstructed))
    rescaled = reconstructed / np.outer(diagonal, diagonal)
    return _symmetrize(rescaled)


def blend_correlation(
    correlation: ArrayLike,
    alpha: float,
) -> NDArray[np.float64]:
    """Blend a correlation matrix toward full correlation by ``alpha``.

    Computes ``R' = (1 - alpha) R + alpha J`` with ``J = 1 1^T`` on the host in
    ``float64``. ``alpha`` must lie in ``[0, 1]``.
    """
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise CorrelationError("Correlation blend alpha must be in [0, 1].")
    base = _as_matrix(correlation)
    if not np.allclose(base, base.T, atol=_SYMMETRY_ATOL, rtol=0.0):
        raise CorrelationError("Correlation matrix must be symmetric.")
    blended = (1.0 - alpha) * base + alpha * np.ones_like(base)
    return _symmetrize(blended)


def cholesky(correlation: ArrayLike) -> NDArray[np.float64]:
    """Return the lower Cholesky factor ``L`` with ``L L^T = correlation``.

    The factorization runs on the host in ``float64``. A non-positive-definite
    matrix raises :class:`CorrelationNotPositiveDefiniteError`.
    """
    matrix = _as_matrix(correlation)
    if not np.allclose(matrix, matrix.T, atol=_SYMMETRY_ATOL, rtol=0.0):
        raise CorrelationError("Correlation matrix must be symmetric.")
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise CorrelationNotPositiveDefiniteError(
            "Correlation matrix is not positive definite."
        ) from exc
    return cast(NDArray[np.float64], np.asarray(factor, dtype=np.float64))


def repair_correlation(
    correlation: ArrayLike,
    *,
    tolerance: float = REPAIR_TOLERANCE,
    max_iterations: int = MAX_REPAIR_ITERATIONS,
    eigenvalue_floor: float = EIGENVALUE_FLOOR,
    max_repair_distance: float | None = None,
) -> RepairedCorrelation:
    """Repair a candidate correlation matrix with Higham alternating projections.

    The input is symmetrized, projected onto the positive-semidefinite cone and
    the unit-diagonal set for at most ``max_iterations`` iterations, stopping
    when the relative Frobenius change falls below ``tolerance``. Eigenvalues
    are then floored at ``eigenvalue_floor``, the matrix is rescaled to a unit
    diagonal and symmetrized, and ``repair_distance = ||R_final - R'||_F`` is
    reported. If ``max_repair_distance`` is provided and exceeded, a typed
    :class:`CorrelationRepairError` is raised.
    """
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise CorrelationError("tolerance must be positive and finite.")
    if max_iterations < 1:
        raise CorrelationError("max_iterations must be at least 1.")
    if not np.isfinite(eigenvalue_floor) or eigenvalue_floor <= 0.0:
        raise CorrelationError("eigenvalue_floor must be positive and finite.")
    if max_repair_distance is not None and (
        not np.isfinite(max_repair_distance) or max_repair_distance < 0.0
    ):
        raise CorrelationError("max_repair_distance must be non-negative and finite.")

    original = _symmetrize(_as_matrix(correlation))
    if _would_be_valid(
        original,
        tolerance=tolerance,
        eigenvalue_floor=eigenvalue_floor,
    ):
        result = RepairedCorrelation(
            corr=original.copy(),
            repair_distance=0.0,
            psd_repaired=False,
            iterations=0,
        )
        _enforce_repair_limit(result, max_repair_distance)
        return result

    y = original.copy()
    delta_s = np.zeros_like(original)
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        residual = _symmetrize(y - delta_s)
        eigvals, eigvecs = np.linalg.eigh(residual)
        projected = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        x = _symmetrize(cast(NDArray[np.float64], projected))
        delta_s = x - residual
        next_y = x.copy()
        np.fill_diagonal(next_y, 1.0)
        scale = max(
            float(np.linalg.norm(next_y, ord="fro")),
            _FLOAT64_EPS,
        )
        relative_change = float(np.linalg.norm(next_y - y, ord="fro")) / scale
        y = next_y
        if relative_change < tolerance:
            break

    repaired = _floor_and_normalize(y, eigenvalue_floor)
    repair_distance = float(np.linalg.norm(repaired - original, ord="fro"))
    result = RepairedCorrelation(
        corr=repaired,
        repair_distance=repair_distance,
        psd_repaired=repair_distance > tolerance,
        iterations=iterations,
    )
    _enforce_repair_limit(result, max_repair_distance)
    return result


def _enforce_repair_limit(
    result: RepairedCorrelation,
    max_repair_distance: float | None,
) -> None:
    """Raise if a repair result exceeds the configured maximum distance."""
    if max_repair_distance is None:
        return
    if result.repair_distance > max_repair_distance:
        raise CorrelationRepairError(
            f"Correlation repair distance {result.repair_distance:.6f} exceeds "
            f"the maximum {max_repair_distance:.6f}.",
            repair_distance=result.repair_distance,
            max_repair_distance=max_repair_distance,
        )
