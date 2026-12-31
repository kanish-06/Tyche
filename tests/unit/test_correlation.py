"""Tests for engine.correlation."""

from __future__ import annotations

import numpy as np
import pytest

from engine.correlation import (
    MAX_REPAIR_DISTANCE,
    CorrelationError,
    CorrelationNotPositiveDefiniteError,
    CorrelationRepairError,
    blend_correlation,
    cholesky,
    repair_correlation,
)

INDEFINITE = np.array(
    [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]],
    dtype=np.float64,
)
VALID = np.array(
    [[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]],
    dtype=np.float64,
)


def test_indefinite_fixture_is_indefinite() -> None:
    assert np.linalg.eigvalsh(INDEFINITE)[0] < 0.0


def test_indefinite_fixture_is_repaired_and_factors() -> None:
    result = repair_correlation(INDEFINITE)
    repaired = result.corr

    assert result.psd_repaired is True
    assert result.repair_distance > 0.0
    assert np.allclose(repaired, repaired.T, atol=1e-12)
    assert np.allclose(np.diag(repaired), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(repaired)[0] > 0.0

    factor = cholesky(repaired)
    assert np.allclose(factor, np.tril(factor))
    assert np.all(np.diag(factor) > 0.0)
    assert np.allclose(factor @ factor.T, repaired, atol=1e-10)


def test_valid_correlation_returned_unchanged() -> None:
    result = repair_correlation(VALID)

    assert result.repair_distance < 1e-8
    assert result.psd_repaired is False
    assert result.iterations == 0
    assert np.allclose(result.corr, VALID, atol=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_corr_blend_factors_cleanly(alpha: float) -> None:
    blended = blend_correlation(VALID, alpha)
    expected = (1.0 - alpha) * VALID + alpha * np.ones_like(VALID)
    assert np.allclose(blended, expected, atol=1e-12)

    result = repair_correlation(blended)
    assert result.repair_distance <= MAX_REPAIR_DISTANCE
    assert np.allclose(result.corr, result.corr.T, atol=1e-12)
    assert np.allclose(np.diag(result.corr), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(result.corr)[0] > 0.0

    factor = cholesky(result.corr)
    assert np.allclose(factor @ factor.T, result.corr, atol=1e-10)


def test_repair_distance_above_threshold_raises_typed_error() -> None:
    unbounded = repair_correlation(INDEFINITE)
    assert unbounded.repair_distance > MAX_REPAIR_DISTANCE

    with pytest.raises(CorrelationRepairError) as exc_info:
        repair_correlation(INDEFINITE, max_repair_distance=MAX_REPAIR_DISTANCE)

    assert exc_info.value.repair_distance == pytest.approx(unbounded.repair_distance)
    assert exc_info.value.max_repair_distance == pytest.approx(MAX_REPAIR_DISTANCE)


def test_cholesky_rejects_indefinite_matrix() -> None:
    with pytest.raises(CorrelationNotPositiveDefiniteError):
        cholesky(INDEFINITE)


def test_single_asset_matrix_repairs_and_factors() -> None:
    result = repair_correlation(np.array([[1.0]], dtype=np.float64))
    assert result.repair_distance < 1e-8
    assert np.allclose(cholesky(result.corr), [[1.0]])


def test_blend_rejects_invalid_alpha() -> None:
    for alpha in (-0.1, 1.1, float("nan")):
        with pytest.raises(CorrelationError):
            blend_correlation(VALID, alpha)


def test_invalid_matrix_shapes_and_values_are_rejected() -> None:
    with pytest.raises(CorrelationError):
        repair_correlation(np.ones((2, 3)))
    with pytest.raises(CorrelationError):
        repair_correlation(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(CorrelationError):
        cholesky(np.array([[1.0, 0.5], [0.1, 1.0]]))
