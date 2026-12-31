"""Seeded random-noise blocks with reproducible per-(seed, block_id, stream_id) streams."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any, Literal

import numpy as np

from engine.memory import BLOCK_SIZE as BLOCK_SIZE

STREAM_NORMALS = 0
STREAM_CHI_SQUARE = 1
STREAM_JUMP_COUNTS = 2
STREAM_JUMP_SIZES = 3

Precision = Literal["float32", "float64"]


def derive_seed(seed: int, block_id: int, stream_id: int) -> int:
    """Derive a deterministic 64-bit integer seed for one noise stream."""
    if seed < 0 or block_id < 0 or stream_id < 0:
        raise ValueError("seed, block_id and stream_id must be non-negative.")
    seed_sequence = np.random.SeedSequence([seed, block_id, stream_id])
    state = seed_sequence.generate_state(1, dtype=np.uint64)
    return int(state[0])


def make_generator(
    xp: ModuleType,
    seed: int,
    block_id: int,
    stream_id: int,
) -> Any:
    """Create a Generator for one ``(seed, block_id, stream_id)`` noise stream."""
    integer_seed = derive_seed(seed, block_id, stream_id)
    if xp is np:
        bit_generator: Any = np.random.Philox(integer_seed)
    else:
        bit_generator = xp.random.Philox4x3210(seed=integer_seed)
    return xp.random.Generator(bit_generator)


def _validate_n_paths(n_paths: int) -> None:
    """Validate that a requested path count fits in one noise block."""
    if not 1 <= n_paths <= BLOCK_SIZE:
        raise ValueError(f"n_paths must be between 1 and {BLOCK_SIZE}.")


def _validate_n_assets(n_assets: int) -> None:
    """Validate that a requested asset count is positive."""
    if n_assets < 1:
        raise ValueError("n_assets must be at least 1.")


def _resolve_dtype(xp: ModuleType, dtype: Precision) -> Any:
    """Resolve an engine precision name to a backend dtype."""
    if dtype == "float32":
        return xp.float32
    if dtype == "float64":
        return xp.float64
    raise ValueError(f"Unsupported noise dtype: {dtype!r}")


def _standard_normal_block(
    xp: ModuleType,
    *,
    seed: int,
    block_id: int,
    stream_id: int,
    n_paths: int,
    n_assets: int,
    dtype: Precision,
) -> Any:
    """Draw a full ``(BLOCK_SIZE, n_assets)`` normal block and slice it."""
    _validate_n_paths(n_paths)
    _validate_n_assets(n_assets)
    backend_dtype = _resolve_dtype(xp, dtype)
    generator = make_generator(xp, seed, block_id, stream_id)
    out = xp.empty((BLOCK_SIZE, n_assets), dtype=backend_dtype)
    generator.standard_normal(
        size=(BLOCK_SIZE, n_assets),
        dtype=backend_dtype,
        out=out,
    )
    return out[:n_paths]


def draw_normals(
    xp: ModuleType,
    *,
    seed: int,
    block_id: int,
    n_paths: int,
    n_assets: int,
    dtype: Precision = "float32",
) -> Any:
    """Draw standard-normal noise for a path block and asset count.

    A full block of ``BLOCK_SIZE`` paths is always drawn and then sliced to
    ``n_paths`` so the first paths are invariant to the requested run size.
    """
    return _standard_normal_block(
        xp,
        seed=seed,
        block_id=block_id,
        stream_id=STREAM_NORMALS,
        n_paths=n_paths,
        n_assets=n_assets,
        dtype=dtype,
    )


def draw_chi_square(
    xp: ModuleType,
    *,
    seed: int,
    block_id: int,
    n_paths: int,
    df: float,
    dtype: Precision = "float32",
) -> Any:
    """Draw one chi-square ``df`` sample per path from the chi-square stream."""
    _validate_n_paths(n_paths)
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError("df must be positive and finite.")
    backend_dtype = _resolve_dtype(xp, dtype)
    generator = make_generator(xp, seed, block_id, STREAM_CHI_SQUARE)
    out = xp.empty(BLOCK_SIZE, dtype=backend_dtype)
    generator.standard_gamma(
        df / 2.0,
        size=BLOCK_SIZE,
        dtype=backend_dtype,
        out=out,
    )
    out *= 2.0
    return out[:n_paths]


def draw_jump_counts(
    xp: ModuleType,
    *,
    seed: int,
    block_id: int,
    n_paths: int,
    lam: float,
) -> Any:
    """Draw one Poisson jump count per path from the jump-count stream."""
    _validate_n_paths(n_paths)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be non-negative and finite.")
    generator = make_generator(xp, seed, block_id, STREAM_JUMP_COUNTS)
    counts = generator.poisson(lam, size=BLOCK_SIZE)
    return counts[:n_paths]


def draw_jump_sizes(
    xp: ModuleType,
    *,
    seed: int,
    block_id: int,
    n_paths: int,
    n_assets: int,
    dtype: Precision = "float32",
) -> Any:
    """Draw unit-normal jump sizes per asset from the jump-size stream."""
    return _standard_normal_block(
        xp,
        seed=seed,
        block_id=block_id,
        stream_id=STREAM_JUMP_SIZES,
        n_paths=n_paths,
        n_assets=n_assets,
        dtype=dtype,
    )
