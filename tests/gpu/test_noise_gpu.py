"""GPU tests for engine.noise using CuPy's Philox4x3210 generator."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from engine.noise import (  # noqa: E402
    BLOCK_SIZE,
    STREAM_CHI_SQUARE,
    STREAM_JUMP_COUNTS,
    STREAM_JUMP_SIZES,
    STREAM_NORMALS,
    draw_chi_square,
    draw_jump_counts,
    draw_jump_sizes,
    draw_normals,
    make_generator,
)

pytestmark = pytest.mark.gpu


def test_gpu_same_seed_produces_identical_output() -> None:
    first = draw_normals(cp, seed=42, block_id=0, n_paths=2048, n_assets=4, dtype="float32")
    second = draw_normals(cp, seed=42, block_id=0, n_paths=2048, n_assets=4, dtype="float32")

    assert isinstance(first, cp.ndarray)
    assert first.dtype == cp.float32
    assert first.shape == (2048, 4)
    assert bool(cp.array_equal(first, second))


def test_gpu_one_block_and_four_blocks_match_first_paths() -> None:
    n_paths = 1000
    one_block = draw_normals(cp, seed=11, block_id=0, n_paths=n_paths, n_assets=3)
    four_blocks = cp.concatenate(
        [
            draw_normals(
                cp,
                seed=11,
                block_id=block_id,
                n_paths=BLOCK_SIZE,
                n_assets=3,
            )
            for block_id in range(4)
        ],
        axis=0,
    )

    assert four_blocks.shape == (4 * BLOCK_SIZE, 3)
    assert bool(cp.array_equal(one_block, four_blocks[:n_paths]))


def test_gpu_full_block_is_drawn_before_slicing() -> None:
    full = draw_normals(cp, seed=5, block_id=2, n_paths=BLOCK_SIZE, n_assets=2, dtype="float64")
    sliced = draw_normals(cp, seed=5, block_id=2, n_paths=37, n_assets=2, dtype="float64")

    assert full.shape == (BLOCK_SIZE, 2)
    assert full.dtype == cp.float64
    assert sliced.shape == (37, 2)
    assert bool(cp.array_equal(sliced, full[:37]))


def test_gpu_distinct_streams_are_independent() -> None:
    n = BLOCK_SIZE
    samples = {
        stream_id: cp.asnumpy(
            make_generator(cp, 42, 0, stream_id).standard_normal(n, dtype=cp.float32)
        )
        for stream_id in (
            STREAM_NORMALS,
            STREAM_CHI_SQUARE,
            STREAM_JUMP_COUNTS,
            STREAM_JUMP_SIZES,
        )
    }
    stream_ids = list(samples)
    for i, stream_a in enumerate(stream_ids):
        for stream_b in stream_ids[i + 1 :]:
            a = samples[stream_a]
            b = samples[stream_b]
            assert not np.array_equal(a, b)
            assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.05


def test_gpu_chi_square_and_jump_counts() -> None:
    chi_a = draw_chi_square(cp, seed=9, block_id=1, n_paths=4096, df=5.0, dtype="float32")
    chi_b = draw_chi_square(cp, seed=9, block_id=1, n_paths=4096, df=5.0, dtype="float32")
    counts_a = draw_jump_counts(cp, seed=9, block_id=1, n_paths=4096, lam=0.5)
    counts_b = draw_jump_counts(cp, seed=9, block_id=1, n_paths=4096, lam=0.5)

    assert chi_a.shape == (4096,)
    assert chi_a.dtype == cp.float32
    assert bool(cp.array_equal(chi_a, chi_b))
    assert bool(cp.all(chi_a > 0))

    assert counts_a.shape == (4096,)
    assert counts_a.dtype == cp.int64
    assert bool(cp.array_equal(counts_a, counts_b))
    assert bool(cp.all(counts_a >= 0))


def test_gpu_jump_sizes_and_block_dependences() -> None:
    sizes = draw_jump_sizes(cp, seed=7, block_id=3, n_paths=512, n_assets=2, dtype="float32")
    normals = draw_normals(cp, seed=7, block_id=3, n_paths=512, n_assets=2, dtype="float32")
    next_block = draw_normals(cp, seed=7, block_id=4, n_paths=512, n_assets=2, dtype="float32")

    assert sizes.shape == (512, 2)
    assert sizes.dtype == cp.float32
    assert not bool(cp.array_equal(sizes, normals))
    assert not bool(cp.array_equal(normals, next_block))
