"""Tests for engine.noise seeded block noise generation on CPU."""

from __future__ import annotations

import numpy as np
import pytest

from engine.noise import (
    BLOCK_SIZE,
    STREAM_CHI_SQUARE,
    STREAM_JUMP_COUNTS,
    STREAM_JUMP_SIZES,
    STREAM_NORMALS,
    derive_seed,
    draw_chi_square,
    draw_jump_counts,
    draw_jump_sizes,
    draw_normals,
    make_generator,
)


def test_block_size_and_stream_constants() -> None:
    assert BLOCK_SIZE == 65_536
    assert STREAM_NORMALS == 0
    assert STREAM_CHI_SQUARE == 1
    assert STREAM_JUMP_COUNTS == 2
    assert STREAM_JUMP_SIZES == 3
    assert len({STREAM_NORMALS, STREAM_CHI_SQUARE, STREAM_JUMP_COUNTS, STREAM_JUMP_SIZES}) == 4


def test_same_seed_produces_identical_output() -> None:
    first = draw_normals(np, seed=42, block_id=0, n_paths=1024, n_assets=4, dtype="float32")
    second = draw_normals(np, seed=42, block_id=0, n_paths=1024, n_assets=4, dtype="float32")

    np.testing.assert_array_equal(first, second)
    assert first.shape == (1024, 4)
    assert first.dtype == np.float32


def test_same_seed_identical_for_all_streams() -> None:
    normals_a = draw_normals(np, seed=7, block_id=3, n_paths=2048, n_assets=2)
    normals_b = draw_normals(np, seed=7, block_id=3, n_paths=2048, n_assets=2)
    chi_a = draw_chi_square(np, seed=7, block_id=3, n_paths=2048, df=5.0)
    chi_b = draw_chi_square(np, seed=7, block_id=3, n_paths=2048, df=5.0)
    counts_a = draw_jump_counts(np, seed=7, block_id=3, n_paths=2048, lam=0.5)
    counts_b = draw_jump_counts(np, seed=7, block_id=3, n_paths=2048, lam=0.5)
    sizes_a = draw_jump_sizes(np, seed=7, block_id=3, n_paths=2048, n_assets=2)
    sizes_b = draw_jump_sizes(np, seed=7, block_id=3, n_paths=2048, n_assets=2)

    np.testing.assert_array_equal(normals_a, normals_b)
    np.testing.assert_array_equal(chi_a, chi_b)
    np.testing.assert_array_equal(counts_a, counts_b)
    np.testing.assert_array_equal(sizes_a, sizes_b)


def test_one_block_and_four_blocks_match_first_paths() -> None:
    n_paths = 1000
    one_block = draw_normals(np, seed=11, block_id=0, n_paths=n_paths, n_assets=3)
    four_blocks = np.concatenate(
        [
            draw_normals(
                np,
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
    np.testing.assert_array_equal(one_block, four_blocks[:n_paths])


def test_full_block_is_always_drawn_before_slicing() -> None:
    full = draw_normals(np, seed=5, block_id=2, n_paths=BLOCK_SIZE, n_assets=2, dtype="float64")
    sliced = draw_normals(np, seed=5, block_id=2, n_paths=37, n_assets=2, dtype="float64")

    assert full.shape == (BLOCK_SIZE, 2)
    assert sliced.shape == (37, 2)
    np.testing.assert_array_equal(sliced, full[:37])


def test_float32_cpu_regression_uses_generator_dtype_path() -> None:
    rng = np.random.default_rng(123)
    direct = rng.standard_normal(32, dtype=np.float32)
    assert direct.dtype == np.float32

    normals = draw_normals(np, seed=123, block_id=0, n_paths=32, n_assets=1, dtype="float32")
    chi_square = draw_chi_square(np, seed=123, block_id=0, n_paths=32, df=4.0, dtype="float32")
    sizes = draw_jump_sizes(np, seed=123, block_id=0, n_paths=32, n_assets=1, dtype="float32")

    assert normals.dtype == np.float32
    assert chi_square.dtype == np.float32
    assert sizes.dtype == np.float32
    assert normals.shape == (32, 1)
    assert chi_square.shape == (32,)
    assert sizes.shape == (32, 1)
    assert np.all(np.isfinite(normals))
    assert np.all(chi_square > 0.0)


def test_distinct_stream_ids_produce_independent_streams() -> None:
    n = BLOCK_SIZE
    samples = {
        stream_id: make_generator(np, 42, 0, stream_id).standard_normal(n, dtype=np.float32)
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
            corr = float(np.corrcoef(a, b)[0, 1])
            assert abs(corr) < 0.05

    normals = draw_normals(np, seed=42, block_id=0, n_paths=1024, n_assets=2)
    jump_sizes = draw_jump_sizes(np, seed=42, block_id=0, n_paths=1024, n_assets=2)
    chi_square = draw_chi_square(np, seed=42, block_id=0, n_paths=1024, df=5.0)
    counts = draw_jump_counts(np, seed=42, block_id=0, n_paths=1024, lam=0.5)

    assert not np.array_equal(normals, jump_sizes)
    assert not np.array_equal(normals[:, 0], chi_square)
    assert not np.array_equal(normals[:, 0], counts.astype(np.float32))


def test_chi_square_and_jump_counts_outputs() -> None:
    chi_square = draw_chi_square(np, seed=9, block_id=1, n_paths=BLOCK_SIZE, df=5.0)
    counts = draw_jump_counts(np, seed=9, block_id=1, n_paths=BLOCK_SIZE, lam=0.5)

    assert chi_square.shape == (BLOCK_SIZE,)
    assert chi_square.dtype == np.float32
    assert np.all(chi_square > 0.0)
    assert abs(float(chi_square.mean()) - 5.0) < 0.15

    assert counts.shape == (BLOCK_SIZE,)
    assert np.issubdtype(counts.dtype, np.integer)
    assert np.all(counts >= 0)
    assert abs(float(counts.mean()) - 0.5) < 0.05


def test_block_seed_changes_output() -> None:
    seed_0 = derive_seed(42, 0, STREAM_NORMALS)
    seed_1 = derive_seed(42, 1, STREAM_NORMALS)
    seed_2 = derive_seed(43, 0, STREAM_NORMALS)
    stream_1 = derive_seed(42, 0, STREAM_CHI_SQUARE)

    assert len({seed_0, seed_1, seed_2, stream_1}) == 4

    a = draw_normals(np, seed=42, block_id=0, n_paths=512, n_assets=2)
    b = draw_normals(np, seed=42, block_id=1, n_paths=512, n_assets=2)
    c = draw_normals(np, seed=43, block_id=0, n_paths=512, n_assets=2)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_invalid_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        derive_seed(-1, 0, 0)
    with pytest.raises(ValueError, match="non-negative"):
        derive_seed(0, -1, 0)
    with pytest.raises(ValueError, match="non-negative"):
        derive_seed(0, 0, -1)
    with pytest.raises(ValueError, match="n_paths"):
        draw_normals(np, seed=1, block_id=0, n_paths=0, n_assets=1)
    with pytest.raises(ValueError, match="n_paths"):
        draw_normals(np, seed=1, block_id=0, n_paths=BLOCK_SIZE + 1, n_assets=1)
    with pytest.raises(ValueError, match="n_assets"):
        draw_normals(np, seed=1, block_id=0, n_paths=10, n_assets=0)
    with pytest.raises(ValueError, match="dtype"):
        draw_normals(
            np,
            seed=1,
            block_id=0,
            n_paths=10,
            n_assets=1,
            dtype="float16",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="df"):
        draw_chi_square(np, seed=1, block_id=0, n_paths=10, df=0.0)
    with pytest.raises(ValueError, match="lam"):
        draw_jump_counts(np, seed=1, block_id=0, n_paths=10, lam=-0.1)
    with pytest.raises(ValueError, match="n_assets"):
        draw_jump_sizes(np, seed=1, block_id=0, n_paths=10, n_assets=0)
