"""Unit tests for gridpath.pairs (seeded pair generation)."""

import math

import pytest

from gridpath.pairs import DEFAULT_BUCKETS, generate_pairs


def _grid(w: int, h: int) -> list[tuple[int, int]]:
    return [(x, y) for y in range(h) for x in range(w)]


def test_deterministic_with_seed() -> None:
    cells = _grid(40, 40)
    a = generate_pairs(cells, 55.2, n_per_bucket=3, seed=7)
    b = generate_pairs(cells, 55.2, n_per_bucket=3, seed=7)
    c = generate_pairs(cells, 55.2, n_per_bucket=3, seed=8)
    assert a == b
    assert a != c


def test_endpoints_walkable_and_distinct() -> None:
    cells = _grid(40, 40)
    cell_set = set(cells)
    for p in generate_pairs(cells, 55.2, n_per_bucket=4, seed=1):
        assert p.start in cell_set
        assert p.end in cell_set
        assert p.start != p.end


def test_bucket_distance_bounds() -> None:
    cells = _grid(40, 40)
    diameter = math.hypot(39, 39)  # full grid: opposite corners
    eps = 0.002  # distances are rounded to 3 decimals
    for p in generate_pairs(cells, diameter, n_per_bucket=5, seed=2):
        _n, lo_frac, hi_frac = next(b for b in DEFAULT_BUCKETS if b[0] == p.bucket)
        assert p.distance < hi_frac * diameter + eps
        if p.bucket != "long":
            # short/medium annuli are never empty on a full grid; only "long"
            # can fall back (interior starts reach less than 0.75 * diameter)
            assert p.distance >= lo_frac * diameter - eps


def test_counts_and_buckets() -> None:
    cells = _grid(40, 40)
    pairs = generate_pairs(cells, 55.2, n_per_bucket=4, seed=3)
    assert len(pairs) == len(DEFAULT_BUCKETS) * 4
    for name, _lo, _hi in DEFAULT_BUCKETS:
        assert sum(1 for p in pairs if p.bucket == name) == 4


def test_no_duplicate_pairs_within_bucket() -> None:
    cells = _grid(30, 30)
    pairs = generate_pairs(cells, 42.4, n_per_bucket=6, seed=4)
    for name, _lo, _hi in DEFAULT_BUCKETS:
        bucket_pairs = [p for p in pairs if p.bucket == name]
        keys = {frozenset((p.start, p.end)) for p in bucket_pairs}
        assert len(keys) == len(bucket_pairs)


def test_tiny_arena_fallback() -> None:
    cells = [(0, 0), (10, 0)]
    pairs = generate_pairs(cells, 10.0, n_per_bucket=2, seed=5)
    # Only one distinct pair exists; every bucket falls back to it.
    assert len(pairs) == len(DEFAULT_BUCKETS)
    assert all(p.distance == 10.0 for p in pairs)


def test_rejects_empty_cells() -> None:
    with pytest.raises(ValueError, match="no walkable cells"):
        generate_pairs([], 10.0)


def test_rejects_bad_diameter() -> None:
    with pytest.raises(ValueError, match="diameter must be positive"):
        generate_pairs([(0, 0), (1, 0)], 0.0)
