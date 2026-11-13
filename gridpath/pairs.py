"""Seeded start/goal pair generation for benchmarking on walkable cells.

Pairs are drawn in distance buckets (fractions of the arena's diameter) so a
study can compare algorithms across short, medium and long routes. The
generator is a pure function over a cell list — no map model or file I/O — so
it stays fast even when called for hundreds of arenas.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: (name, lower fraction of diameter inclusive, upper fraction exclusive)
DEFAULT_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("short", 0.0, 0.25),
    ("medium", 0.25, 0.75),
    ("long", 0.75, 1.0),
)


@dataclass(frozen=True)
class PairSpec:
    """One generated start/end pair."""

    start: tuple[int, int]
    end: tuple[int, int]
    bucket: str
    distance: float  # Euclidean distance in cells


def generate_pairs(
    cells: Sequence[tuple[int, int]],
    diameter: float,
    n_per_bucket: int = 5,
    seed: int = 0,
    buckets: tuple[tuple[str, float, float], ...] = DEFAULT_BUCKETS,
) -> list[PairSpec]:
    """Generate seeded start/end pairs in distance buckets over ``cells``.

    ``diameter`` is the arena's approximate diameter in cells (see
    :func:`gridpath.select.farthest_pair`). For each bucket ``[lo, hi) *
    diameter`` a random start cell is picked and a random end cell is drawn
    from the cells whose Euclidean distance falls inside that annulus. When no
    cell lies in the annulus (tiny arenas), the cell closest to the bucket
    midpoint is used instead, so every bucket still gets its best-effort pair.

    Deterministic for a given ``(cells, diameter, n_per_bucket, seed)``. May
    return fewer than ``len(buckets) * n_per_bucket`` pairs when an arena has
    too few distinct cell pairs to fill all buckets.
    """
    if not cells:
        raise ValueError("no walkable cells to sample from")
    if diameter <= 0:
        raise ValueError(f"diameter must be positive, got {diameter}")
    if n_per_bucket < 1:
        raise ValueError(f"n_per_bucket must be >= 1, got {n_per_bucket}")

    pts = np.asarray(cells, dtype=np.float64)
    n = len(pts)
    rng = random.Random(seed)
    out: list[PairSpec] = []

    for bucket_name, lo_frac, hi_frac in buckets:
        lo2 = (lo_frac * diameter) ** 2
        hi2 = (hi_frac * diameter) ** 2
        mid = (lo_frac + hi_frac) * diameter / 2.0
        seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        made = 0
        attempts = 0
        max_attempts = n_per_bucket * 20 + 1
        while made < n_per_bucket and attempts < max_attempts:
            attempts += 1
            i = rng.randrange(n)
            d2 = np.sum((pts - pts[i]) ** 2, axis=1)
            d2[i] = np.inf
            candidates = np.flatnonzero((d2 >= lo2) & (d2 < hi2))
            if candidates.size:
                j = int(candidates[rng.randrange(candidates.size)])
            else:
                j = int(np.argmin(np.abs(np.sqrt(d2) - mid)))
            a, b = cells[i], cells[j]
            if a == b or (a, b) in seen or (b, a) in seen:
                continue
            seen.add((a, b))
            out.append(PairSpec(a, b, bucket_name, round(float(np.sqrt(d2[j])), 3)))
            made += 1

    return out
