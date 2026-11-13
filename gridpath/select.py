"""Choosing start/goal cells on a map.

Helpers for the CLI so users do not have to guess valid coordinates:
snap a requested cell to the nearest walkable one, and pick "the furthest
points" when a start and/or goal is left out — always within one connected
component, so an auto-picked pair is guaranteed to be searchable.
"""

import numpy as np

from .analysis import component_labels
from .mapmodel import MapModel


def _walkable_points(m: MapModel) -> np.ndarray | None:
    """Walkable cells as an (N, 2) float array of [x, y] in row-major order."""
    ys, xs = np.nonzero(m.walkable)
    if ys.size == 0:
        return None
    return np.column_stack((xs, ys)).astype(np.float64)


def walkable_cells(m: MapModel) -> list[tuple[int, int]]:
    """All walkable cells as (x, y) pairs in row-major order (y top to bottom)."""
    pts = _walkable_points(m)
    if pts is None:
        return []
    return [(int(x), int(y)) for x, y in pts]


def _argmin_with_tiebreak(d2: np.ndarray, pts: np.ndarray) -> int:
    """Index of the minimum distance; ties broken row-major (y, then x)."""
    return int(np.lexsort((pts[:, 0], pts[:, 1], d2))[0])


def nearest_walkable(m: MapModel, x: int, y: int) -> tuple[int, int] | None:
    """Nearest walkable cell to (x, y); the cell itself if already walkable."""
    pts = _walkable_points(m)
    if pts is None:
        return None
    if m.in_bounds(x, y) and m.is_walkable(x, y):
        return x, y
    d2 = ((pts - np.array([x, y], dtype=np.float64)) ** 2).sum(axis=1)
    i = _argmin_with_tiebreak(d2, pts)
    return int(pts[i, 0]), int(pts[i, 1])


def _points_for_labels(labels: np.ndarray, label: int) -> np.ndarray:
    """(N, 2) float [x, y] points of one component label."""
    ys, xs = np.nonzero(labels == label)
    return np.column_stack((xs, ys)).astype(np.float64)


def _two_sweep(pts: np.ndarray) -> tuple[tuple[tuple[int, int], tuple[int, int]], float]:
    """Approximate diameter endpoints of a point set via two sweeps.

    First sweep from an arbitrary cell finds one end; second sweep from that
    end finds the other. Exact for 1-D/convex layouts and a fast, deterministic
    stand-in in general (O(N) instead of O(N^2)). Returns the pair plus the
    squared distance between its ends.
    """
    if pts.shape[0] == 1:
        only = (int(pts[0, 0]), int(pts[0, 1]))
        return (only, only), 0.0
    d1 = ((pts - pts[0]) ** 2).sum(axis=1)
    b = pts[_argmin_with_tiebreak(-d1, pts)]
    d2 = ((pts - b) ** 2).sum(axis=1)
    i = _argmin_with_tiebreak(-d2, pts)  # max distance == min of negated
    c = pts[i]
    return ((int(b[0]), int(b[1])), (int(c[0]), int(c[1]))), float(d2[i])


def farthest_point(m: MapModel, from_cell: tuple[int, int], connectivity: int = 4) -> tuple[int, int] | None:
    """Walkable cell furthest (Euclidean) from ``from_cell``, restricted to its
    connected component under ``connectivity`` so the pair is always searchable.

    A non-walkable anchor first snaps to the nearest walkable cell; distance
    ties break row-major.
    """
    labels = component_labels(m.walkable, connectivity)
    if labels.max() < 0:
        return None
    ax, ay = from_cell
    if not (m.in_bounds(ax, ay) and m.is_walkable(ax, ay)):
        anchor = nearest_walkable(m, ax, ay)
        if anchor is None:
            return None
        ax, ay = anchor
    pts = _points_for_labels(labels, int(labels[ay, ax]))
    d2 = ((pts - np.array([ax, ay], dtype=np.float64)) ** 2).sum(axis=1)
    i = _argmin_with_tiebreak(-d2, pts)
    return int(pts[i, 0]), int(pts[i, 1])


def farthest_pair(m: MapModel, connectivity: int = 4) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Approximate diameter of the walkable set via two sweeps.

    Restricted to a single connected component under ``connectivity`` so the
    returned pair is always searchable: when several components exist, the one
    with the greatest (approximate) diameter wins; ties go to the first
    discovered in row-major order.
    """
    labels = component_labels(m.walkable, connectivity)
    if labels.max() < 0:
        return None
    best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
    best_d2 = -1.0
    for label in range(int(labels.max()) + 1):
        pair, d2 = _two_sweep(_points_for_labels(labels, label))
        if d2 > best_d2:
            best_pair, best_d2 = pair, d2
    assert best_pair is not None  # at least one component exists
    return best_pair
