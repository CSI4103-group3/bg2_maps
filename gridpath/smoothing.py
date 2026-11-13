"""Path smoothing (string pulling) for grid-search results.

Post-processes a step-by-step cell path from A*/Dijkstra/BFS into an any-angle
waypoint path: keep the endpoints and every direction change, then repeatedly
drop any waypoint that has clear line of sight to the one after it — like
pulling a taut string through the obstacles. The study tables list this as
"A* + smoothing" next to Theta*.
"""

import itertools
import math
from functools import partial

from .mapmodel import MapModel
from .movement import MovementModel

Cell = tuple[int, int]


def _corners(path: list[Cell]) -> list[Cell]:
    """Endpoints plus every cell where the path changes direction."""
    if len(path) <= 2:
        return list(path)
    out = [path[0]]
    for prev, cur, nxt in zip(path, path[1:], path[2:], strict=False):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            out.append(cur)
    out.append(path[-1])
    return out


def smooth_path(m: MapModel, path: list[Cell], mv: MovementModel | None = None) -> list[Cell]:
    """String-pull a cell-by-cell path into the shortest valid waypoint sequence.

    Every returned segment has clear line of sight under the movement model's
    rules (connectivity and corner cutting), so the result is a valid any-angle
    path. Returns the input unchanged when it has fewer than 3 cells.
    """
    if len(path) < 3:
        return list(path)
    mv = mv or MovementModel()
    los = partial(m.line_of_sight, connectivity=mv.connectivity, corner_cutting=mv.corner_cutting)
    pts = _corners(path)
    i = 1
    while i < len(pts) - 1:
        if los(pts[i - 1], pts[i + 1]):
            del pts[i]  # retest the same index against the new neighbour
        else:
            i += 1
    return pts


def waypoint_cost(path: list[Cell]) -> float:
    """Total Euclidean length of a waypoint path (0.0 for empty/single-point)."""
    total = 0.0
    for (ax, ay), (bx, by) in itertools.pairwise(path):
        total += math.hypot(bx - ax, by - ay)
    return total
