"""Pluggable A* heuristics with optional inflation (weighted A*).

Three base heuristics plus an inflation factor for the classic speed/quality
tradeoff: h' = w * h with w > 1 guides the search harder, expands fewer nodes,
and returns a suboptimal path bounded within w times the optimum when the base
heuristic is consistent (GemRB ships w = 1.5); w == 0 degenerates A* to
Dijkstra.

Admissibility depends on connectivity: manhattan fits 4-connected movement,
octile fits 8-connected without corner cutting; euclidean is admissible for
both but guides less tightly. An explicit name with the wrong connectivity —
or any inflation != 1 — trades optimality for guidance. Distances assume the
default step costs (orthogonal 1.0, diagonal sqrt(2)).
"""

import math
from collections.abc import Callable

HeuristicFn = Callable[[int, int, int, int], float]

HEURISTICS: tuple[str, ...] = ("manhattan", "octile", "euclidean")


def manhattan(ax: int, ay: int, bx: int, by: int) -> float:
    """L1 distance; admissible and consistent for 4-connected movement."""
    return abs(bx - ax) + abs(by - ay)


def octile(ax: int, ay: int, bx: int, by: int) -> float:
    """Octile distance (diagonals at sqrt(2)); admissible and consistent for
    8-connected movement; overestimates under 4-connectivity."""
    dx, dy = abs(bx - ax), abs(by - ay)
    return min(dx, dy) * math.sqrt(2.0) + (max(dx, dy) - min(dx, dy))


def euclidean(ax: int, ay: int, bx: int, by: int) -> float:
    """Straight-line distance; admissible for both connectivities (weaker guidance)."""
    return math.hypot(bx - ax, by - ay)


_BY_NAME: dict[str, HeuristicFn] = {
    "manhattan": manhattan,
    "octile": octile,
    "euclidean": euclidean,
}


def make_heuristic(name: str, inflation: float = 1.0) -> HeuristicFn:
    """Build a heuristic function by name, scaled by ``inflation`` (w).

    w == 1.0 returns the base heuristic unchanged (admissible under its
    matching connectivity); w > 1.0 gives weighted A* — fewer expansions,
    suboptimal paths bounded within w x the optimum; w == 0.0 degenerates to
    Dijkstra. Raises ValueError on an unknown name or negative inflation.
    """
    if inflation < 0:
        raise ValueError(f"inflation must be >= 0, got {inflation}")
    base = _BY_NAME.get(name)
    if base is None:
        raise ValueError(f"unknown heuristic {name!r} (use one of {', '.join(HEURISTICS)})")
    w = float(inflation)
    if w == 1.0:
        return base

    def scaled(ax: int, ay: int, bx: int, by: int) -> float:
        return w * base(ax, ay, bx, by)

    return scaled
