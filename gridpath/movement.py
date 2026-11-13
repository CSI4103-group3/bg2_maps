"""Movement models: connectivity and step costs on an occupancy grid.

A movement model decides which cells a unit may step to and what each step
costs, and supplies A*'s distance estimate. Algorithms consume it through
:meth:`MovementModel.neighbors` and :meth:`MovementModel.heuristic`, so new
rules (flying, swimming, ranged) can be added without touching the search code.
"""

import math
from dataclasses import dataclass
from functools import cache

from .heuristics import HeuristicFn, make_heuristic
from .mapmodel import MapModel


@dataclass(frozen=True)
class MovementModel:
    connectivity: int = 4  # 4 or 8
    corner_cutting: bool = False  # allow diagonals through blocked corners?
    orthogonal_cost: float = 1.0
    diagonal_cost: float = math.sqrt(2.0)
    heuristic_name: str = "auto"  # manhattan / octile / euclidean, or auto by connectivity
    inflation: float = 1.0  # weighted A* factor w; > 1 = faster but suboptimal

    def neighbors(self, m: MapModel, x: int, y: int) -> list[tuple[int, int, float]]:
        """Walkable (nx, ny, step_cost) moves from (x, y)."""
        out: list[tuple[int, int, float]] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if m.in_bounds(nx, ny) and m.is_walkable(nx, ny):
                out.append((nx, ny, self.orthogonal_cost * m.cost_into(nx, ny)))
        if self.connectivity == 8:
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = x + dx, y + dy
                if not (m.in_bounds(nx, ny) and m.is_walkable(nx, ny)):
                    continue
                if not self.corner_cutting and not (m.is_walkable(x + dx, y) and m.is_walkable(x, y + dy)):
                    continue  # diagonal would clip a blocked corner
                out.append((nx, ny, self.diagonal_cost * m.cost_into(nx, ny)))
        return out

    def heuristic(self, ax: int, ay: int, bx: int, by: int) -> float:
        """A* distance estimate: pluggable base heuristic, optionally inflated.

        "auto" picks manhattan (4-connected) or octile (8-connected) — both
        admissible and consistent for their connectivity. An explicit name with
        the wrong connectivity, or inflation != 1, trades optimality for
        guidance (see :mod:`gridpath.heuristics`).
        """
        name = self.heuristic_name
        if name == "auto":
            name = "octile" if self.connectivity == 8 else "manhattan"
        return _build(name, self.inflation)(ax, ay, bx, by)


@cache
def _build(name: str, inflation: float) -> HeuristicFn:
    """Cache built heuristic functions — they are called once per relaxation."""
    return make_heuristic(name, inflation)
