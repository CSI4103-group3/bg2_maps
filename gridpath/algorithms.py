"""Pluggable pathfinding algorithms with a common result type.

All algorithms operate on a :class:`~gridpath.mapmodel.MapModel` through a
:class:`~gridpath.movement.MovementModel`, so new algorithms or movement rules
can be added without touching the others. Metrics (wall time, nodes expanded,
peak Python memory via tracemalloc) are collected uniformly in :func:`find_path`.
"""

import heapq
import math
import time
import tracemalloc
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from .mapmodel import MapModel
from .movement import MovementModel
from .smoothing import smooth_path, waypoint_cost

Cell = tuple[int, int]
HeuristicFn = Callable[[int, int, int, int], float]

#: Every name :func:`find_path` accepts: the plain searches plus the composite
#: ``astar+smoothing`` entry (A* post-processed with string pulling).
KNOWN_ALGORITHMS: tuple[str, ...] = (
    "astar",
    "dijkstra",
    "bfs",
    "thetastar",
    "thetastar-lazy",
    "astar+smoothing",
)

# Theta* ancestor walk is capped: checking every ancestor costs O(depth) line-of-sight
# tests per relaxation, each O(segment length). In practice the parent chains are
# sparse (shortcuts make them few), so the cap rarely binds; it mainly guards the
# worst case in dense maze corridors. The bound only shortens the longest shortcut —
# any visible ancestor yields a valid straight segment, so correctness is unaffected.
# Wall time is dominated by the line-of-sight checks themselves on large open arenas.
THETASTAR_MAX_LOOKBACK = 16


@dataclass
class PathResult:
    algorithm: str
    success: bool
    # Step-by-step cells for grid algorithms; waypoints (start..goal inclusive) for
    # thetastar, thetastar-lazy and astar+smoothing.
    path: list[Cell] = field(default_factory=list)
    path_cost: float = 0.0
    nodes_expanded: int = 0
    wall_time_s: float = 0.0
    mem_peak_bytes: int = 0
    explored: list[Cell] = field(default_factory=list)  # expansion order
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "success": self.success,
            "path": [list(c) for c in self.path],
            "path_cost": self.path_cost,
            "nodes_expanded": self.nodes_expanded,
            "wall_time_s": self.wall_time_s,
            "mem_peak_bytes": self.mem_peak_bytes,
            "error": self.error,
        }


def _reconstruct(came_from: dict[Cell, Cell], start: Cell, goal: Cell) -> list[Cell] | None:
    if goal == start:
        return [start]
    if goal not in came_from:
        return None
    path = [goal]
    cur = goal
    while cur != start:
        cur = came_from[cur]
        path.append(cur)
    path.reverse()
    return path


def _uniform_cost(
    m: MapModel,
    start: Cell,
    goal: Cell,
    mv: MovementModel,
    heuristic: HeuristicFn,
) -> tuple[list[Cell] | None, float, list[Cell]]:
    """A* (heuristic != 0) or Dijkstra (zero heuristic), via one heapq driver."""
    h = heuristic
    open_heap: list[tuple[float, float, Cell]] = [(h(start[0], start[1], goal[0], goal[1]), 0.0, start)]
    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    explored: list[Cell] = []
    while open_heap:
        _f, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        explored.append(cur)
        if cur == goal:
            return _reconstruct(came_from, start, goal), g, explored
        for nx, ny, step in mv.neighbors(m, cur[0], cur[1]):
            nxt = (nx, ny)
            if nxt in closed:
                continue
            ng = g + step
            if ng < g_score.get(nxt, math.inf):
                g_score[nxt] = ng
                came_from[nxt] = cur
                f = ng + h(nx, ny, goal[0], goal[1])
                heapq.heappush(open_heap, (f, ng, nxt))
    return None, 0.0, explored


def _bfs(
    m: MapModel, start: Cell, goal: Cell, mv: MovementModel
) -> tuple[list[Cell] | None, float, list[Cell]]:
    """Unweighted breadth-first search (one unit of cost per step)."""
    came_from: dict[Cell, Cell] = {}
    queue: deque[Cell] = deque([start])
    visited: set[Cell] = {start}
    explored: list[Cell] = []
    while queue:
        cur = queue.popleft()
        explored.append(cur)
        if cur == goal:
            path = _reconstruct(came_from, start, goal)
            assert path is not None  # goal was reached, so reconstruction must succeed
            return path, float(len(path) - 1), explored
        for nx, ny, _step in mv.neighbors(m, cur[0], cur[1]):
            nxt = (nx, ny)
            if nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = cur
                queue.append(nxt)
    return None, 0.0, explored


def _zero_heuristic(_ax: int, _ay: int, _bx: int, _by: int) -> float:
    """Zero heuristic — Dijkstra is A* without guidance."""
    return 0.0


def _euclidean(ax: int, ay: int, bx: int, by: int) -> float:
    """Straight-line distance; admissible for any movement with unit-scale costs."""
    return math.hypot(bx - ax, by - ay)


def _thetastar(
    m: MapModel, start: Cell, goal: Cell, mv: MovementModel
) -> tuple[list[Cell] | None, float, list[Cell]]:
    """Any-angle A*: relaxes through the farthest line-of-sight-visible ancestor.

    Discrete expansion still uses ``mv.neighbors`` (so movement legality holds at
    every step); the parent of a relaxed cell is the farthest ancestor with clear
    line of sight to it, and its g-value is the straight-line distance from that
    ancestor. The resulting path is a list of waypoints whose Euclidean segment
    lengths sum to ``path_cost``.
    """
    if start == goal:
        return [start], 0.0, []
    los = partial(m.line_of_sight, connectivity=mv.connectivity, corner_cutting=mv.corner_cutting)
    open_heap: list[tuple[float, float, Cell]] = [(_euclidean(*start, *goal), 0.0, start)]
    g_score: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    explored: list[Cell] = []
    while open_heap:
        _f, _g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        explored.append(cur)
        if cur == goal:
            return _reconstruct(parent, start, goal), g_score[goal], explored
        for nx, ny, _step in mv.neighbors(m, cur[0], cur[1]):
            nxt = (nx, ny)
            if nxt in closed:
                continue
            # Walk the ancestor chain (bounded); keep the farthest visible ancestor.
            best_a = cur
            a = parent.get(cur)
            lookback = 0
            while a is not None and lookback < THETASTAR_MAX_LOOKBACK:
                if los(a, nxt):
                    best_a = a
                a = parent.get(a)
                lookback += 1
            cand = g_score[best_a] + _euclidean(best_a[0], best_a[1], nx, ny)
            if cand < g_score.get(nxt, math.inf):
                g_score[nxt] = cand
                parent[nxt] = best_a
                f = cand + _euclidean(nx, ny, goal[0], goal[1])
                heapq.heappush(open_heap, (f, cand, nxt))
    return None, 0.0, explored


def _thetastar_lazy(
    m: MapModel, start: Cell, goal: Cell, mv: MovementModel
) -> tuple[list[Cell] | None, float, list[Cell]]:
    """Lazy Theta* (GemRB's variant): at most one line-of-sight test per relaxation.

    The shortcut candidate is the current node's parent only — committed when it
    improves the child and is visible; a failed visibility test falls back to an
    ordinary grid step re-parented to the best already-closed neighbour of the
    child (the current node always qualifies). If even the candidate cannot beat
    the child's current g-value, the cell is skipped entirely: every closed
    neighbour already offered its best step when it was expanded, since its own
    jump candidate dominates that step by the triangle inequality. Cheaper than
    the full ancestor walk — one LOS test instead of up to THETASTAR_MAX_LOOKBACK
    — at the price of shorter shortcuts. See .references/gemrb (gemrb/core/
    PathFinder.cpp) for the original implementation.
    """
    if start == goal:
        return [start], 0.0, []
    los = partial(m.line_of_sight, connectivity=mv.connectivity, corner_cutting=mv.corner_cutting)
    open_heap: list[tuple[float, float, Cell]] = [(_euclidean(*start, *goal), 0.0, start)]
    g_score: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    explored: list[Cell] = []
    while open_heap:
        _f, _g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        explored.append(cur)
        if cur == goal:
            return _reconstruct(parent, start, goal), g_score[goal], explored
        a = parent.get(cur)
        for nx, ny, _step in mv.neighbors(m, cur[0], cur[1]):
            nxt = (nx, ny)
            if nxt in closed:
                continue
            old = g_score.get(nxt, math.inf)
            if a is not None:
                jump = g_score[a] + _euclidean(a[0], a[1], nx, ny)
                if jump < old and los(a, nxt):
                    g_score[nxt] = jump
                    parent[nxt] = a
                    f = jump + _euclidean(nx, ny, goal[0], goal[1])
                    heapq.heappush(open_heap, (f, jump, nxt))
                    continue
                if jump >= old:
                    continue  # lazy shortcut: the fallback scan cannot improve either
            best_a: Cell | None = None
            cand = math.inf
            for vx, vy, _s in mv.neighbors(m, nx, ny):
                v = (vx, vy)
                if v not in closed:
                    continue
                step = g_score[v] + _euclidean(v[0], v[1], nx, ny)
                if step < cand:
                    best_a, cand = v, step
            if best_a is not None and cand < old:
                g_score[nxt] = cand
                parent[nxt] = best_a
                f = cand + _euclidean(nx, ny, goal[0], goal[1])
                heapq.heappush(open_heap, (f, cand, nxt))
    return None, 0.0, explored


def find_path(
    m: MapModel,
    start: Cell,
    goal: Cell,
    algorithm: str = "astar",
    movement: MovementModel | None = None,
) -> PathResult:
    """Run ``algorithm`` on map ``m`` from ``start`` to ``goal`` (cell coords)."""
    mv = movement or MovementModel()
    for label, cell in (("start", start), ("goal", goal)):
        x, y = cell
        if not m.in_bounds(x, y):
            return PathResult(algorithm, False, error=f"{label} {cell} out of bounds")
        if not m.is_walkable(x, y):
            return PathResult(algorithm, False, error=f"{label} {cell} is not walkable")

    tracemalloc.start()
    t0 = time.perf_counter()
    error: str | None = None
    path: list[Cell] | None = None
    cost = 0.0
    explored: list[Cell] = []
    try:
        name = algorithm.lower()
        base, _, suffix = name.partition("+")
        smooth = suffix == "smoothing"
        if suffix not in ("", "smoothing") or (smooth and base != "astar"):
            raise ValueError(f"unknown algorithm {algorithm!r} (use one of {', '.join(KNOWN_ALGORITHMS)})")
        if base == "astar":
            path, cost, explored = _uniform_cost(m, start, goal, mv, heuristic=mv.heuristic)
        elif base == "dijkstra":
            path, cost, explored = _uniform_cost(m, start, goal, mv, heuristic=_zero_heuristic)
        elif base == "bfs":
            path, cost, explored = _bfs(m, start, goal, mv)
        elif base == "thetastar":
            path, cost, explored = _thetastar(m, start, goal, mv)
        elif base == "thetastar-lazy":
            path, cost, explored = _thetastar_lazy(m, start, goal, mv)
        else:
            raise ValueError(f"unknown algorithm {algorithm!r} (use one of {', '.join(KNOWN_ALGORITHMS)})")
        if smooth and path is not None:
            path = smooth_path(m, path, mv)
            cost = waypoint_cost(path)
    except ValueError as exc:
        error = str(exc)
    wall = time.perf_counter() - t0
    mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    if error is not None or path is None:
        return PathResult(
            algorithm,
            False,
            explored=explored,
            wall_time_s=wall,
            mem_peak_bytes=mem,
            error=error or "no path exists between the given cells",
        )
    return PathResult(
        algorithm,
        True,
        path=path,
        path_cost=cost,
        nodes_expanded=len(explored),
        explored=explored,
        wall_time_s=wall,
        mem_peak_bytes=mem,
    )
