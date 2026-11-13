"""Obstacle engine: stationary blockers overlaid on a map for planning and simulation.

The engine never touches the search code: every algorithm funnels walkability
through ``MapModel.is_walkable`` / ``line_of_sight``, so a world with blockers
just hands searches an *effective map* (base walkability minus the cells the
blockers occupy). :func:`simulate` plans once on that effective map and walks
the route one grid cell per tick, logging one frame per tick so results can be
animated later.

Moving blockers (patrols) with reactive wait/replan behaviour are parked in
TODO.md — this static-only shape keeps the seam they would plug into: a time-
varying ``blocked_cells(t)`` plus a replanning policy around :func:`_plan`.
"""

import itertools
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from .algorithms import find_path
from .mapmodel import MapModel
from .movement import MovementModel

Cell = tuple[int, int]


def supercover_cells(a: Cell, b: Cell) -> list[Cell]:
    """Ordered cells whose interiors the straight segment ``a`` -> ``b`` crosses.

    The same integer line walk that :meth:`MapModel.line_of_sight` tests for
    walkability, returned as an explicit cell list so waypoint routes (Theta*,
    A* + smoothing) can be walked one grid step at a time. Consecutive cells are
    always legal moves under 8-connectivity; axis-aligned segments yield one
    cell per step, sloped ones may yield two cells in a column when the line
    crosses two rows within it.
    """
    x0, y0 = a
    x1, y1 = b
    if a == b:
        return [a]
    dx, dy = x1 - x0, y1 - y0
    adx, ady = abs(dx), abs(dy)
    steep = ady > adx
    lu, lv = (ady, adx) if steep else (adx, ady)  # u runs along the dominant axis
    su = 1 if (dy if steep else dx) > 0 else -1
    sv = 1 if (dx if steep else dy) > 0 else -1
    out: list[Cell] = []
    for i in range(lu + 1):
        ulo = max(2 * i - 1, 0)
        uhi = min(2 * i + 1, 2 * lu)
        vlo, vhi = lv * ulo, lv * uhi
        mid_r = (vlo + vhi) // (4 * lu)
        for r in (mid_r - 1, mid_r, mid_r + 1):  # entered rows: at most two of these
            if vlo < lu * (2 * r + 1) and lu * (2 * r - 1) < vhi:
                out.append((x0 + sv * r, y0 + su * i) if steep else (x0 + su * i, y0 + sv * r))
    return out


@dataclass(frozen=True)
class Blocker:
    """A stationary footprint: cells that stay blocked for the whole run."""

    id: str
    cells: tuple[Cell, ...]  # footprint

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError(f"blocker {self.id!r} needs at least one cell")

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "cells": [[x, y] for x, y in self.cells]}

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> Blocker:
        cells = tuple((int(p[0]), int(p[1])) for p in doc.get("cells", []))
        return cls(id=str(doc["id"]), cells=cells)


class ObstacleWorld:
    """A map plus its stationary blockers; the unit of work for planning and simulation.

    Viewer-facing (5e) operations are :meth:`add_blocker`, :meth:`remove_blocker`
    and :meth:`move_blocker_to`; queries are :attr:`blocked_cells` and
    :meth:`effective_map`.
    """

    def __init__(self, m: MapModel, blockers: Iterable[Blocker] = ()) -> None:
        self.map = m
        self.blockers: dict[str, Blocker] = {}
        for blocker in blockers:
            self.add_blocker(blocker)

    def add_blocker(self, blocker: Blocker) -> None:
        if blocker.id in self.blockers:
            raise ValueError(f"duplicate blocker id {blocker.id!r}")
        for x, y in blocker.cells:
            if not self.map.in_bounds(x, y):
                raise ValueError(f"blocker {blocker.id!r} has out-of-bounds cell ({x}, {y})")
        self.blockers[blocker.id] = blocker

    def remove_blocker(self, blocker_id: str) -> None:
        if blocker_id not in self.blockers:
            raise ValueError(f"no blocker {blocker_id!r}")
        del self.blockers[blocker_id]

    def move_blocker_to(self, blocker_id: str, cell: Cell) -> None:
        """Reposition a blocker to a single-cell footprint."""
        blocker = self.blockers.get(blocker_id)
        if blocker is None:
            raise ValueError(f"no blocker {blocker_id!r}")
        x, y = cell
        if not self.map.in_bounds(x, y):
            raise ValueError(f"cell ({x}, {y}) out of bounds")
        self.blockers[blocker_id] = Blocker(id=blocker.id, cells=(cell,))

    @property
    def blocked_cells(self) -> frozenset[Cell]:
        """Every cell occupied by any blocker."""
        return frozenset(c for b in self.blockers.values() for c in b.cells)

    def effective_map(self) -> MapModel:
        """A copy of the map with the blocked cells made unwalkable."""
        walkable = self.map.walkable.copy()
        for x, y in self.blocked_cells:
            walkable[y, x] = False
        return MapModel(
            name=self.map.name,
            width=self.map.width,
            height=self.map.height,
            cell_size_x=self.map.cell_size_x,
            cell_size_y=self.map.cell_size_y,
            walkable=walkable,
            weights=self.map.weights,
            source=dict(self.map.source),
            notes=list(self.map.notes),
        )


def _expand_waypoints(path: list[Cell]) -> list[Cell]:
    """Walk a route cell-by-cell: unit steps pass through, longer segments expand."""
    out: list[Cell] = []
    for a, b in itertools.pairwise(path):
        segment = supercover_cells(a, b)
        if not out or out[-1] != segment[0]:
            out.append(segment[0])
        out.extend(segment[1:])
    if not out:
        out = list(path[:1])
    return out


@dataclass(frozen=True)
class SimConfig:
    """Simulation policy: which planner to use."""

    algorithm: str = "astar"
    movement: MovementModel | None = None


@dataclass(frozen=True)
class Frame:
    """One tick of a simulation: agent position and what happened."""

    t: int
    agent: Cell
    event: Literal["start", "step", "arrive"]


@dataclass
class SimulationResult:
    success: bool
    frames: list[Frame] = field(default_factory=list)
    steps_moved: int = 0
    distance: float = 0.0  # walk distance actually travelled (orthogonal 1, diagonal ~1.41)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "steps_moved": self.steps_moved,
            "distance": round(self.distance, 3),
            "error": self.error,
            "frames": [{"t": f.t, "agent": list(f.agent), "event": f.event} for f in self.frames],
        }


def _plan(
    world: ObstacleWorld, start: Cell, goal: Cell, cfg: SimConfig, mv: MovementModel
) -> list[Cell] | None:
    """Plan on the effective map; None when no path exists."""
    if start == goal:
        return [start]
    result = find_path(world.effective_map(), start, goal, algorithm=cfg.algorithm, movement=mv)
    if not result.success:
        return None
    return _expand_waypoints(result.path)


def _step_cost(a: Cell, b: Cell, mv: MovementModel) -> float:
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return mv.diagonal_cost if (dx and dy) else mv.orthogonal_cost


def simulate(
    m: MapModel,
    start: Cell,
    goal: Cell,
    blockers: Iterable[Blocker] = (),
    config: SimConfig | None = None,
) -> SimulationResult:
    """Walk ``start`` -> ``goal`` around stationary blockers; one frame per tick.

    The route is planned once on the effective map (blocked cells unwalkable)
    and then walked one grid cell per tick — with stationary blockers nothing
    can change underfoot, so no conflict handling is needed. Waypoint routes
    (Theta*, A* + smoothing) are expanded to unit steps first. Fails fast when
    an endpoint is out of bounds, unwalkable, or occupied, or when no path
    exists around the blockers.
    """
    cfg = config or SimConfig()
    mv = cfg.movement or MovementModel()
    world = ObstacleWorld(m, blockers)

    def fail(message: str) -> SimulationResult:
        return SimulationResult(success=False, error=message)

    for label, cell in (("start", start), ("goal", goal)):
        x, y = cell
        if not m.in_bounds(x, y):
            return fail(f"{label} {cell} out of bounds")
        if not m.is_walkable(x, y):
            return fail(f"{label} {cell} is not walkable")
    blocked = world.blocked_cells
    if start in blocked:
        return fail(f"start {start} is occupied by a blocker")
    if goal in blocked:
        return fail(f"goal {goal} is occupied by a blocker")

    route = _plan(world, start, goal, cfg, mv)
    if route is None:
        return fail("no path to the goal exists")

    frames = [Frame(0, start, "start")]
    pos = start
    steps_moved = 0
    distance = 0.0
    for t, nxt in enumerate(route[1:], start=1):
        distance += _step_cost(pos, nxt, mv)
        pos = nxt
        steps_moved += 1
        frames.append(Frame(t, pos, "arrive" if pos == goal else "step"))

    return SimulationResult(
        success=True,
        frames=frames,
        steps_moved=steps_moved,
        distance=distance,
    )
