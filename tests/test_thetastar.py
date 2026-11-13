"""Theta* (any-angle A*), line_of_sight, and string-pulling smoothing tests."""

import itertools
import math
import random

import numpy as np
import pytest

from gridpath.algorithms import find_path
from gridpath.mapmodel import MapModel
from gridpath.movement import MovementModel
from gridpath.smoothing import smooth_path, waypoint_cost


def make_map(w: int, h: int, blocked: set[tuple[int, int]] | None = None) -> MapModel:
    walkable = np.ones((h, w), dtype=bool)
    for x, y in blocked or ():
        walkable[y, x] = False
    return MapModel("test", w, h, 16, 12, walkable)


# -- line_of_sight -----------------------------------------------------------


def test_los_open_straight_and_diagonal():
    m = make_map(5, 5)
    assert m.line_of_sight((0, 0), (4, 0))  # axis-aligned works under default 4-connectivity
    assert not m.line_of_sight((0, 0), (4, 4))  # diagonal needs 8-connectivity
    assert m.line_of_sight((0, 0), (4, 4), connectivity=8)


def test_los_blocked_cell_on_line():
    m = make_map(5, 5, blocked={(2, 0)})
    assert not m.line_of_sight((0, 0), (4, 0))
    # a line that avoids the block still passes
    assert m.line_of_sight((0, 1), (4, 1))


def test_los_corner_case():
    # (0,0) -> (2,2) is a clean diagonal; the corner rule looks at (1,0) and (0,1).
    blocked = {(1, 0)}
    m = make_map(3, 3, blocked)
    assert not m.line_of_sight((0, 0), (2, 2), connectivity=8)
    assert m.line_of_sight((0, 0), (2, 2), connectivity=8, corner_cutting=True)
    # a blocked cell on the line itself always fails
    m2 = make_map(3, 3, blocked={(1, 1)})
    assert not m2.line_of_sight((0, 0), (2, 2), connectivity=8, corner_cutting=True)


def test_los_grazed_vertex_makes_only_orthogonal_moves():
    # (0,0) -> (4,2) passes exactly through grid vertex (2,1); the traversal is
    # (0,0),(1,0),(1,1),(2,1),(3,1),(3,2),(4,2) — all orthogonal steps, so no
    # corner rule applies. It is still a sloped segment, so 8-connectivity is
    # required (a 4-connected unit would walk the staircase, not the chord).
    m = make_map(5, 3)
    assert not m.line_of_sight((0, 0), (4, 2))
    assert m.line_of_sight((0, 0), (4, 2), connectivity=8)
    # a cell the segment merely grazes ((2,0) is touched at no point) does not block
    m_graze = make_map(5, 3, blocked={(2, 0)})
    assert m_graze.line_of_sight((0, 0), (4, 2), connectivity=8)
    # a cell the segment actually passes through does
    m_on = make_map(5, 3, blocked={(1, 1)})
    assert not m_on.line_of_sight((0, 0), (4, 2), connectivity=8)


def _los_reference(m: MapModel, a: tuple[int, int], b: tuple[int, int], connectivity: int = 8) -> bool:
    """Independent pure-Python supercover reference (exact integer arithmetic)."""
    x0, y0 = a
    x1, y1 = b
    if not (m.in_bounds(x0, y0) and m.in_bounds(x1, y1)):
        return False
    dx, dy = x1 - x0, y1 - y0
    adx, ady = abs(dx), abs(dy)
    if a == b:
        return m.is_walkable(x0, y0)
    if adx > 0 and ady > 0 and connectivity != 8:
        return False
    swapped = ady > adx
    lu, lv = (ady, adx) if swapped else (adx, ady)
    su = 1 if (dy if swapped else dx) > 0 else -1
    sv = 1 if (dx if swapped else dy) > 0 else -1

    def gcell(i: int, r: int) -> tuple[int, int]:
        return (x0 + sv * r, y0 + su * i) if swapped else (x0 + su * i, y0 + sv * r)

    cols: list[list[int]] = []
    for i in range(lu + 1):
        ulo, uhi = max(2 * i - 1, 0), min(2 * i + 1, 2 * lu)
        vlo, vhi = lv * ulo, lv * uhi
        cols.append([r for r in range(-1, lv + 2) if vlo < lu * (2 * r + 1) and lu * (2 * r - 1) < vhi])
    for i, rows in enumerate(cols):
        assert rows, f"column {i} of {a}->{b} has no entered row"
        for r in rows:
            if not m.is_walkable(*gcell(i, r)):
                return False
    for i in range(lu):  # diagonal transitions between consecutive columns
        if cols[i + 1][0] != cols[i][-1]:
            if connectivity != 8:
                return False
            if not m.is_walkable(*gcell(i + 1, cols[i][-1])):
                return False
            if not m.is_walkable(*gcell(i, cols[i + 1][0])):
                return False
    return True


def test_los_fuzz_matches_reference():
    rng = random.Random(7)
    for _ in range(400):
        w, h = 12, 9
        m = make_map(w, h, blocked={(rng.randrange(w), rng.randrange(h)) for _ in range(25)})
        a = (rng.randrange(w), rng.randrange(h))
        b = (rng.randrange(w), rng.randrange(h))
        assert m.line_of_sight(a, b, connectivity=8) == _los_reference(m, a, b)


def test_los_same_cell_and_out_of_bounds():
    m = make_map(4, 4, blocked={(1, 1)})
    assert m.line_of_sight((2, 2), (2, 2))
    assert not m.line_of_sight((1, 1), (1, 1))
    assert not m.line_of_sight((0, 0), (9, 0))


# -- Theta* ------------------------------------------------------------------


def test_thetastar_open_grid_straight_line():
    m = make_map(10, 10)
    # axis-aligned, default 4-connectivity: one straight segment
    r = find_path(m, (0, 0), (9, 0), "thetastar")
    assert r.success
    assert r.path == [(0, 0), (9, 0)]
    assert r.path_cost == pytest.approx(9.0)
    # diagonal under 8-connectivity: one straight segment of length 9*sqrt(2)
    r8 = find_path(m, (0, 0), (9, 9), "thetastar", MovementModel(connectivity=8))
    assert r8.success
    assert r8.path == [(0, 0), (9, 9)]
    assert r8.path_cost == pytest.approx(9.0 * math.sqrt(2.0))


def _u_maze() -> MapModel:
    # S-shaped maze of width-1 corridors; no straight shortcut can cut a corner.
    blocked = {(x, y) for x in range(5) for y in range(5)}
    for x in range(5):
        blocked.discard((x, 1))
        blocked.discard((x, 3))
    for y in range(5):
        blocked.discard((4, y))
    return make_map(5, 5, blocked)


def test_thetastar_maze_equals_astar_cost():
    m = _u_maze()
    start, goal = (0, 1), (0, 3)
    ast = find_path(m, start, goal, "astar")
    the = find_path(m, start, goal, "thetastar")
    assert ast.success
    assert the.success
    assert the.path_cost == pytest.approx(ast.path_cost)
    # every waypoint segment must have clear line of sight under the movement rules
    for a, b in itertools.pairwise(the.path):
        assert m.line_of_sight(a, b)


def test_thetastar_4connectivity_never_cuts_diagonally():
    m = make_map(5, 5)
    r = find_path(m, (0, 0), (4, 4), "thetastar")  # default connectivity is 4
    assert r.success
    assert r.path[0] == (0, 0)
    assert r.path[-1] == (4, 4)
    assert r.path_cost == pytest.approx(8.0)  # Manhattan distance, no diagonal cuts
    for (ax, ay), (bx, by) in itertools.pairwise(r.path):
        assert ax == bx or ay == by


def test_thetastar_random_map_segments_valid():
    rng = random.Random(42)
    blocked = {(rng.randrange(20), rng.randrange(15)) for _ in range(60)}
    blocked.discard((0, 0))
    blocked.discard((19, 14))
    m = make_map(20, 15, blocked=blocked)
    mv = MovementModel(connectivity=8)
    r = find_path(m, (0, 0), (19, 14), "thetastar", mv)
    assert r.success
    for a, b in itertools.pairwise(r.path):
        assert m.line_of_sight(a, b, connectivity=8)
    assert r.path_cost == pytest.approx(waypoint_cost(r.path))


def test_thetastar_no_path():
    m = make_map(4, 4, blocked={(1, y) for y in range(4)})
    r = find_path(m, (0, 0), (3, 0), "thetastar")
    assert not r.success
    assert r.path == []
    assert r.error


def test_thetastar_start_equals_goal():
    m = make_map(4, 4)
    r = find_path(m, (2, 2), (2, 2), "thetastar")
    assert r.success
    assert r.path == [(2, 2)]
    assert r.path_cost == 0.0


# -- lazy Theta* ---------------------------------------------------------------


def test_thetastar_lazy_open_grid_straight_line():
    m = make_map(10, 10)
    r = find_path(m, (0, 0), (9, 0), "thetastar-lazy")
    assert r.success
    assert r.path == [(0, 0), (9, 0)]
    assert r.path_cost == pytest.approx(9.0)
    r8 = find_path(m, (0, 0), (9, 9), "thetastar-lazy", MovementModel(connectivity=8))
    assert r8.success
    assert r8.path == [(0, 0), (9, 9)]
    assert r8.path_cost == pytest.approx(9.0 * math.sqrt(2.0))


def test_thetastar_lazy_maze_equals_astar_cost():
    m = _u_maze()
    start, goal = (0, 1), (0, 3)
    ast = find_path(m, start, goal, "astar")
    lazy = find_path(m, start, goal, "thetastar-lazy")
    assert ast.success
    assert lazy.success
    assert lazy.path_cost == pytest.approx(ast.path_cost)
    for a, b in itertools.pairwise(lazy.path):
        assert m.line_of_sight(a, b)


def test_thetastar_lazy_random_map_segments_valid():
    rng = random.Random(42)
    blocked = {(rng.randrange(20), rng.randrange(15)) for _ in range(60)}
    blocked.discard((0, 0))
    blocked.discard((19, 14))
    m = make_map(20, 15, blocked=blocked)
    mv = MovementModel(connectivity=8)
    r = find_path(m, (0, 0), (19, 14), "thetastar-lazy", mv)
    assert r.success
    for a, b in itertools.pairwise(r.path):
        assert m.line_of_sight(a, b, connectivity=8)
    assert r.path_cost == pytest.approx(waypoint_cost(r.path))
    # never worse than the plain grid search on the same map
    ast = find_path(m, (0, 0), (19, 14), "astar", mv)
    assert r.path_cost <= ast.path_cost + 1e-9


def test_thetastar_lazy_no_path_and_trivial():
    m = make_map(4, 4, blocked={(1, y) for y in range(4)})
    r = find_path(m, (0, 0), (3, 0), "thetastar-lazy")
    assert not r.success
    assert r.path == []
    assert r.error
    open_map = make_map(4, 4)
    t = find_path(open_map, (2, 2), (2, 2), "thetastar-lazy")
    assert t.success
    assert t.path == [(2, 2)]
    assert t.path_cost == 0.0


# -- string-pulling smoothing --------------------------------------------------


def test_smooth_staircase_to_diagonal():
    m = make_map(5, 5)
    staircase = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (3, 3)]
    pts = smooth_path(m, staircase, MovementModel(connectivity=8))
    assert pts == [(0, 0), (3, 3)]
    assert waypoint_cost(pts) == pytest.approx(3.0 * math.sqrt(2.0))


def test_smooth_keeps_corners_when_blocked():
    m = make_map(5, 5, blocked={(1, 1)})
    l_path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]
    pts = smooth_path(m, l_path, MovementModel(connectivity=8))
    assert pts == [(0, 0), (2, 0), (2, 2)]  # the cut across (1,1) is not possible


def test_smooth_astar_staircase_on_open_grid():
    m = make_map(10, 10)
    mv = MovementModel(connectivity=8)
    ast = find_path(m, (0, 0), (9, 9), "astar", mv)
    assert ast.success
    pts = smooth_path(m, ast.path, mv)
    assert pts == [(0, 0), (9, 9)]
    # on an open grid A* is already Euclidean-optimal, so smoothing ties it
    assert waypoint_cost(pts) <= ast.path_cost


def test_smooth_beats_astar_around_obstacle():
    m = make_map(5, 5, blocked={(2, 2)})
    mv = MovementModel(connectivity=8)
    ast = find_path(m, (0, 0), (4, 4), "astar", mv)
    assert ast.success
    pts = smooth_path(m, ast.path, mv)
    assert pts[0] == (0, 0)
    assert pts[-1] == (4, 4)
    for a, b in itertools.pairwise(pts):
        assert m.line_of_sight(a, b, connectivity=8)
    # the any-angle path cuts across the obstacle's corner region
    assert waypoint_cost(pts) < ast.path_cost


def test_smooth_short_path_unchanged():
    m = make_map(4, 4)
    assert smooth_path(m, [(1, 1)]) == [(1, 1)]
    assert smooth_path(m, [(0, 0), (3, 1)]) == [(0, 0), (3, 1)]


# -- composite entries via find_path -------------------------------------------


def test_find_path_astar_smoothing_composite():
    m = make_map(5, 5, blocked={(2, 2)})
    mv = MovementModel(connectivity=8)
    ast = find_path(m, (0, 0), (4, 4), "astar", mv)
    r = find_path(m, (0, 0), (4, 4), "astar+smoothing", mv)
    assert r.success
    assert r.algorithm == "astar+smoothing"
    assert r.nodes_expanded == ast.nodes_expanded  # smoothing does not search
    assert r.path == smooth_path(m, ast.path, mv)
    for a, b in itertools.pairwise(r.path):
        assert m.line_of_sight(a, b, connectivity=8)
    assert r.path_cost == pytest.approx(waypoint_cost(r.path))


def test_find_path_astar_smoothing_open_grid_single_segment():
    m = make_map(10, 10)
    r = find_path(m, (0, 0), (9, 9), "astar+smoothing", MovementModel(connectivity=8))
    assert r.success
    assert r.path == [(0, 0), (9, 9)]
    assert r.path_cost == pytest.approx(9.0 * math.sqrt(2.0))


def test_find_path_rejects_other_composites():
    m = make_map(5, 5)
    for name in ("bfs+smoothing", "dijkstra+smoothing", "thetastar+smoothing", "astar+foo"):
        r = find_path(m, (0, 0), (4, 4), name)
        assert not r.success
        assert "unknown algorithm" in (r.error or "")
