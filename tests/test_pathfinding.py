import itertools
import math

import numpy as np
import pytest

from gridpath.algorithms import find_path
from gridpath.mapmodel import MapModel
from gridpath.movement import MovementModel


def make_map(
    w: int,
    h: int,
    blocked: set[tuple[int, int]] | None = None,
    weights: dict[tuple[int, int], float] | None = None,
) -> MapModel:
    walkable = np.ones((h, w), dtype=bool)
    for x, y in blocked or ():
        walkable[y, x] = False
    wts = None
    if weights is not None:
        wts = np.ones((h, w))
        for (x, y), c in weights.items():
            wts[y, x] = c
    return MapModel("test", w, h, 16, 12, walkable, wts)


def assert_valid_path(
    m: MapModel, path: list[tuple[int, int]], start: tuple[int, int], goal: tuple[int, int], mv: MovementModel
) -> None:
    assert path[0] == start
    assert path[-1] == goal
    for (ax, ay), (bx, by) in itertools.pairwise(path):
        assert m.in_bounds(bx, by)
        assert m.is_walkable(bx, by)
        cheb = max(abs(ax - bx), abs(ay - by))
        man = abs(ax - bx) + abs(ay - by)
        assert cheb == 1
        assert man <= (2 if mv.connectivity == 8 else 1)


def test_maze_all_algorithms_agree():
    blocked = {(x, 1) for x in range(5)} | {(4, 2), (4, 3)}
    m = make_map(7, 5, blocked)
    start, goal = (0, 0), (6, 0)
    mv = MovementModel()
    bfs = find_path(m, start, goal, "bfs", mv)
    dij = find_path(m, start, goal, "dijkstra", mv)
    ast = find_path(m, start, goal, "astar", mv)
    assert bfs.success
    assert dij.success
    assert ast.success
    assert dij.path_cost == bfs.path_cost  # unweighted: same optimal cost
    assert ast.path_cost == bfs.path_cost
    for r in (bfs, dij, ast):
        assert_valid_path(m, r.path, start, goal, mv)
    assert ast.nodes_expanded <= dij.nodes_expanded


def test_dijkstra_respects_weights():
    m = make_map(5, 3, weights={(2, 1): 10.0})
    start, goal = (0, 1), (4, 1)
    mv = MovementModel()
    dij = find_path(m, start, goal, "dijkstra", mv)
    ast = find_path(m, start, goal, "astar", mv)
    assert dij.success
    assert dij.path_cost == pytest.approx(6.0)
    assert (2, 1) not in dij.path
    assert ast.success
    assert ast.path_cost == pytest.approx(6.0)
    bfs = find_path(m, start, goal, "bfs", mv)
    assert bfs.success
    assert bfs.path_cost == 4.0


def test_corner_cutting_rule():
    m = make_map(3, 3, blocked={(0, 1), (1, 0)})
    start, goal = (0, 0), (1, 1)
    strict = find_path(m, start, goal, "astar", MovementModel(connectivity=8))
    assert not strict.success
    lax = find_path(m, start, goal, "astar", MovementModel(connectivity=8, corner_cutting=True))
    assert lax.success
    assert lax.path == [start, goal]
    assert lax.path_cost == pytest.approx(math.sqrt(2.0))


def test_no_path():
    m = make_map(4, 4, blocked={(1, y) for y in range(4)})
    r = find_path(m, (0, 0), (3, 0), "astar")
    assert not r.success
    assert r.path == []
    assert r.error


def test_blocked_and_out_of_bounds_endpoints():
    m = make_map(4, 4, blocked={(2, 2)})
    r = find_path(m, (2, 2), (0, 0), "bfs")
    assert not r.success
    assert "not walkable" in (r.error or "")
    r2 = find_path(m, (0, 0), (9, 9), "astar")
    assert not r2.success
    assert "out of bounds" in (r2.error or "")


def test_unknown_algorithm():
    m = make_map(4, 4)
    r = find_path(m, (0, 0), (1, 0), "quantum")
    assert not r.success
    assert "unknown algorithm" in (r.error or "")


def test_start_equals_goal():
    m = make_map(4, 4)
    r = find_path(m, (2, 2), (2, 2), "astar")
    assert r.success
    assert r.path == [(2, 2)]
    assert r.path_cost == 0.0


def test_metrics_populated():
    m = make_map(10, 10)
    r = find_path(m, (0, 0), (9, 9), "astar")
    assert r.success
    assert r.nodes_expanded > 0
    assert r.wall_time_s >= 0.0
    assert len(r.explored) == r.nodes_expanded
