"""Pluggable A* heuristics and weighted (inflated) A* tests."""

import math
import random

import numpy as np
import pytest

from gridpath.algorithms import find_path
from gridpath.heuristics import HEURISTICS, euclidean, make_heuristic, manhattan, octile
from gridpath.mapmodel import MapModel
from gridpath.movement import MovementModel


def make_map(w: int, h: int, blocked: set[tuple[int, int]] | None = None) -> MapModel:
    walkable = np.ones((h, w), dtype=bool)
    for x, y in blocked or ():
        walkable[y, x] = False
    return MapModel("test", w, h, 16, 12, walkable)


def _random_map() -> MapModel:
    rng = random.Random(42)
    blocked = {(rng.randrange(20), rng.randrange(15)) for _ in range(60)}
    blocked.discard((0, 0))
    blocked.discard((19, 14))
    return make_map(20, 15, blocked=blocked)


def _u_maze() -> MapModel:
    # S-shaped maze of width-1 corridors (same shape as test_thetastar._u_maze).
    blocked = {(x, y) for x in range(5) for y in range(5)}
    for x in range(5):
        blocked.discard((x, 1))
        blocked.discard((x, 3))
    for y in range(5):
        blocked.discard((4, y))
    return make_map(5, 5, blocked)


# -- base heuristics -----------------------------------------------------------


def test_base_heuristic_values():
    assert manhattan(0, 0, 3, 4) == 7.0
    assert octile(0, 0, 3, 4) == pytest.approx(3.0 * math.sqrt(2.0) + 1.0)
    assert euclidean(0, 0, 3, 4) == pytest.approx(5.0)


def test_heuristics_tuple_lists_all_names():
    assert HEURISTICS == ("manhattan", "octile", "euclidean")


# -- make_heuristic -------------------------------------------------------------


def test_make_heuristic_inflation_scaling():
    h = make_heuristic("manhattan", 1.5)
    assert h(0, 0, 3, 4) == pytest.approx(10.5)
    # w == 1 returns the base function itself
    assert make_heuristic("octile") is octile


def test_make_heuristic_rejects_bad_input():
    with pytest.raises(ValueError, match="unknown heuristic"):
        make_heuristic("chebyshev")
    with pytest.raises(ValueError, match="inflation must be >= 0"):
        make_heuristic("manhattan", -0.1)


# -- MovementModel integration -------------------------------------------------


def test_auto_heuristic_follows_connectivity():
    assert MovementModel(connectivity=4).heuristic(0, 0, 3, 4) == 7.0
    assert MovementModel(connectivity=8).heuristic(0, 0, 3, 4) == pytest.approx(
        3.0 * math.sqrt(2.0) + 1.0
    )


def test_explicit_heuristic_overrides_auto():
    mv = MovementModel(connectivity=4, heuristic_name="euclidean")
    assert mv.heuristic(0, 0, 3, 4) == pytest.approx(5.0)


# -- weighted A* behaviour ------------------------------------------------------


def test_inflation_zero_equals_dijkstra():
    m = _u_maze()
    start, goal = (0, 1), (0, 3)
    dij = find_path(m, start, goal, "dijkstra")
    zero = find_path(m, start, goal, "astar", MovementModel(inflation=0.0))
    assert dij.success
    assert zero.success
    assert zero.path_cost == pytest.approx(dij.path_cost)
    assert zero.nodes_expanded == dij.nodes_expanded


def test_inflated_astar_bounded_and_fewer_nodes():
    m = _random_map()
    start, goal = (0, 0), (19, 14)
    base = find_path(m, start, goal, "astar")  # auto heuristic (manhattan at conn 4), w = 1
    assert base.success
    inflated = find_path(
        m, start, goal, "astar", MovementModel(heuristic_name="manhattan", inflation=1.5)
    )
    assert inflated.success
    # weighted A* with a consistent h: cost within w x the optimum, and the
    # harder guidance measurably shrinks the search on this map (196 -> 61 nodes)
    assert base.path_cost <= inflated.path_cost <= 1.5 * base.path_cost
    assert inflated.nodes_expanded < base.nodes_expanded
