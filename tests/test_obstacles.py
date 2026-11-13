"""Unit tests for gridpath.obstacles (stationary blockers, effective maps, simulation)."""

import itertools

import numpy as np
import pytest

from gridpath.mapmodel import MapModel
from gridpath.obstacles import Blocker, ObstacleWorld, SimConfig, simulate, supercover_cells


def _map(cells: list[tuple[int, int]]) -> MapModel:
    w = max(x for x, _ in cells) + 1
    h = max(y for _, y in cells) + 1
    grid = np.zeros((h, w), dtype=bool)
    for x, y in cells:
        grid[y, x] = True
    return MapModel("t", w, h, 16, 12, grid)


def test_supercover_axis_aligned() -> None:
    assert supercover_cells((0, 0), (3, 0)) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert supercover_cells((2, 4), (2, 1)) == [(2, 4), (2, 3), (2, 2), (2, 1)]


def test_supercover_diagonal_and_steep() -> None:
    assert supercover_cells((0, 0), (2, 2)) == [(0, 0), (1, 1), (2, 2)]
    # steep segment: two cells in one column where the line crosses two rows
    assert supercover_cells((0, 0), (1, 3)) == [(0, 0), (0, 1), (1, 2), (1, 3)]


def test_supercover_single_cell_and_reverse() -> None:
    assert supercover_cells((5, 5), (5, 5)) == [(5, 5)]
    assert supercover_cells((3, 0), (0, 0)) == [(3, 0), (2, 0), (1, 0), (0, 0)]
    assert supercover_cells((1, 3), (0, 0)) == [(1, 3), (1, 2), (0, 1), (0, 0)]


def test_supercover_steps_are_legal_moves() -> None:
    for a, b in (((0, 0), (7, 3)), ((0, 0), (2, 9)), ((5, 6), (0, 0))):
        cells = supercover_cells(a, b)
        assert cells[0] == a
        assert cells[-1] == b
        for p, q in itertools.pairwise(cells):
            assert max(abs(q[0] - p[0]), abs(q[1] - p[1])) == 1


def test_blocker_validation() -> None:
    with pytest.raises(ValueError, match="needs at least one cell"):
        Blocker("s", cells=())


def test_blocker_json_roundtrip_ignores_legacy_keys() -> None:
    b = Blocker(id="b1", cells=((2, 3), (4, 5)))
    assert Blocker.from_dict(b.to_dict()) == b
    # old sim.json docs carried moving-blocker fields; they are ignored now
    legacy = {"id": "p1", "kind": "moving", "cells": [[1, 2]], "path": [], "speed": 2, "loop": False}
    assert Blocker.from_dict(legacy) == Blocker(id="p1", cells=((1, 2),))


def test_world_add_remove_move() -> None:
    m = _map([(x, 0) for x in range(5)])
    world = ObstacleWorld(m)
    world.add_blocker(Blocker("b1", cells=((2, 0),)))
    with pytest.raises(ValueError, match="duplicate blocker id"):
        world.add_blocker(Blocker("b1", cells=((3, 0),)))  # duplicate id
    with pytest.raises(ValueError, match="out-of-bounds"):
        world.add_blocker(Blocker("out", cells=((9, 9),)))  # out of bounds
    assert world.blocked_cells == frozenset({(2, 0)})
    world.move_blocker_to("b1", (4, 0))
    assert world.blocked_cells == frozenset({(4, 0)})
    world.remove_blocker("b1")
    assert world.blocked_cells == frozenset()
    with pytest.raises(ValueError, match="no blocker"):
        world.remove_blocker("nope")


def test_world_effective_map_hides_blocked_cells() -> None:
    m = _map([(x, 0) for x in range(5)])
    world = ObstacleWorld(m, [Blocker("b1", cells=((2, 0),))])
    eff = world.effective_map()
    assert not eff.is_walkable(2, 0)
    assert eff.is_walkable(1, 0)
    assert eff.is_walkable(3, 0)


def test_sim_open_line_no_blockers() -> None:
    m = _map([(x, 0) for x in range(5)])
    result = simulate(m, (0, 0), (4, 0))
    assert result.success
    assert result.steps_moved == 4
    assert result.distance == pytest.approx(4.0)


def test_sim_static_blocker_forces_detour() -> None:
    m = _map([(x, y) for y in range(3) for x in range(5)])
    result = simulate(m, (0, 1), (4, 1), [Blocker("b1", cells=((2, 1),))])
    assert result.success
    trajectory = [f.agent for f in result.frames]
    assert (2, 1) not in trajectory
    assert result.distance > 4.0  # detour beats the straight line


def test_sim_static_blocker_severs_corridor_fails() -> None:
    m = _map([(x, 1) for x in range(5)])
    result = simulate(m, (0, 1), (4, 1), [Blocker("b1", cells=((2, 1),))])
    assert not result.success
    assert "no path" in (result.error or "")


def test_sim_start_occupied_fails_fast() -> None:
    m = _map([(x, 0) for x in range(5)])
    result = simulate(m, (2, 0), (4, 0), [Blocker("b1", cells=((2, 0),))])
    assert not result.success
    assert "occupied" in (result.error or "")


def test_sim_waypoint_algorithm_walks_cell_by_cell() -> None:
    m = _map([(x, 0) for x in range(7)])
    result = simulate(m, (0, 0), (6, 0), config=SimConfig(algorithm="thetastar-lazy"))
    assert result.success
    trajectory = [f.agent for f in result.frames]
    for a, b in itertools.pairwise(trajectory):
        assert max(abs(b[0] - a[0]), abs(b[1] - a[1])) <= 1


def test_sim_result_to_dict_roundtrip() -> None:
    m = _map([(x, 0) for x in range(5)])
    result = simulate(m, (0, 0), (4, 0))
    doc = result.to_dict()
    assert doc["success"] is True
    frames = doc["frames"]
    assert isinstance(frames, list)
    assert len(frames) == 5  # start frame + one per step
    first = frames[0]
    last = frames[-1]
    assert isinstance(first, dict)
    assert isinstance(last, dict)
    assert first["event"] == "start"
    assert last["event"] == "arrive"
    assert last["agent"] == [4, 0]
