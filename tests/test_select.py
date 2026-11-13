"""Unit tests for gridpath.select (cell snapping + furthest-point selection)."""

import numpy as np

from gridpath.mapmodel import MapModel
from gridpath.select import farthest_pair, farthest_point, nearest_walkable, walkable_cells


def _map(cells: list[tuple[int, int]]) -> MapModel:
    w = max(x for x, _ in cells) + 1
    h = max(y for _, y in cells) + 1
    grid = np.zeros((h, w), dtype=bool)
    for x, y in cells:
        grid[y, x] = True
    return MapModel("t", w, h, 16, 12, grid)


def test_walkable_cells_row_major() -> None:
    m = _map([(0, 1), (3, 0), (1, 1), (0, 0)])
    assert walkable_cells(m) == [(0, 0), (3, 0), (0, 1), (1, 1)]


def test_nearest_walkable_identity() -> None:
    m = _map([(2, 2)])
    assert nearest_walkable(m, 2, 2) == (2, 2)


def test_nearest_walkable_snaps_to_closest() -> None:
    m = _map([(0, 0), (10, 0)])
    assert nearest_walkable(m, 1, 0) == (0, 0)
    assert nearest_walkable(m, 9, 0) == (10, 0)


def test_nearest_walkable_tie_breaks_row_major() -> None:
    # (5, 5) is equidistant from (4, 5) and (5, 4); the smaller y wins
    m = _map([(4, 5), (5, 4)])
    assert nearest_walkable(m, 5, 5) == (5, 4)


def test_nearest_walkable_out_of_bounds() -> None:
    m = _map([(0, 0)])
    assert nearest_walkable(m, -3, -3) == (0, 0)


def test_farthest_point_and_tie_break() -> None:
    m = _map([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)])
    assert farthest_point(m, (2, 0)) == (0, 0)  # equidistant ends; row-major wins
    assert farthest_point(m, (0, 0)) == (4, 0)


def test_farthest_pair_line_endpoints() -> None:
    m = _map([(0, 0), (1, 0), (2, 0), (3, 0)])
    pair = farthest_pair(m)
    assert pair is not None
    assert set(pair) == {(0, 0), (3, 0)}


def test_farthest_pair_single_cell() -> None:
    m = _map([(7, 3)])
    assert farthest_pair(m) == ((7, 3), (7, 3))


def test_empty_map_returns_none() -> None:
    m = MapModel("t", 2, 2, 16, 12, np.zeros((2, 2), dtype=bool))
    assert walkable_cells(m) == []
    assert nearest_walkable(m, 0, 0) is None
    assert farthest_point(m, (0, 0)) is None
    assert farthest_pair(m) is None


def test_farthest_pair_stays_in_one_component() -> None:
    # a 3-cell line plus a lone cell; the pair must come from one component
    m = _map([(0, 0), (1, 0), (2, 0), (10, 5)])
    pair = farthest_pair(m)
    assert pair is not None
    assert set(pair) == {(0, 0), (2, 0)}


def test_farthest_point_stays_in_anchor_component() -> None:
    m = _map([(0, 0), (1, 0), (2, 0), (10, 5)])
    assert farthest_point(m, (10, 5)) == (10, 5)  # lone cell: only itself is connected
    assert farthest_point(m, (1, 0)) == (0, 0)  # equidistant ends; row-major wins


def test_farthest_pair_connectivity_8_diagonal() -> None:
    # diagonal touch: one component under 8-conn, two separate under 4-conn
    m = _map([(0, 0), (1, 1)])
    pair8 = farthest_pair(m, connectivity=8)
    assert pair8 is not None
    assert set(pair8) == {(0, 0), (1, 1)}
    pair4 = farthest_pair(m, connectivity=4)
    assert pair4 == ((0, 0), (0, 0))  # tie on size/diameter -> first discovered


def test_farthest_point_snaps_non_walkable_anchor() -> None:
    m = _map([(0, 0), (1, 0), (2, 0), (5, 5)])
    assert farthest_point(m, (0, 1)) == (2, 0)  # anchor snaps to (0, 0), stays in its line
