"""End-to-end tests against the real (read-only) BG2 install.

Skipped automatically when no install is available. The install is only ever
read; all outputs go to pytest's tmp_path.
"""

from collections import deque
from pathlib import Path

import pytest
from PIL import Image

from bg2maps.area import extract_area
from bg2maps.store import ResourceStore, find_default_install
from gridpath.algorithms import find_path
from gridpath.mapmodel import MapModel

pytestmark = pytest.mark.skipif(find_default_install() is None, reason="BG2 install not available")


def _reachable_pair(m: MapModel) -> tuple[tuple[int, int], tuple[int, int]]:
    """Pick a start cell and the farthest cell 4-reachable from it."""
    start = next((x, y) for y in range(m.height) for x in range(m.width) if m.is_walkable(x, y))
    seen = {start}
    queue = deque([start])
    farthest = start
    while queue:
        cur = queue.popleft()
        farthest = cur
        x, y = cur
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if m.in_bounds(nx, ny) and m.is_walkable(nx, ny) and (nx, ny) not in seen:
                seen.add((nx, ny))
                queue.append((nx, ny))
    return start, farthest


def test_extract_ar0022_and_pathfind(tmp_path: Path):
    install = find_default_install()
    assert install is not None
    store = ResourceStore(install)
    result = extract_area(store, "AR0022", tmp_path)
    assert result.map.width == 64
    assert result.map.height == 64
    assert result.background_path is not None
    assert Image.open(result.background_path).size == (1024, 768)

    m = MapModel.from_json(result.map_path)
    walk_frac = m.walkable.mean()
    assert 0.1 < walk_frac < 0.5

    start, goal = _reachable_pair(m)
    r = find_path(m, start, goal, "astar")
    assert r.success
    assert r.path[0] == start
    assert r.path[-1] == goal
    for (ax, ay), (bx, by) in zip(r.path, r.path[1:], strict=False):
        assert m.is_walkable(bx, by)
        assert abs(ax - bx) + abs(ay - by) == 1


def test_extract_oh8000(tmp_path: Path):
    install = find_default_install()
    assert install is not None
    store = ResourceStore(install)
    result = extract_area(store, "OH8000", tmp_path)
    assert (result.map.width, result.map.height) == (80, 80)
    assert result.background_path is not None
    assert Image.open(result.background_path).size == (1280, 960)
