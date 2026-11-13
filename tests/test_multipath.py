"""Tests for the multipath CLI: multi-route renders and fan-out."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gridpath.__main__ as gp_main
from gridpath.mapmodel import MapModel
from gridpath.visualize import (
    _best_legend_corner,
    _route_cells,
    annotate_multi_search,
    display_name,
    display_ties,
    render_map,
    route_label,
)


def _write_area(
    maps: Path, code: str, w: int, h: int, blocked: set[tuple[int, int]] | None = None
) -> None:
    walkable = np.ones((h, w), dtype=bool)
    for x, y in blocked or ():
        walkable[y, x] = False
    m = MapModel(code, w, h, 16, 12, walkable)
    d = maps / code
    d.mkdir(parents=True, exist_ok=True)
    _ = m.to_json(d / "map.json")


def _write_fixture(tmp_path: Path) -> None:
    """TT0001 is an open row (all pairs reachable); TT0002 has two isolated cells."""
    maps = tmp_path / "maps"
    _write_area(maps, "TT0001", 5, 1)
    _write_area(maps, "TT0002", 6, 1, blocked={(x, 0) for x in range(1, 5)})


def test_annotate_multi_search_renders(tmp_path: Path) -> None:
    m = MapModel("t", 5, 1, 16, 12, np.ones((1, 5), dtype=bool))
    base = render_map(m)
    routes = [
        ([(0, 0), (4, 0)], "#d62728", "-", "astar -> (4,0)  4.0"),
        ([(0, 0), (2, 0), (4, 0)], "#1f77b4", "--", "bfs -> (4,0)  4.0"),
        ([], "#2ca02c", "-.", "dijkstra -> (4,0)  no path"),  # failed route is skipped
    ]
    out = tmp_path / "multi.png"
    annotate_multi_search(m, base, (0, 0), routes, out, title="t (conn 4)")
    assert out.is_file()
    assert out.stat().st_size > 0


def test_display_name_prettifies_known_and_passes_through_unknown():
    assert display_name("astar") == "A*"
    assert display_name("dijkstra") == "Dijkstra"
    assert display_name("bfs") == "BFS"
    assert display_name("thetastar") == "Theta*"
    assert display_name("thetastar-lazy") == "Theta* (lazy)"
    assert display_name("astar+smoothing") == "A* + smoothing"
    assert display_name("foo") == "foo"  # unknown names pass through


def test_best_legend_corner_prefers_unwalkable_space():
    walkable = np.ones((20, 20), dtype=bool)
    walkable[:6, :6] = False  # top-left corner is unwalkable
    m = MapModel("t", 20, 20, 16, 12, walkable)
    assert _best_legend_corner(m, np.zeros((20, 20), dtype=bool)) == "upper left"
    # fully walkable map: deterministic fallback with no open space
    m_open = MapModel("t", 20, 20, 16, 12, np.ones((20, 20), dtype=bool))
    assert _best_legend_corner(m_open, np.zeros((20, 20), dtype=bool)) == "upper left"


def test_best_legend_corner_avoids_routes():
    m = MapModel("t", 20, 20, 16, 12, np.ones((20, 20), dtype=bool))
    # a route through the top-left block disqualifies that corner
    occ = _route_cells(m, [[(0, 0), (5, 3)]])
    assert _best_legend_corner(m, occ) != "upper left"


def test_route_cells_marks_segments_and_dilates():
    m = MapModel("t", 10, 10, 16, 12, np.ones((10, 10), dtype=bool))
    occ = _route_cells(m, [[(1, 1), (4, 1)]])
    for x in range(1, 5):  # segment cells
        assert occ[1, x]
    assert occ[0, 2]  # one-cell dilation
    assert occ[2, 2]
    assert occ[1, 0]
    assert occ[1, 5]
    assert not occ[3, 2]  # beyond the margin stays clear
    assert not occ[1, 6]


def test_route_label_bolds_only_the_winning_number():
    assert route_label("A*", "", 450.08, 60.174) == "A*  450.1  60 ms"
    # only the winning number is wrapped in mathtext; name and unit stay regular
    cost = route_label("Theta* (lazy)", "", 441.47, 1026.3, bold_cost=True)
    assert cost == "Theta* (lazy)  $\\mathbf{441.5}$  1026 ms"
    time = route_label("A*", "", 450.08, 60.174, bold_time=True)
    assert time == "A*  450.1  $\\mathbf{60}$ ms"


def test_display_ties_bolds_all_equal_shown_values():
    # only the true best is bold when values differ at display precision
    assert display_ties([450.08, 450.12, 441.47], ".1f") == [False, False, True]
    # 0.9 / 1.2 / 0.8 all show "1" -> all tie for best
    assert display_ties([0.9, 1.2, 0.8], ".0f") == [True, True, True]
    # numeric min, not lexicographic ("10.0" < "9.5" as strings)
    assert display_ties([10.0, 9.5], ".1f") == [False, True]


def test_annotate_multi_search_renders_mathtext_label(tmp_path: Path) -> None:
    m = MapModel("t", 5, 1, 16, 12, np.ones((1, 5), dtype=bool))
    base = render_map(m)
    out = tmp_path / "bold.png"
    annotate_multi_search(
        m,
        base,
        (0, 0),
        [
            ([(0, 0), (4, 0)], "#d62728", "-", route_label("A*", "", 4.0, 1.0, bold_time=True)),
            ([(0, 0), (4, 0)], "#1f77b4", "--", "BFS  4.0  2 ms"),
        ],
        out,
        title="t (conn 4)",
    )
    assert out.is_file()
    assert out.stat().st_size > 0


def _count_color(img: np.ndarray, rgb: tuple[int, int, int]) -> int:
    dist = np.abs(img[:, :, :3].astype(int) - np.array(rgb)).max(axis=2)
    return int((dist < 40).sum())


def test_annotate_multi_search_offsets_coincident_routes(tmp_path: Path) -> None:
    m = MapModel("t", 8, 1, 16, 12, np.ones((1, 8), dtype=bool))
    base = render_map(m)
    path = [(0, 0), (7, 0)]
    one = tmp_path / "one.png"
    two = tmp_path / "two.png"
    annotate_multi_search(m, base, (0, 0), [(path, "#d62728", "-", "a")], one)
    annotate_multi_search(
        m, base, (0, 0), [(path, "#d62728", "-", "a"), (path, "#1f77b4", "--", "b")], two
    )
    red = (214, 39, 40)  # #d62728
    blue = (31, 119, 180)  # #1f77b4
    a = np.asarray(Image.open(one))
    b = np.asarray(Image.open(two))
    assert _count_color(a, blue) == 0  # single-route render has no blue at all
    # every route gets its own lane: red stays visible beside the identical
    # blue route (without the offset, the later-drawn blue would cover it)
    assert _count_color(b, red) > 100
    assert _count_color(b, blue) > 100


def test_annotate_multi_search_crossings_keep_both_routes_visible(tmp_path: Path) -> None:
    m = MapModel("t", 9, 9, 16, 12, np.ones((9, 9), dtype=bool))
    base = render_map(m)
    out = tmp_path / "cross.png"
    annotate_multi_search(
        m,
        base,
        (0, 4),
        [
            ([(0, 4), (8, 4)], "#d62728", "-", "a"),  # horizontal
            ([(4, 0), (4, 8)], "#1f77b4", "--", "b"),  # vertical, crosses the first
        ],
        out,
    )
    img = np.asarray(Image.open(out))
    # both routes stay visible across the crossing — halos are drawn before all
    # colored lines, so one route's halo cannot erase another route's line
    assert _count_color(img, (214, 39, 40)) > 100
    assert _count_color(img, (31, 119, 180)) > 100


def test_multipath_cli_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0001/map.json",
            "--start",
            "0,0",
            "--goal",
            "4,0",
            "--algorithms",
            "astar,bfs",
            "--out",
            "m1",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "m1" / "routes.json").read_text(encoding="utf-8"))
    assert doc["algorithms"] == ["astar", "bfs"]
    assert [tuple(r["goal"]) for r in doc["routes"]] == [(4, 0), (4, 0)]
    assert all(r["success"] for r in doc["routes"])
    # straight row: the reported geometric length is 4.0 for every entry
    assert all(r["path_length"] == pytest.approx(4.0) for r in doc["routes"])
    assert (tmp_path / "runs" / "m1" / "annotated.png").is_file()


def test_multipath_cli_bfs_length_is_geometric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = tmp_path / "maps"
    _write_area(maps, "TT0003", 3, 3)  # open square, diagonals available
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0003/map.json",
            "--start",
            "0,0",
            "--goal",
            "2,2",
            "--algorithms",
            "bfs",
            "--connectivity",
            "8",
            "--out",
            "m6",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "m6" / "routes.json").read_text(encoding="utf-8"))
    r = doc["routes"][0]
    # BFS counts its two diagonal steps as cost 2, but the reported length is
    # the geometric one (2 * sqrt(2)) — comparable with the other entries
    assert r["path_cost"] == 2.0
    assert r["path_length"] == pytest.approx(2.0 * math.sqrt(2.0))


def test_multipath_cli_fanout_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0001/map.json",
            "--start",
            "0,0",
            "--goal",
            "2,0",
            "--goal",
            "4,0",
            "--out",
            "m2",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "m2" / "routes.json").read_text(encoding="utf-8"))
    # default list: lazy Theta*, A*, Dijkstra, BFS — one route per (algorithm, goal)
    assert doc["algorithms"] == ["thetastar-lazy", "astar", "dijkstra", "bfs"]
    assert len(doc["routes"]) == 8
    goals = {tuple(r["goal"]) for r in doc["routes"]}
    assert goals == {(2, 0), (4, 0)}
    assert all(r["success"] for r in doc["routes"])


def test_multipath_cli_no_path_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0002/map.json",
            "--start",
            "0,0",
            "--goal",
            "5,0",
            "--algorithms",
            "astar",
            "--out",
            "m4",
        ]
    )
    assert rc == 2
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "m4" / "routes.json").read_text(encoding="utf-8"))
    assert doc["routes"][0]["success"] is False
    # no route at all: routes.json only, no image to draw
    assert not (tmp_path / "runs" / "m4" / "annotated.png").exists()


def test_multipath_cli_blocker_forces_detour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_fixture(tmp_path)
    _write_area(tmp_path / "maps", "TT0003", 5, 3)  # open 5x3 grid
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0003/map.json",
            "--start",
            "0,1",
            "--goal",
            "4,1",
            "--algorithms",
            "astar",
            "--blocker",
            "2,1",
            "--out",
            "m5",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "m5" / "routes.json").read_text(encoding="utf-8"))
    route = doc["routes"][0]
    assert route["success"] is True
    path = [tuple(c) for c in route["path"]]
    assert (2, 1) not in path  # the route goes around the blocker
    assert doc["blockers"] == [{"id": "b1", "cells": [[2, 1]]}]
    assert (tmp_path / "runs" / "m5" / "annotated.png").is_file()


def test_multipath_cli_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")

    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0001/map.json",
            "--goal",
            "2,0",
            "--goal",
            "4,0",
            "--out",
            "m3",
        ]
    )
    assert rc == 1
    assert "require an explicit --start" in capsys.readouterr().err

    rc = gp_main.main(
        [
            "multipath",
            "--map",
            "maps/TT0001/map.json",
            "--start",
            "0,0",
            "--goal",
            "4,0",
            "--algorithms",
            "foo",
            "--out",
            "m5",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "unknown algorithm" in err
    assert "thetastar-lazy" in err
