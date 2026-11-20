"""Tests for the interactive viewer: JSON API functions and the HTTP layer."""

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from gridpath.mapmodel import MapModel
from gridpath.viewer import (
    ViewerState,
    api_area,
    api_areas,
    api_autopick,
    api_save,
    api_search,
    create_server,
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
    img = Image.new("RGB", (w * 16, h * 12), (30, 60, 90))
    img.save(d / "background.png")


def _write_corpus(maps: Path) -> None:
    corpus = {
        "_source": "test",
        "areas": {
            "TT0001": {
                "name": "Open Row",
                "grid": [5, 1],
                "walkable": 5,
                "walkable_pct": 100.0,
                "components_4": 1,
                "components_8": 1,
                "diameter": 4.0,
                "size": "small",
                "tags": ["test"],
                "unsure_tags": False,
            },
            "TT0003": {
                "name": "Corridor",
                "grid": [5, 3],
                "walkable": 15,
                "walkable_pct": 100.0,
                "components_4": 1,
                "components_8": 1,
                "diameter": 6.4,
                "size": "small",
                "tags": ["test"],
                "unsure_tags": False,
            },
        },
    }
    _ = (maps / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")


@pytest.fixture
def state(tmp_path: Path) -> ViewerState:
    maps = tmp_path / "maps"
    _write_area(maps, "TT0001", 5, 1)
    _write_area(maps, "TT0003", 5, 3)
    _write_corpus(maps)
    return ViewerState(maps, tmp_path / "runs")


# -- API functions -----------------------------------------------------------


def test_api_areas_lists_corpus_sorted(state: ViewerState) -> None:
    doc = api_areas(state)
    areas = doc["areas"]
    assert [a["code"] for a in areas] == ["TT0001", "TT0003"]
    first = areas[0]
    assert first["name"] == "Open Row"
    assert first["grid"] == [5, 1]
    assert first["size"] == "small"
    assert first["tags"] == ["test"]


def test_api_area_returns_map_doc_and_meta(state: ViewerState) -> None:
    doc = api_area(state, "TT0003")
    assert doc["code"] == "TT0003"
    mapdoc = doc["map"]
    assert mapdoc["width"] == 5
    assert mapdoc["height"] == 3
    assert len(mapdoc["walkable_rows"]) == 3
    assert all(len(row) == 5 for row in mapdoc["walkable_rows"])
    assert doc["meta"]["name"] == "Corridor"


def test_api_area_rejects_bad_codes(state: ViewerState) -> None:
    with pytest.raises(ValueError, match="unknown area code"):
        api_area(state, "../etc")
    with pytest.raises(FileNotFoundError):
        api_area(state, "ZZ9999")


def test_api_search_open_row(state: ViewerState) -> None:
    doc = api_search(
        state,
        {
            "code": "TT0001",
            "start": [0, 0],
            "goal": [4, 0],
            "algorithms": ["astar", "bfs"],
            "connectivity": 4,
        },
    )
    assert doc["start"] == [0, 0]
    assert doc["goal"] == [4, 0]
    routes = doc["routes"]
    assert [r["algorithm"] for r in routes] == ["astar", "bfs"]
    for r in routes:
        assert r["success"] is True
        assert r["path_length"] == pytest.approx(4.0)
        assert r["path"][0] == [0, 0]
        assert r["path"][-1] == [4, 0]


def test_api_search_auto_endpoints(state: ViewerState) -> None:
    doc = api_search(state, {"code": "TT0001", "algorithms": ["astar"], "connectivity": 4})
    assert sorted([doc["start"], doc["goal"]]) == [[0, 0], [4, 0]]
    assert doc["notes"]


def test_api_search_unknown_algorithm_rejected(state: ViewerState) -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        api_search(
            state, {"code": "TT0001", "start": [0, 0], "goal": [4, 0], "algorithms": ["foo"]}
        )


def test_api_search_blocker_forces_detour(state: ViewerState) -> None:
    doc = api_search(
        state,
        {
            "code": "TT0003",
            "start": [0, 1],
            "goal": [4, 1],
            "algorithms": ["astar"],
            "connectivity": 8,
            "blockers": [[2, 1]],
        },
    )
    r = doc["routes"][0]
    assert r["success"] is True
    assert r["path_length"] > 4.0  # the straight line is 4; the detour must be longer
    assert [2, 1] not in r["path"]
    assert doc["blockers"] == [[2, 1]]


def test_api_search_blocker_on_goal_fails(state: ViewerState) -> None:
    doc = api_search(
        state,
        {
            "code": "TT0003",
            "start": [0, 1],
            "goal": [4, 1],
            "algorithms": ["astar"],
            "connectivity": 4,
            "blockers": [[4, 1]],
        },
    )
    r = doc["routes"][0]
    assert r["success"] is False
    assert "not walkable" in (r["error"] or "")


def test_api_search_expansion_log(state: ViewerState) -> None:
    doc = api_search(
        state,
        {
            "code": "TT0001",
            "start": [0, 0],
            "goal": [4, 0],
            "algorithms": ["astar"],
            "connectivity": 4,
            "expansion": True,
        },
    )
    r = doc["routes"][0]
    assert r["success"] is True
    assert len(r["expansion"]) == r["nodes_expanded"]
    assert r["expansion"][0] == [0, 0]
    assert r["expansion"][-1] == [4, 0]
    # Without the flag the response stays light (no expansion log).
    doc = api_search(
        state, {"code": "TT0001", "start": [0, 0], "goal": [4, 0], "algorithms": ["astar"]}
    )
    assert "expansion" not in doc["routes"][0]


def test_api_autopick_fills_missing_endpoint(state: ViewerState) -> None:
    doc = api_autopick(state, {"code": "TT0001", "goal": [4, 0], "connectivity": 4})
    assert doc["start"] == [0, 0]
    assert doc["goal"] == [4, 0]


def test_api_save_writes_run_like_multipath(state: ViewerState) -> None:
    search = api_search(
        state,
        {
            "code": "TT0003",
            "start": [0, 1],
            "goal": [4, 1],
            "algorithms": ["astar", "bfs"],
            "connectivity": 8,
            "blockers": [[2, 1]],
        },
    )
    out = api_save(state, {"title": "web1", "doc": search})
    run_dir = Path(out["saved"])
    assert (run_dir / "routes.json").is_file()
    assert (run_dir / "annotated.png").is_file()
    saved = json.loads((run_dir / "routes.json").read_text(encoding="utf-8"))
    assert saved == search


def test_api_save_refuses_overwrite_without_force(state: ViewerState) -> None:
    search = api_search(
        state, {"code": "TT0001", "start": [0, 0], "goal": [4, 0], "algorithms": ["astar"]}
    )
    _ = api_save(state, {"title": "web2", "doc": search})
    with pytest.raises(FileExistsError, match="already exists"):
        api_save(state, {"title": "web2", "doc": search})
    out = api_save(state, {"title": "web2", "force": True, "doc": search})
    assert Path(out["saved"]).is_dir()


def test_api_save_rejects_bad_title(state: ViewerState) -> None:
    with pytest.raises(ValueError, match="invalid run title"):
        api_save(state, {"title": "../evil", "doc": {}})


# -- HTTP layer ---------------------------------------------------------------


@pytest.fixture
def server_url(state: ViewerState):
    srv = create_server(state, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post_json(url: str, body: dict[str, object]) -> tuple[int, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_serves_app_and_api(server_url: str) -> None:
    status, body = _get(f"{server_url}/")
    assert status == 200
    assert b"gridpath viewer" in body
    status, body = _get(f"{server_url}/app.js")
    assert status == 200
    status, body = _get(f"{server_url}/api/areas")
    assert status == 200
    doc = json.loads(body)
    assert {a["code"] for a in doc["areas"]} == {"TT0001", "TT0003"}


def test_http_search_over_socket(server_url: str) -> None:
    status, doc = _post_json(
        f"{server_url}/api/search",
        {
            "code": "TT0001",
            "start": [0, 0],
            "goal": [4, 0],
            "algorithms": ["astar"],
            "connectivity": 4,
        },
    )
    assert status == 200
    assert doc["routes"][0]["success"] is True


def test_http_bad_requests(server_url: str) -> None:
    status, _ = _get(f"{server_url}/api/area/../etc")  # traversal attempt
    assert status in (400, 404)
    status, doc = _post_json(
        f"{server_url}/api/search", {"code": "TT0001", "start": [0, 0], "goal": [4, 0], "algorithms": []}
    )
    assert status == 400
    assert "error" in doc


def test_http_media_and_thumbs(server_url: str) -> None:
    status, body = _get(f"{server_url}/media/TT0001/background.png")
    assert status == 200
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    status, body = _get(f"{server_url}/media/TT0001/thumb.png?w=64")
    assert status == 200
    img = Image.open(io.BytesIO(body))
    assert img.width == 64
    status, _ = _get(f"{server_url}/media/ZZ9999/background.png")
    assert status == 404


def test_http_theme_audio(server_url: str) -> None:
    theme = Path(__file__).resolve().parents[1] / "media" / "audio" / "shadows_of_amn_theme.mp3"
    assert theme.is_file(), "theme file moved? update THEME_FILE in gridpath/viewer.py"
    status, body = _get(f"{server_url}/theme.mp3")
    assert status == 200
    assert body[:3] == b"ID3"
    assert body == theme.read_bytes()


def test_http_range_requests(server_url: str) -> None:
    # The browser seeks audio with Range requests; without a 206 path every
    # seek restarts the track from byte 0.
    theme = Path(__file__).resolve().parents[1] / "media" / "audio" / "shadows_of_amn_theme.mp3"
    assert theme.is_file()
    full = theme.read_bytes()
    req = urllib.request.Request(f"{server_url}/theme.mp3", headers={"Range": "bytes=100-199"})
    with urllib.request.urlopen(req) as res:
        assert res.status == 206
        assert res.headers["Content-Range"] == f"bytes 100-199/{len(full)}"
        body = res.read()
    assert body == full[100:200]
    req = urllib.request.Request(f"{server_url}/theme.mp3", headers={"Range": "bytes=100-"})
    with urllib.request.urlopen(req) as res:
        assert res.status == 206
        body = res.read()
    assert body == full[100:]
