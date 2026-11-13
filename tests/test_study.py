"""Tests for gridpath.study: arena selection, study runner, and the CLI."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import gridpath.__main__ as gp_main
from gridpath.algorithms import KNOWN_ALGORITHMS
from gridpath.mapmodel import MapModel
from gridpath.study import select_arenas, validate_entries

FAKE_CORPUS: dict[str, dict] = {
    "AA0001": {"name": "Small Open", "size": "small", "tags": ["indoor"], "diameter": 4.0},
    "AA0002": {"name": "Big City", "size": "large", "tags": ["city", "outdoor"], "diameter": 10.0},
    "AA0003": {"name": "Forest Cut", "size": "medium", "tags": ["outdoor", "cutscene"], "diameter": 8.0},
    "AA0004": {"name": "Dungeon", "size": "small", "tags": ["indoor", "dungeon"], "diameter": 6.0},
}


def _big_corpus() -> dict[str, dict]:
    sizes = ("small", "medium", "large")
    return {
        f"BB{i:04d}": {"name": f"b{i}", "size": sizes[i % 3], "tags": [], "diameter": 10.0} for i in range(30)
    }


# -- entry validation ----------------------------------------------------------


def test_validate_entries():
    for name in KNOWN_ALGORITHMS:
        validate_entries([name])  # every known entry is accepted
    with pytest.raises(ValueError, match="unknown study entry"):
        validate_entries(["foo"])
    with pytest.raises(ValueError, match=r"bfs\+smoothing"):
        validate_entries(["bfs+smoothing"])


# -- arena selection -----------------------------------------------------------


def test_select_areas_filter_and_unknown():
    assert select_arenas(FAKE_CORPUS, areas=["AA0002", "AA0001"]) == ["AA0001", "AA0002"]
    with pytest.raises(ValueError, match="unknown area code"):
        _ = select_arenas(FAKE_CORPUS, areas=["ZZ9999"])


def test_select_tags_and_exclude():
    assert select_arenas(FAKE_CORPUS, tags=["city"]) == ["AA0002"]
    # any-of semantics
    assert select_arenas(FAKE_CORPUS, tags=["indoor", "city"]) == ["AA0001", "AA0002", "AA0004"]
    assert select_arenas(FAKE_CORPUS, exclude_tags=["cutscene"]) == ["AA0001", "AA0002", "AA0004"]
    # filters combine by intersection
    assert select_arenas(FAKE_CORPUS, tags=["outdoor"], exclude_tags=["cutscene"]) == ["AA0002"]


def test_select_random_stratified():
    corpus = _big_corpus()
    a = select_arenas(corpus, random_n=9, seed=4)
    b = select_arenas(corpus, random_n=9, seed=4)
    assert a == b  # deterministic per seed
    assert len(a) == 9
    counts = Counter(corpus[c]["size"] for c in a)
    assert set(counts) == {"small", "medium", "large"}  # every class represented
    assert max(counts.values()) - min(counts.values()) <= 1  # even quota


def test_select_random_larger_than_available():
    assert select_arenas(FAKE_CORPUS, random_n=50, seed=0) == sorted(FAKE_CORPUS)


def test_select_random_applies_after_filters():
    # sampling happens on the filtered set: 3 size classes, quota of 2 -> one each
    # from the first two sorted classes (large, medium)
    picked = select_arenas(FAKE_CORPUS, areas=["AA0001", "AA0002", "AA0003"], random_n=2, seed=1)
    assert picked == ["AA0002", "AA0003"]
    with pytest.raises(ValueError, match="random_n must be >= 1"):
        _ = select_arenas(FAKE_CORPUS, random_n=0)


# -- CLI end-to-end ------------------------------------------------------------


def _write_area(maps: Path, code: str, w: int, h: int, blocked: set[tuple[int, int]]) -> None:
    walkable = np.ones((h, w), dtype=bool)
    for x, y in blocked:
        walkable[y, x] = False
    m = MapModel(code, w, h, 16, 12, walkable)
    d = maps / code
    d.mkdir(parents=True)
    _ = m.to_json(d / "map.json")


def _write_study_fixture(tmp_path: Path) -> None:
    """TT0001 is an open row (all pairs reachable); TT0002 has two isolated cells."""
    maps = tmp_path / "maps"
    _write_area(maps, "TT0001", 5, 1, set())
    _write_area(maps, "TT0002", 6, 1, {(x, 0) for x in range(1, 5)})
    corpus = {
        "areas": {
            "TT0001": {"name": "open row", "size": "small", "tags": ["indoor"], "diameter": 4.0},
            "TT0002": {"name": "split row", "size": "small", "tags": ["cutscene"], "diameter": 5.0},
        }
    }
    _ = (maps / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")


def test_study_cli_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_study_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        ["study", "--areas", "TT0001,TT0002", "--per-bucket", "1", "--trials", "1", "--out", "s1"]
    )
    assert rc == 0
    doc = json.loads((tmp_path / "runs" / "s1" / "results.json").read_text(encoding="utf-8"))
    assert doc["format"] == "gridpath.study"
    assert [a["code"] for a in doc["arenas"]] == ["TT0001", "TT0002"]
    rows = doc["results"]
    ok_rows = [r for r in rows if r["area"] == "TT0001"]
    bad_rows = [r for r in rows if r["area"] == "TT0002"]
    # 3 bucket pairs x 5 entries x 2 connectivities per arena
    assert len(ok_rows) == 3 * 5 * 2
    assert len(bad_rows) == 3 * 5 * 2
    assert all(r["success"] for r in ok_rows)
    assert all(not r["success"] and r["error"] for r in bad_rows)
    assert doc["summary"]["pair_status"] == {"ok": 3, "mixed": 0, "no_path": 3}
    # on an open row lazy Theta* is a single straight segment; smoothing cannot beat it
    th = next(r for r in ok_rows if r["entry"] == "thetastar-lazy" and r["connectivity"] == 8)
    assert len(th["path"]) == 2
    ast = next(r for r in ok_rows if r["entry"] == "astar" and r["pair"] == th["pair"])
    sm = next(
        r for r in ok_rows if r["entry"] == "astar+smoothing" and r["pair"] == th["pair"]
    )
    assert sm["path_cost"] <= ast["path_cost"]
    # the summary table renders on stdout
    out = capsys.readouterr().out
    assert "thetastar" in out
    assert "astar+smoothing" in out


def test_study_cli_trials_stddev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_study_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "study",
            "--areas",
            "TT0001",
            "--per-bucket",
            "1",
            "--trials",
            "3",
            "--algorithms",
            "astar,thetastar",
            "--out",
            "s2",
        ]
    )
    assert rc == 0
    doc = json.loads((tmp_path / "runs" / "s2" / "results.json").read_text(encoding="utf-8"))
    rows = doc["results"]
    assert all(r["trials"] == 3 for r in rows)
    # deterministic searches: node counts identical across trials
    assert all(r["nodes_expanded_stddev"] == 0.0 for r in rows)
    assert all(r["wall_time_s_stddev"] >= 0.0 for r in rows)
    capsys.readouterr()


def test_study_cli_heuristic_flags_in_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_study_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(
        [
            "study",
            "--areas",
            "TT0001",
            "--per-bucket",
            "1",
            "--trials",
            "1",
            "--heuristic",
            "euclidean",
            "--inflation",
            "2.0",
            "--out",
            "s6",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    doc = json.loads((tmp_path / "runs" / "s6" / "results.json").read_text(encoding="utf-8"))
    assert doc["config"]["heuristic"] == "euclidean"
    assert doc["config"]["inflation"] == 2.0


def test_study_cli_scope_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_study_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")

    rc = gp_main.main(["study", "--out", "x1"])
    assert rc == 1
    assert "choose a scope" in capsys.readouterr().err

    rc = gp_main.main(["study", "--all", "--areas", "TT0001", "--out", "x2"])
    assert rc == 1
    assert "cannot be combined" in capsys.readouterr().err

    rc = gp_main.main(["study", "--tags", "nosuchtag", "--out", "x3"])
    assert rc == 1
    assert "matched no arenas" in capsys.readouterr().err

    rc = gp_main.main(
        [
            "study",
            "--areas",
            "TT0001",
            "--algorithms",
            "foo",
            "--per-bucket",
            "1",
            "--trials",
            "1",
            "--out",
            "x4",
        ]
    )
    assert rc == 1
    assert "unknown study entry" in capsys.readouterr().err

    # tag scope works: only TT0001 has "indoor"
    rc = gp_main.main(
        ["study", "--tags", "indoor", "--per-bucket", "1", "--trials", "1", "--out", "x5"]
    )
    assert rc == 0
    doc = json.loads((tmp_path / "runs" / "x5" / "results.json").read_text(encoding="utf-8"))
    assert [a["code"] for a in doc["arenas"]] == ["TT0001"]


def test_study_cli_refuses_existing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_study_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", tmp_path / "maps")
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    argv = ["study", "--areas", "TT0001", "--per-bucket", "1", "--trials", "1", "--out", "s3"]
    assert gp_main.main(argv) == 0
    rc = gp_main.main(argv)
    err = capsys.readouterr().err
    assert rc == 1
    assert "already exists" in err
    assert gp_main.main([*argv, "--force"]) == 0
