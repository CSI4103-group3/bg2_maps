"""CLI-level tests for gridpath: auto end-points, snapping, runs/ layout, walkable."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gridpath.__main__ as gp_main
from gridpath.mapmodel import MapModel


def _write_map(tmp_path: Path) -> None:
    m = MapModel("t", 5, 1, 16, 12, np.ones((1, 5), dtype=bool))
    _ = m.to_json(tmp_path / "map.json")


def test_pathfind_auto_endpoints_and_runs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    # RUNS_DIR is resolved from config at import time; keep the test hermetic
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    rc = gp_main.main(["pathfind", "--map", "map.json", "--out", "t1"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["success"] is True
    assert {tuple(doc["start"]), tuple(doc["goal"])} == {(4, 0), (0, 0)}
    run_dir = tmp_path / "runs" / "t1"
    assert (run_dir / "route.json").is_file()
    assert (run_dir / "annotated.png").is_file()
    route = json.loads((run_dir / "route.json").read_text(encoding="utf-8"))
    assert route["map"] == "map.json"


def test_pathfind_uses_sibling_background_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)  # 5x1 cells at 16x12 px = an 80x12 image
    Image.new("RGB", (80, 12), (255, 0, 0)).save(tmp_path / "background.png")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    assert gp_main.main(["pathfind", "--map", "map.json", "--out", "bg_auto"]) == 0
    _ = capsys.readouterr()
    argv = ["pathfind", "--map", "map.json", "--background", "background.png", "--out", "bg_explicit"]
    assert gp_main.main(argv) == 0
    _ = capsys.readouterr()
    auto = np.asarray(Image.open(tmp_path / "runs" / "bg_auto" / "annotated.png").convert("RGB"))
    explicit = np.asarray(
        Image.open(tmp_path / "runs" / "bg_explicit" / "annotated.png").convert("RGB")
    )
    assert auto.shape == explicit.shape
    assert np.array_equal(auto, explicit)


def test_pathfind_heuristic_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = gp_main.main(
        ["pathfind", "--map", "map.json", "--heuristic", "euclidean", "--inflation", "1.5"]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["success"] is True


def test_pathfind_snaps_blocked_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    walkable = np.ones((1, 5), dtype=bool)
    walkable[0, 0] = False
    m = MapModel("t", 5, 1, 16, 12, walkable)
    _ = m.to_json(tmp_path / "map.json")
    monkeypatch.chdir(tmp_path)
    rc = gp_main.main(["pathfind", "--map", "map.json", "--start", "0,0", "--goal", "4,0"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["success"] is True
    assert tuple(doc["start"]) == (1, 0)
    assert any("not walkable" in n for n in doc["notes"])


def test_pathfind_auto_goal_picks_furthest_from_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = gp_main.main(["pathfind", "--map", "map.json", "--start", "0,0"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert tuple(doc["goal"]) == (4, 0)


def test_walkable_prints_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = gp_main.main(["walkable", "--map", "map.json"])
    assert rc == 0
    out, err = capsys.readouterr()
    doc = json.loads(out)
    assert doc["total"] == 5
    assert doc["cells"] == [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]
    assert "5 walkable cells" in err


def test_walkable_out_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = gp_main.main(["walkable", "--map", "map.json", "--out", "cells.json"])
    assert rc == 0
    doc = json.loads((tmp_path / "cells.json").read_text(encoding="utf-8"))
    assert doc["total"] == 5
    assert capsys.readouterr().out == ""


# -- overwrite protection (--out safety) ---------------------------------------


def test_pathfind_refuses_existing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    assert gp_main.main(["pathfind", "--map", "map.json", "--out", "t1"]) == 0
    capsys.readouterr()
    rc = gp_main.main(["pathfind", "--map", "map.json", "--out", "t1"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "already exists" in err
    # --force overwrites the run
    assert gp_main.main(["pathfind", "--map", "map.json", "--out", "t1", "--force"]) == 0
    assert (tmp_path / "runs" / "t1" / "route.json").is_file()


def test_benchmark_refuses_existing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    pairs = {"pairs": [{"id": "a", "start": [0, 0], "goal": [4, 0]}]}
    _ = (tmp_path / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "RUNS_DIR", tmp_path / "runs")
    assert gp_main.main(["benchmark", "--map", "map.json", "--pairs", "pairs.json", "--out", "b1"]) == 0
    capsys.readouterr()
    rc = gp_main.main(["benchmark", "--map", "map.json", "--pairs", "pairs.json", "--out", "b1"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "already exists" in err
    assert (
        gp_main.main(
            ["benchmark", "--map", "map.json", "--pairs", "pairs.json", "--out", "b1", "--force"]
        )
        == 0
    )
    assert (tmp_path / "runs" / "b1" / "results.json").is_file()


def test_walkable_refuses_existing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_map(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert gp_main.main(["walkable", "--map", "map.json", "--out", "cells.json"]) == 0
    rc = gp_main.main(["walkable", "--map", "map.json", "--out", "cells.json"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "already exists" in err
    assert gp_main.main(["walkable", "--map", "map.json", "--out", "cells.json", "--force"]) == 0


def test_pairs_refuses_existing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maps = tmp_path / "maps"
    area = maps / "AR0001"
    area.mkdir(parents=True)
    _ = (maps / "corpus.json").write_text(
        json.dumps({"areas": {"AR0001": {"diameter": 4.0}}}), encoding="utf-8"
    )
    cells = [[x, 0] for x in range(5)]
    _ = (area / "walkable.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp_main, "MAPS_DIR", maps)
    argv = ["pairs", "--area", "AR0001", "--per-bucket", "1", "--seed", "1", "--out", "p.json"]
    assert gp_main.main(argv) == 0
    rc = gp_main.main(argv)
    err = capsys.readouterr().err
    assert rc == 1
    assert "already exists" in err
    assert gp_main.main([*argv, "--force"]) == 0
    assert (tmp_path / "p.json").is_file()
