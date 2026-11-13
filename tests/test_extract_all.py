import json
from pathlib import Path

from bg2maps.area import extract_all
from bg2maps.store import ResourceStore
from gridpath.mapmodel import MapModel
from tests.helpers import make_extractable_install


def test_extract_all_continues_on_failure(tmp_path: Path):
    install = make_extractable_install(tmp_path)
    store = ResourceStore(install)
    out = tmp_path / "maps"

    logged: list[tuple[str, bool]] = []
    summary = extract_all(
        store, out, with_background=False, log=lambda i, n, name, ok: logged.append((name, ok))
    )

    assert summary["areas_total"] == 2
    assert summary["extracted"] == 1
    assert summary["failed"] == 1
    assert summary["ok"][0]["area"] == "AR0022"
    assert [f["area"] for f in summary["failures"]] == ["OH8000"]
    assert logged == [("AR0022", True), ("OH8000", False)]

    m = MapModel.from_json(out / "AR0022" / "map.json")
    assert (m.width, m.height) == (16, 16)
    assert not m.walkable[0, 0]
    assert bool(m.walkable[1, 1])

    wj = json.loads((out / "AR0022" / "walkable.json").read_text(encoding="utf-8"))
    assert wj["area"] == "AR0022"
    assert wj["total"] == int(m.walkable.sum())
    assert wj["cells"] == [[x, y] for y in range(16) for x in range(16) if m.walkable[y, x]]


def test_extract_all_prefix_filter(tmp_path: Path):
    install = make_extractable_install(tmp_path)
    store = ResourceStore(install)
    summary = extract_all(store, tmp_path / "maps", prefix="oh", with_background=False)
    assert summary["areas_total"] == 1
    assert summary["extracted"] == 0
    assert [f["area"] for f in summary["failures"]] == ["OH8000"]
