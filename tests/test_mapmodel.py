from pathlib import Path

import numpy as np
import pytest

from gridpath.mapmodel import MapModel


def test_json_roundtrip(tmp_path: Path):
    walkable = np.array([[True, False, True], [True, True, False]])
    weights = np.array([[1.0, 2.0, 1.0], [1.5, 1.0, 3.0]])
    m = MapModel("t", 3, 2, 16, 12, walkable, weights, source={"a": 1}, notes=["n"])
    p = tmp_path / "m.json"
    m.to_json(p)
    m2 = MapModel.from_json(p)
    assert (m2.walkable == walkable).all()
    assert (m2.weights == weights).all()
    assert m2.cell_size_x == 16
    assert m2.cell_size_y == 12
    assert m2.source == {"a": 1}
    assert m2.notes == ["n"]
    assert m2.map_size_px == (48, 24)


def test_no_weights_roundtrip(tmp_path: Path):
    m = MapModel("t", 2, 2, 16, 12, np.ones((2, 2), dtype=bool))
    p = tmp_path / "m.json"
    m.to_json(p)
    m2 = MapModel.from_json(p)
    assert m2.weights is None
    assert m2.cost_into(0, 0) == 1.0


def test_bad_format_rejected(tmp_path: Path):
    p = tmp_path / "bad.json"
    _ = p.write_text('{"format": "other", "version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"not a gridpath\.map"):
        _ = MapModel.from_json(p)


def test_shape_mismatch_rejected():
    # width=3, height=2 expects walkable shape (height, width) = (2, 3)
    with pytest.raises(ValueError, match="walkable shape"):
        _ = MapModel("t", 3, 2, 16, 12, np.ones((3, 2), dtype=bool))
