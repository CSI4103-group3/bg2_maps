import io

import numpy as np
from PIL import Image

from bg2maps.searchmap import (
    SEARCH_MAP_INFO,
    expected_search_dims,
    load_search_values,
    px_to_cell,
    walkable_mask,
)


def make_bmp(values: np.ndarray) -> bytes:
    img = Image.fromarray(values.astype(np.uint8), mode="P")
    # An explicit palette keeps the index values intact through the BMP round-trip.
    img.putpalette([c for v in range(256) for c in (v, v, v)])
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


def test_roundtrip_and_walkable():
    values = np.array([[0, 1, 7, 10], [14, 15, 12, 8]], dtype=np.uint8)
    loaded = load_search_values(make_bmp(values))
    assert (loaded == values).all()
    walk = walkable_mask(loaded)
    assert walk.tolist() == [[False, True, True, False], [True, True, False, False]]


def test_expected_dims():
    assert expected_search_dims(1024, 768) == (64, 64)
    assert expected_search_dims(1280, 960) == (80, 80)
    assert expected_search_dims(3456, 2688) == (216, 224)


def test_value_table_matches_bg2_flags():
    walkable = [v.walkable for v in SEARCH_MAP_INFO]
    assert walkable == [
        False, True, True, True, True, True, True, True,
        False, True, False, True, False, False, True, True,
    ]


def test_px_cell_mapping():
    assert px_to_cell(1023, 767) == (63, 63)
    assert px_to_cell(16, 12) == (1, 1)
    assert px_to_cell(0, 0) == (0, 0)
