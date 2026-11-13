"""Search map (``<AREA>SR.BMP``) handling — the game's own coarse walkability data.

The search map is a 4-bit indexed BMP; each pixel's palette index is a search
value (0-15) with fixed semantics (see :data:`SEARCH_MAP_INFO`, the BG2 column
of NearInfinity's ViewerConstants.SEARCH_MAP_INFO). It is what the engine
itself uses for path blocking, so it is the authoritative walkability source
for this tool.

Coordinate model (verified on multiple areas): the search map is
``round(map_width_px / 16) x round(map_height_px / 12)`` cells, i.e. one cell
covers 16x12 original pixels (integer rounding at the edges).
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .errors import FormatError

CELL_PX_X = 16
CELL_PX_Y = 12


@dataclass(frozen=True)
class SearchMapValue:
    index: int
    name_bg2: str
    walkable: bool
    see_through: bool


SEARCH_MAP_INFO: tuple[SearchMapValue, ...] = (
    SearchMapValue(0, "Obstacle", False, False),
    SearchMapValue(1, "Dirt", True, True),
    SearchMapValue(2, "Metal", True, True),
    SearchMapValue(3, "Wood", True, True),
    SearchMapValue(4, "Stone (echo)", True, True),
    SearchMapValue(5, "Carpet", True, True),
    SearchMapValue(6, "Water", True, True),
    SearchMapValue(7, "Stone", True, True),
    SearchMapValue(8, "Obstacle", False, True),
    SearchMapValue(9, "Wood", True, True),
    SearchMapValue(10, "Wall", False, False),
    SearchMapValue(11, "Water", True, True),
    SearchMapValue(12, "Water (blocked)", False, True),
    SearchMapValue(13, "Roof/Wall", False, False),
    SearchMapValue(14, "Worldmap Exit", True, True),
    SearchMapValue(15, "Grass", True, True),
)


def load_search_values(bmp_bytes: bytes) -> np.ndarray:
    """Decode an SR.BMP into a uint8 array of search values (0-15)."""
    img = Image.open(io.BytesIO(bmp_bytes))
    values = np.array(img.convert("P"), dtype=np.uint8)
    if values.size and values.max() > 15:
        raise FormatError(f"search map contains values > 15 (max {values.max()}); not a 4-bit SR map")
    return values


def walkable_mask(values: np.ndarray) -> np.ndarray:
    """Boolean mask of walkable cells, from search-value semantics."""
    flags = np.array([v.walkable for v in SEARCH_MAP_INFO], dtype=bool)
    return flags[values]


def value_histogram(values: np.ndarray) -> dict[int, int]:
    counts = np.bincount(values.ravel(), minlength=16)
    return {int(i): int(c) for i, c in enumerate(counts) if c}


def expected_search_dims(map_width_px: int, map_height_px: int) -> tuple[int, int]:
    """Expected (cells_w, cells_h) for a background of the given pixel size."""
    return round(map_width_px / CELL_PX_X), round(map_height_px / CELL_PX_Y)


def cell_center_px(cx: int, cy: int) -> tuple[int, int]:
    """Original-pixel centre of a search-map cell."""
    return cx * CELL_PX_X + CELL_PX_X // 2, cy * CELL_PX_Y + CELL_PX_Y // 2


def px_to_cell(px: int, py: int) -> tuple[int, int]:
    """Map original-pixel coordinates to a search-map cell."""
    return px // CELL_PX_X, py // CELL_PX_Y
