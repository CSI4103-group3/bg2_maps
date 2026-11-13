"""End-to-end area extraction: background image + walkability map model.

The extractor is the only place where BG2-specific knowledge meets the
BG2-independent ``gridpath`` package: its output is a ``gridpath.map`` JSON
document plus reference images, so the pathfinding engine never touches
Infinity Engine file formats.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gridpath.mapmodel import MapModel
from gridpath.select import walkable_cells

from .are import AreInfo, parse_are
from .errors import Bg2MapsError, FormatError
from .keyfile import RType
from .pvrz import PvrPage, decode_pvrz
from .searchmap import (
    SEARCH_MAP_INFO,
    expected_search_dims,
    load_search_values,
    value_histogram,
    walkable_mask,
)
from .store import ResourceStore
from .tis import parse_tile_table
from .wed import WedInfo, parse_wed

TILE_PX = 64


@dataclass
class AreaExtraction:
    name: str
    map_path: Path
    walkable_path: Path
    background_path: Path | None
    walkability_path: Path | None
    map: MapModel
    are: AreInfo | None
    wed: WedInfo
    warnings: list[str]


def pvrz_base_name(area_name: str) -> str:
    """PVRZ page base name for an area (AR0022 -> A0022, OH8000 -> O8000)."""
    return area_name[0] + area_name[2:]


def extract_area(
    store: ResourceStore,
    area_name: str,
    out_dir: str | Path,
    with_background: bool = True,
) -> AreaExtraction:
    """Extract one area into ``out_dir/<AREA>/`` (map.json + images).

    The install is only read. Raises :class:`Bg2MapsError` subclasses for
    missing or unsupported resources instead of inventing geometry.
    """
    warnings: list[str] = []
    area_name = area_name.upper()

    are_info: AreInfo | None = None
    if store.key.find(area_name, RType.ARE) is not None:
        try:
            are_info = parse_are(store.fetch(area_name, RType.ARE))
        except FormatError as exc:
            warnings.append(f"ARE header unreadable ({exc}); using area name for WED lookup")

    wed_name = are_info.wed_resref if are_info and are_info.wed_resref else area_name
    wed = parse_wed(store.fetch(wed_name, RType.WED))
    tiles_w, tiles_h = wed.background_tile_grid
    map_w_px, map_h_px = tiles_w * TILE_PX, tiles_h * TILE_PX

    block = store.tileset_block(area_name)
    table = parse_tile_table(block.data, block.count, block.tile_size)
    if len(table) < tiles_w * tiles_h:
        raise FormatError(
            f"area {area_name}: tile table has {len(table)} tiles, grid needs {tiles_w * tiles_h}"
        )
    surplus = len(table) - tiles_w * tiles_h
    if surplus > 0:
        warnings.append(
            f"tile table has {surplus} surplus tiles beyond the {tiles_w}x{tiles_h} grid; ignored"
        )

    out_area = Path(out_dir) / area_name
    out_area.mkdir(parents=True, exist_ok=True)

    background_path: Path | None = None
    canvas: np.ndarray | None = None
    if with_background:
        canvas = np.zeros((map_h_px, map_w_px, 3), dtype=np.uint8)
        pages: dict[int, PvrPage] = {}
        empty_tiles = 0
        unsupported_pages: set[int] = set()
        for t in range(tiles_w * tiles_h):
            rec = table.records[t]
            if rec.is_empty:
                empty_tiles += 1
                continue  # canvas stays black here
            page = pages.get(rec.page)
            if page is None:
                raw = store.fetch(f"{pvrz_base_name(area_name)}{rec.page:02d}", RType.PVRZ)
                page = decode_pvrz(raw)
                pages[rec.page] = page
            if not page.supported or page.rgb is None:
                unsupported_pages.add(rec.page)
                continue  # leave black; reported as a warning below
            tx, ty = t % tiles_w, t // tiles_w
            canvas[ty * TILE_PX : (ty + 1) * TILE_PX, tx * TILE_PX : (tx + 1) * TILE_PX] = (
                page.rgb[rec.y : rec.y + TILE_PX, rec.x : rec.x + TILE_PX]
            )
        if empty_tiles:
            warnings.append(f"{empty_tiles} empty background tiles (page -1) rendered black")
        if unsupported_pages:
            warnings.append(
                f"unsupported PVR pixel format on page(s) {sorted(unsupported_pages)}; those tiles are black"
            )
        background_path = out_area / "background.png"
        Image.fromarray(canvas).save(background_path)

    sr_values = load_search_values(store.fetch(area_name + "SR", RType.BMP))
    walkable = walkable_mask(sr_values)
    expected = expected_search_dims(map_w_px, map_h_px)
    if (sr_values.shape[1], sr_values.shape[0]) != expected:
        warnings.append(
            (  # noqa: UP034 - parens keep implicit concatenation explicit for the type checker
                f"search map is {sr_values.shape[1]}x{sr_values.shape[0]} cells, "
                f"expected {expected[0]}x{expected[1]} for the background size; using search map dimensions"
            )
        )

    histogram = value_histogram(sr_values)
    names = ", ".join(f"{SEARCH_MAP_INFO[i].name_bg2}({c})" for i, c in sorted(histogram.items()))
    m = MapModel(
        name=area_name,
        width=sr_values.shape[1],
        height=sr_values.shape[0],
        cell_size_x=16,
        cell_size_y=12,
        walkable=walkable,
        source={
            "game": f"BG2 ({store.version.edition})",
            "area": area_name,
            "wed_resource": wed_name,
            "search_map_resource": f"{area_name}SR.BMP",
            "tile_grid": [tiles_w, tiles_h],
            "map_size_px": [map_w_px, map_h_px],
        },
        notes=[f"walkability from search map values: {names}"],
    )
    map_path = out_area / "map.json"
    m.to_json(map_path)
    cells = walkable_cells(m)
    walkable_path = out_area / "walkable.json"
    _ = walkable_path.write_text(
        json.dumps({"area": area_name, "total": len(cells), "cells": [list(c) for c in cells]}, indent=1),
        encoding="utf-8",
    )

    walkability_path: Path | None = None
    if canvas is not None:
        walk_img = (
            Image.fromarray((walkable * 255).astype(np.uint8))
            .resize((map_w_px, map_h_px), Image.Resampling.NEAREST)
        )
        mask = np.asarray(walk_img, dtype=bool)
        overlay = canvas.astype(np.float32)
        overlay[mask] = overlay[mask] * 0.4 + np.array([0.0, 200.0, 60.0]) * 0.6
        walkability_path = out_area / "walkability.png"
        Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(walkability_path)

    return AreaExtraction(
        area_name, map_path, walkable_path, background_path, walkability_path, m, are_info, wed, warnings
    )


def extract_all(
    store: ResourceStore,
    out_dir: str | Path,
    prefix: str | None = None,
    with_background: bool = True,
    log: Callable[[int, int, str, bool], None] | None = None,
) -> dict[str, Any]:
    """Extract every area found in the install into ``out_dir/<AREA>/``.

    Per-area failures (missing or unsupported resources) are recorded in the
    summary instead of aborting the run, so one bad area cannot block the rest
    of the cache. Re-running over an existing output directory refreshes it.
    """
    areas = store.list_areas()
    if prefix:
        areas = [a for a in areas if a.startswith(prefix.upper())]
    ok: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for i, name in enumerate(areas, 1):
        try:
            result = extract_area(store, name, out_dir, with_background=with_background)
        except Bg2MapsError as exc:
            failures.append({"area": name, "error": str(exc)})
            if log is not None:
                log(i, len(areas), name, False)
        else:
            ok.append(
                {
                    "area": name,
                    "cells": [result.map.width, result.map.height],
                    "walkable_pct": round(100.0 * result.map.walkable.mean(), 1),
                    "warnings": result.warnings,
                }
            )
            if log is not None:
                log(i, len(areas), name, True)
    return {
        "areas_total": len(areas),
        "extracted": len(ok),
        "failed": len(failures),
        "ok": ok,
        "failures": failures,
    }
