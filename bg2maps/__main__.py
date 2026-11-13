"""CLI for BG2 extraction.

Examples:
  python -m bg2maps list [--install DIR] [--prefix AR00]
  python -m bg2maps info --area AR0022
  python -m bg2maps extract --area AR0022 --out out/

If --install is omitted, $BG2_INSTALL and then [game].install from config.toml
are tried in order. The install directory is only ever read.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from gridpath.config import configured_path

from .area import extract_all, extract_area
from .errors import Bg2MapsError
from .keyfile import RType
from .searchmap import expected_search_dims, load_search_values, walkable_mask
from .store import ResourceStore, find_default_install
from .tis import parse_tile_table
from .wed import parse_wed


def _resolve_install(args: argparse.Namespace) -> Path:
    install = find_default_install(args.install)
    if install is None:
        raise Bg2MapsError(
            "no usable BG2 install found (use --install, $BG2_INSTALL, or [game].install in config.toml)"
        )
    return install


def cmd_list(args: argparse.Namespace) -> int:
    store = ResourceStore(_resolve_install(args))
    v = store.version
    print(f"key format {v.key_format}, edition: {v.edition} ({v.detail})")
    print(f"{v.num_bifs} BIFFs, {v.num_resources} resources")
    areas = store.list_areas()
    prefix = args.prefix.upper() if args.prefix else None
    shown = [a for a in areas if prefix is None or a.startswith(prefix)]
    print(f"{len(shown)} areas:")
    for i in range(0, len(shown), 10):
        print("  " + " ".join(shown[i : i + 10]))
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    store = ResourceStore(_resolve_install(args))
    area = args.area.upper()

    wed_name = area
    if store.key.find(area, RType.ARE) is not None:
        from .are import parse_are

        are = parse_are(store.fetch(area, RType.ARE))
        wed_name = are.wed_resref or area
        print(f"ARE version {are.version}, location {are.location_id}, WED resref {wed_name}")

    wed = parse_wed(store.fetch(wed_name, RType.WED))
    tw, th = wed.background_tile_grid
    block = store.tileset_block(area)
    table = parse_tile_table(block.data, block.count, block.tile_size)
    sr = load_search_values(store.fetch(area + "SR", RType.BMP))
    walk = walkable_mask(sr)
    info = {
        "area": area,
        "wed_version": wed.version,
        "tile_grid": [tw, th],
        "map_size_px": [tw * 64, th * 64],
        "tiles_in_table": len(table),
        "search_map_cells": [int(sr.shape[1]), int(sr.shape[0])],
        "expected_search_cells": list(expected_search_dims(tw * 64, th * 64)),
        "walkable_cells": int(walk.sum()),
        "walkable_pct": round(100.0 * walk.mean(), 1),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    store = ResourceStore(_resolve_install(args))
    result = extract_area(store, args.area, args.out, with_background=not args.no_background)
    summary = {
        "area": result.name,
        "map": str(result.map_path),
        "background": str(result.background_path) if result.background_path else None,
        "walkability": str(result.walkability_path) if result.walkability_path else None,
        "grid_cells": [result.map.width, result.map.height],
        "walkable_pct": round(100.0 * result.map.walkable.mean(), 1),
        "warnings": result.warnings,
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_extract_all(args: argparse.Namespace) -> int:
    store = ResourceStore(_resolve_install(args))

    def log(i: int, n: int, name: str, ok: bool) -> None:
        print(f"[{i}/{n}] {name} {'ok' if ok else 'FAILED'}", file=sys.stderr)

    t0 = time.perf_counter()
    summary = extract_all(
        store, args.out, prefix=args.prefix, with_background=not args.no_background, log=log
    )
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(summary, indent=2))
    return 2 if not summary["extracted"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bg2maps", description="BG2 map extraction (read-only on the install)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_install(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--install", type=Path, default=None,
            help="BG2 install directory (default: $BG2_INSTALL, else config.toml [game].install)",
        )

    p_list = sub.add_parser("list", help="list areas available in the install")
    add_install(p_list)
    _ = p_list.add_argument("--prefix", help="only show areas starting with this prefix")
    p_list.set_defaults(func=cmd_list)

    p_info = sub.add_parser("info", help="print extraction info for one area")
    add_install(p_info)
    _ = p_info.add_argument("--area", required=True)
    p_info.set_defaults(func=cmd_info)

    p_ext = sub.add_parser("extract", help="extract map.json + background/walkability images")
    add_install(p_ext)
    _ = p_ext.add_argument("--area", required=True)
    _ = p_ext.add_argument("--out", required=True, type=Path)
    _ = p_ext.add_argument("--no-background", action="store_true", help="skip rendering the background image")
    p_ext.set_defaults(func=cmd_extract)

    p_all = sub.add_parser("extract-all", help="extract every area into a fixed output directory (map cache)")
    add_install(p_all)
    _ = p_all.add_argument(
        "--out", type=Path, default=configured_path("paths", "maps_dir", "maps"),
        help="output directory (default: maps/, or config.toml [paths].maps_dir)",
    )
    _ = p_all.add_argument("--prefix", help="only extract areas starting with this prefix")
    _ = p_all.add_argument(
        "--no-background", action="store_true", help="skip rendering the background images"
    )
    p_all.set_defaults(func=cmd_extract_all)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Bg2MapsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
