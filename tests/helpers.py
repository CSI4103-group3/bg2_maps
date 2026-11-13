"""Builders for synthetic chitin.key / BIFF V1 data used by the unit tests."""

import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from bg2maps.keyfile import RType


def build_bif(files: dict[str, bytes], tileset_blocks: list[bytes]) -> bytes:
    """Build a minimal uncompressed BIFFV1 container with the given files/tilesets."""
    ofs_entries = 0x14  # header is 8-byte signature + three u32s = 20 bytes
    body_offset = ofs_entries + len(files) * 16 + len(tileset_blocks) * 20
    out = bytearray(b"BIFFV1  ")
    out += struct.pack("<III", len(files), len(tileset_blocks), ofs_entries)
    offset = body_offset
    for i, (_name, data) in enumerate(files.items()):
        # File entry: u32 locator, u32 offset, u32 size, u16 type, u16 unknown (16 bytes)
        out += struct.pack("<IIIHH", i, offset, len(data), 0, 0)
        offset += len(data)
    for block in tileset_blocks:
        out += struct.pack("<IIIIHH", 0, offset, len(block) // 12, 12, RType.PVRZ, 0)
        offset += len(block)
    out += b"".join(files.values()) + b"".join(tileset_blocks)
    return bytes(out)


def build_key(resources: list[tuple[str, int, int, int]], bif_paths: list[str]) -> bytes:
    """Build a minimal KEY V1 index.

    ``resources`` entries are (name, rtype, bif_index, sub_index).
    """
    bif_entries_off = 0x18  # right after the 24-byte header
    string_offset = bif_entries_off + len(bif_paths) * 12
    resource_offset = string_offset + sum(len(p.encode("latin-1")) + 1 for p in bif_paths)
    out = bytearray(b"KEY V1  ")
    out += struct.pack("<II", len(bif_paths), len(resources))
    out += struct.pack("<II", bif_entries_off, resource_offset)
    for i, path in enumerate(bif_paths):
        raw = path.encode("latin-1") + b"\x00"
        out += struct.pack("<IIHH", 0, string_offset, len(raw), i)
        string_offset += len(raw)
    for path in bif_paths:  # the path strings themselves, at their declared offsets
        out += path.encode("latin-1") + b"\x00"
    for name, rtype, bif_idx, sub in resources:
        out += name.encode("latin-1").ljust(8, b"\x00")
        out += struct.pack("<HI", rtype, (bif_idx << 20) | sub)
    return bytes(out)


def make_synthetic_install(root: Path) -> Path:
    """Create a minimal BG2-like install tree under ``root`` and return its path."""
    are_bytes = b"ARE\x00V9.1AR0022\x00\x00" + b"\x00" * 64  # header-shaped, not fully parsed here
    sr_bmp = b"BMfakebmpdata"
    tile_block = struct.pack("<III", 0, 0, 0)  # one PVRZ tile record (page 0 at 0,0)
    bif = build_bif({"ARE": are_bytes, "SR": sr_bmp}, [tile_block])
    key = build_key(
        [
            ("AR0022", RType.ARE, 0, 0),
            ("AR0022SR", RType.BMP, 0, 1),
            ("AR0022", RType.TIS, 0, (0 + 1) << 14),  # tileset index 0
        ],
        ["data/TEST.bif"],
    )
    install = root / "install"
    (install / "data").mkdir(parents=True)
    _ = (install / "chitin.key").write_bytes(key)
    _ = (install / "data" / "TEST.bif").write_bytes(bif)
    return install


def build_wed(tiles_w: int, tiles_h: int) -> bytes:
    """Minimal WED V1 resource whose first overlay is ``tiles_w x tiles_h`` 64px tiles."""
    header = b"WED V1.0" + struct.pack("<IIIIII", 1, 0, 32, 0, 0, 0)
    return header + struct.pack("<HH", tiles_w, tiles_h)


def build_sr_bmp(
    cells_w: int, cells_h: int, blocked: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None
) -> bytes:
    """4-bit indexed BMP of search values (1=walkable dirt, 0=obstacle)."""
    values = np.ones((cells_h, cells_w), dtype=np.uint8)
    for x, y in blocked or ():
        values[y, x] = 0
    img = Image.fromarray(values, mode="P")
    # An explicit palette keeps the index values intact through the BMP round-trip.
    img.putpalette([c for v in range(256) for c in (v, v, v)])
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


def make_extractable_install(root: Path) -> Path:
    """Synthetic install where AR0022 is fully extractable and OH8000 is broken.

    AR0022 has a 4x3-tile WED, a matching TIS tile table and a 16x16 search map.
    OH8000 has only an ARE header — no WED/TIS/SR — so its extraction must fail
    without stopping the rest of an extract-all run.
    """
    wed = build_wed(4, 3)
    sr_bmp = build_sr_bmp(16, 16, blocked={(0, 0)})
    are_ar = b"ARE\x00V9.1AR0022\x00\x00" + b"\x00" * 64  # WED resref -> AR0022
    are_oh = b"ARE\x00V9.1OH8000\x00\x00" + b"\x00" * 64  # WED resref -> OH8000 (absent)
    tile_block = b"".join(struct.pack("<III", 0, 0, 0) for _ in range(4 * 3))
    bif = build_bif({"ARE1": are_ar, "WED": wed, "SR": sr_bmp, "ARE2": are_oh}, [tile_block])
    key = build_key(
        [
            ("AR0022", RType.ARE, 0, 0),
            ("AR0022", RType.WED, 0, 1),
            ("AR0022SR", RType.BMP, 0, 2),
            ("AR0022", RType.TIS, 0, (0 + 1) << 14),  # tileset index 0
            ("OH8000", RType.ARE, 0, 3),  # no WED/TIS/SR behind it
        ],
        ["data/TEST.bif"],
    )
    install = root / "install"
    (install / "data").mkdir(parents=True)
    _ = (install / "chitin.key").write_bytes(key)
    _ = (install / "data" / "TEST.bif").write_bytes(bif)
    return install
