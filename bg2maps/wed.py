"""Minimal WED (area overlay description) parsing.

Only the parts needed for map reconstruction are parsed: the header and the
first overlay, whose width/height (in 64px tiles) define the background grid.
Header: "WED V1.x" (8 bytes), then u32 count_overlays @8, u32 count_doors @12,
u32 offset_overlays @16, u32 offset_header2 @20, u32 offset_doors @24,
u32 offset_doortile @28. Each overlay starts with u16 width, u16 height.
"""

import struct
from dataclasses import dataclass

from .errors import FormatError


@dataclass(frozen=True)
class WedInfo:
    version: str
    count_overlays: int
    count_doors: int
    offset_overlays: int
    offset_header2: int
    offset_doors: int
    offset_doortile: int
    _data: bytes

    @property
    def background_tile_grid(self) -> tuple[int, int]:
        """(tiles_w, tiles_h) of the first (background) overlay."""
        w, h = struct.unpack_from("<HH", self._data, self.offset_overlays)
        return w, h


def parse_wed(data: bytes) -> WedInfo:
    if len(data) < 32 or data[:4] != b"WED " or data[4:5] != b"V":
        raise FormatError(f"Unsupported WED header {data[:8]!r}")
    version = data[:8].decode("latin-1").strip()
    count_overlays, count_doors = struct.unpack_from("<II", data, 8)
    offset_overlays, offset_header2, offset_doors, offset_doortile = struct.unpack_from("<IIII", data, 16)
    return WedInfo(
        version=version,
        count_overlays=count_overlays,
        count_doors=count_doors,
        offset_overlays=offset_overlays,
        offset_header2=offset_header2,
        offset_doors=offset_doors,
        offset_doortile=offset_doortile,
        _data=data,
    )
