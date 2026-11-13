"""TIS tile-table access for PVRZ-based (BG2 EE) area backgrounds.

In BG2 EE the TIS resource for an area points into a BIFF *tileset* block
whose 12-byte records are ``(u32 page, u32 x, u32 y)``: the PVRZ page index
and the tile's top-left pixel inside that page. ``page == 0xFFFFFFFF`` marks
an empty (black) tile — a normal part of the format, not an error.

Standalone TIS V1 resources (24-byte header, then records) are also accepted;
legacy palette TIS files with inline RGBA tiles are rejected explicitly so
unsupported data is never silently misinterpreted.
"""

import struct
from dataclasses import dataclass

from .errors import FormatError, UnsupportedFormatError

EMPTY_PAGE = 0xFFFFFFFF
PVRZ_RECORD_SIZE = 12


@dataclass(frozen=True)
class TileRecord:
    page: int
    x: int
    y: int

    @property
    def is_empty(self) -> bool:
        return self.page == EMPTY_PAGE


@dataclass(frozen=True)
class TileTable:
    records: list[TileRecord]
    tile_dimension: int
    layout: str  # "raw block" | "TIS V1 header"

    def __len__(self) -> int:
        return len(self.records)


def parse_tile_table(block: bytes, count: int, tile_size: int) -> TileTable:
    """Parse a TIS tile-table block into :class:`TileRecord` entries.

    ``count`` is the number of records declared by the container (the BIFF
    tileset entry). Tables may contain more tiles than an area needs; callers
    use only the first ``tiles_w * tiles_h`` records.
    """
    if block[:8] == b"TIS V1  ":
        num_tiles, header_tile_size = struct.unpack_from("<II", block, 8)
        (tile_dim,) = struct.unpack_from("<I", block, 20)
        effective_tile_size = header_tile_size
        records_offset = 24
        layout = "TIS V1 header"
    else:
        num_tiles, tile_dim = count, 64
        effective_tile_size = tile_size
        records_offset = 0
        layout = "raw block"

    palette_tile_size = 1024 + tile_dim * tile_dim
    if effective_tile_size == PVRZ_RECORD_SIZE:
        pass
    elif effective_tile_size == palette_tile_size:
        raise UnsupportedFormatError(
            (  # noqa: UP034 - parens keep implicit concatenation explicit for the type checker
                f"legacy palette TIS (inline {tile_dim}px tiles) is not supported; "
                "only BG2 EE PVRZ backgrounds can be rendered"
            )
        )
    else:
        raise FormatError(f"unrecognized TIS tile record size {effective_tile_size}")

    if num_tiles < count:
        raise FormatError(f"tile table declares {num_tiles} tiles, container expects {count}")
    needed = records_offset + num_tiles * PVRZ_RECORD_SIZE
    if len(block) < needed:
        raise FormatError(f"tile table truncated: have {len(block)} bytes, need {needed}")

    records = [
        TileRecord(*struct.unpack_from("<III", block, records_offset + i * PVRZ_RECORD_SIZE))
        for i in range(num_tiles)
    ]
    return TileTable(records, tile_dim, layout)
