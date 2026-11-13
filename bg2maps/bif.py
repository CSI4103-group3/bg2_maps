"""Reader for uncompressed BIFF V1 container files.

Layout (little-endian):

  @0x00  signature "BIFFV1" (8 bytes)
  @0x08  u32 num_files, u32 num_tilesets, u32 ofs_entries
  File entries (16B each):  u32 locator, u32 offset, u32 size, u16 type, u16 unknown
  Tileset entries (20B each, after the file entries):
      u32 locator, u32 offset, u32 count, u32 tile_size, u16 type, u16 unknown

Tileset blocks in BG2 EE hold raw TIS tile records (see :mod:`bg2maps.tis`).
"""

import struct
from dataclasses import dataclass
from typing import final

from .errors import FormatError


@dataclass(frozen=True)
class BiffFileEntry:
    offset: int
    size: int
    type: int


@dataclass(frozen=True)
class BiffTilesetEntry:
    offset: int
    count: int
    tile_size: int


@final
class BiffFile:
    """An opened (in-memory) uncompressed BIFF V1 container."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 0x10 or data[:6] != b"BIFFV1":
            raise FormatError(f"Unsupported BIFF signature {data[:8]!r} (expected uncompressed BIFFV1)")
        self.num_files, self.num_tilesets, self.ofs_entries = struct.unpack_from("<III", data, 8)
        self._data = data

        self.files: list[BiffFileEntry] = []
        for i in range(self.num_files):
            off = self.ofs_entries + i * 16
            _locator, offset, size = struct.unpack_from("<III", data, off)
            (rtype,) = struct.unpack_from("<H", data, off + 12)
            self.files.append(BiffFileEntry(offset, size, rtype))

        base = self.ofs_entries + self.num_files * 16
        self.tilesets: list[BiffTilesetEntry] = []
        for i in range(self.num_tilesets):
            off = base + i * 20
            _locator, offset, count, tile_size = struct.unpack_from("<IIII", data, off)
            self.tilesets.append(BiffTilesetEntry(offset, count, tile_size))

    def read_file(self, index: int) -> bytes:
        if not 0 <= index < len(self.files):
            raise IndexError(f"BIFF file index {index} out of range (0..{len(self.files) - 1})")
        entry = self.files[index]
        return self._data[entry.offset : entry.offset + entry.size]

    def tileset_block(self, index: int) -> tuple[bytes, BiffTilesetEntry]:
        """Return the raw tileset block bytes and its entry."""
        if not 0 <= index < len(self.tilesets):
            raise IndexError(f"BIFF tileset index {index} out of range (0..{len(self.tilesets) - 1})")
        entry = self.tilesets[index]
        block = self._data[entry.offset : entry.offset + entry.count * entry.tile_size]
        return block, entry
