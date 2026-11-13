"""Parser for Infinity Engine ``chitin.key`` resource indices (KEY V1).

Layout (little-endian):

  @0x00  signature "KEY V1" (8 bytes)
  @0x08  u32 num_bif, u32 num_res
  @0x10  u32 ofs_bif (normally 0x18), u32 ofs_res
  BIFF entries (12B each): u32 file_size, u32 string_offset,
      u16 string_len (incl. NUL), u16 location; the BIFF path strings are
      null-terminated relative paths stored at ``string_offset``.
  Resource entries (14B each): char[8] name, u16 type, u32 locator, where
      ``locator = (bif_index << 20) | sub_index``. For normal resources the
      sub-index is an index into the BIFF file table; for TIS resources it is
      ``(tileset_index + 1) << 14``.
"""

import struct
from dataclasses import dataclass
from typing import final

from .errors import FormatError


@final
class RType:
    """Common Infinity Engine resource type IDs."""

    BMP = 1
    WED = 0x3E9
    TIS = 0x3EB
    MOS = 0x3EC
    BCS = 0x3EF
    ARE = 0x3F2
    TWO_DA = 0x3F4
    PVRZ = 0x404


@dataclass(frozen=True)
class BifIndexEntry:
    index: int
    path: str
    file_size: int


@dataclass(frozen=True)
class ResourceEntry:
    name: str
    type: int
    locator: int

    @property
    def bif_index(self) -> int:
        return (self.locator >> 20) & 0xFFF

    @property
    def sub_index(self) -> int:
        """Index into the BIFF file table (or tileset table for TIS)."""
        return self.locator & 0xFFFFF


@final
class KeyFile:
    """Parsed chitin.key index."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 0x18 or data[:6] != b"KEY V1":
            raise FormatError(f"Unsupported chitin.key signature {data[:8]!r} (expected KEY V1)")
        self.num_bif, self.num_res = struct.unpack_from("<II", data, 0x08)
        self.ofs_bif, self.ofs_res = struct.unpack_from("<II", data, 0x10)

        self.bifs: list[BifIndexEntry] = []
        for i in range(self.num_bif):
            off = self.ofs_bif + i * 12
            file_size, string_offset = struct.unpack_from("<II", data, off)
            string_len, _location = struct.unpack_from("<HH", data, off + 8)
            path = data[string_offset : string_offset + string_len - 1].decode("latin-1")
            self.bifs.append(BifIndexEntry(i, path, file_size))

        self.resources: dict[tuple[str, int], list[ResourceEntry]] = {}
        for i in range(self.num_res):
            off = self.ofs_res + i * 14
            name = data[off : off + 8].rstrip(b"\x00").decode("latin-1")
            (rtype,) = struct.unpack_from("<H", data, off + 8)
            (locator,) = struct.unpack_from("<I", data, off + 10)
            self.resources.setdefault((name, rtype), []).append(ResourceEntry(name, rtype, locator))

    def find(self, name: str, rtype: int) -> ResourceEntry | None:
        """Return the first resource entry for (name, type), case-insensitively."""
        for candidate in (name, name.upper()):
            entries = self.resources.get((candidate, rtype))
            if entries:
                return entries[0]
        return None

    def has_type(self, rtype: int) -> bool:
        return any(rtype == t for (_n, t) in self.resources)

    def areas(self) -> list[str]:
        """Sorted names of all ARE resources."""
        return sorted(name for (name, t) in self.resources if t == RType.ARE)
