"""Minimal ARE (area) header parsing (BG2 / BG2 EE layout).

Only the fields needed for map reconstruction are exposed: version, WED
resref, area type flags, neighbouring-area resrefs and location ID. The full
ARE contains many more sections (actors, doors, animations, ...) which this
tool does not need for pathfinding. Offsets follow NearInfinity's
AreResource.read() for the BG2/EE header variant.
"""

import struct
from dataclasses import dataclass

from .errors import FormatError


def _cstr(data: bytes, offset: int, length: int) -> str:
    return data[offset : offset + length].rstrip(b"\x00").decode("latin-1")


@dataclass(frozen=True)
class AreInfo:
    version: str
    wed_resref: str
    area_type_flags: int
    location_id: int
    neighbour_north: str
    neighbour_east: str
    neighbour_south: str
    neighbour_west: str


def parse_are(data: bytes) -> AreInfo:
    if len(data) < 74 or data[:3] != b"ARE":
        raise FormatError(f"Unsupported ARE header {data[:8]!r}")
    version = _cstr(data, 4, 4)
    wed_resref = _cstr(data, 8, 8)
    (area_type_flags,) = struct.unpack_from("<I", data, 20)
    location_id = struct.unpack_from("<H", data, 72)[0]
    return AreInfo(
        version=version,
        wed_resref=wed_resref,
        area_type_flags=area_type_flags,
        location_id=location_id,
        neighbour_north=_cstr(data, 24, 8),
        neighbour_east=_cstr(data, 32, 8),
        neighbour_south=_cstr(data, 40, 8),
        neighbour_west=_cstr(data, 48, 8),
    )
