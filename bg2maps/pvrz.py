"""PVR / PVRZ container decoding for BG2 EE texture pages.

A PVRZ resource is ``u32 uncompressed_size + zlib(deflated PVR container)``;
plain ``PVR\\x03`` containers are accepted as well. Header layout (per the
Imagination PVR spec, as used by NearInfinity's PvrInfo): signature @0,
flags @4, pixel format u64 @8 (upper 32 bits nonzero => custom descriptor),
height @0x18, width @0x1C, metadata size @0x30; pixel data starts at
``0x34 + meta_size``.

Only DXT1 (format 7) pages are decoded to pixels. Any other format returns a
page with ``rgb=None`` so callers can report it as unsupported instead of
guessing at contents.
"""

import struct
import zlib
from typing import final

import numpy as np

from .dxt1 import dxt1_decode
from .errors import FormatError

PVR_SIGNATURE = b"PVR\x03"
FORMAT_DXT1 = 7


@final
class PvrPage:
    """A decoded (or explicitly unsupported) PVR texture page."""

    def __init__(self, width: int, height: int, pixel_format: int, rgb: np.ndarray | None) -> None:
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self.rgb = rgb

    @property
    def supported(self) -> bool:
        return self.rgb is not None


def decode_pvrz(raw: bytes) -> PvrPage:
    """Decode a PVRZ or plain PVR resource into a :class:`PvrPage`."""
    if raw[:4] == PVR_SIGNATURE:
        dec = raw
    else:
        if len(raw) < 8:
            raise FormatError("PVRZ resource too short to contain a size prefix")
        try:
            dec = zlib.decompress(raw[4:])
        except zlib.error as exc:
            raise FormatError(f"PVRZ payload is not valid zlib data: {exc}") from exc

    if len(dec) < 0x34:
        raise FormatError(f"PVR header truncated ({len(dec)} bytes, need 52)")
    flags = struct.unpack_from("<I", dec, 4)[0]
    if flags not in (0, 1):
        raise FormatError(f"Unsupported PVR flags value {flags}")
    fmt64 = struct.unpack_from("<Q", dec, 8)[0]
    if fmt64 >> 32:
        return PvrPage(0, 0, -1, None)  # custom pixel format descriptor
    pixel_format = int(fmt64 & 0xFFFFFFFF)
    height, width = struct.unpack_from("<II", dec, 0x18)
    meta_size = struct.unpack_from("<I", dec, 0x30)[0]
    pixel_data = dec[0x34 + meta_size :]

    if pixel_format == FORMAT_DXT1:
        return PvrPage(width, height, pixel_format, dxt1_decode(pixel_data, width, height))
    return PvrPage(width, height, pixel_format, None)
