import struct
import zlib

import pytest

from bg2maps.errors import FormatError
from bg2maps.pvrz import decode_pvrz


def build_pvr(width: int, height: int, pixel_data: bytes, fmt: int = 7) -> bytes:
    hdr = bytearray()
    hdr += b"PVR\x03"
    hdr += struct.pack("<I", 0)  # flags
    hdr += struct.pack("<Q", fmt)  # pixel format (lower 32 bits)
    hdr += struct.pack("<I", 0)  # color space
    hdr += struct.pack("<I", 2)  # channel type
    hdr += struct.pack("<II", height, width)
    hdr += struct.pack("<IIII", 1, 1, 1, 1)  # depth, surfaces, faces, mips
    hdr += struct.pack("<I", 0)  # meta size
    assert len(hdr) == 0x34
    return bytes(hdr) + pixel_data


def test_decode_plain_pvr_dxt1():
    px = struct.pack("<HH", 0xF800, 0x0000) + b"\x00" * 4  # c0=red, c1=black, all indices 0
    page = decode_pvrz(build_pvr(4, 4, px))
    assert page.supported
    assert page.width == 4
    assert page.height == 4
    assert (page.rgb == [248, 0, 0]).all()


def test_decode_pvrz_zlib_wrapped():
    px = struct.pack("<HH", 0x0000, 0xF800) + b"\x00" * 4  # c0=black, c1=red
    pvr = build_pvr(4, 4, px)
    wrapped = struct.pack("<I", len(pvr)) + zlib.compress(pvr)
    page = decode_pvrz(wrapped)
    assert (page.rgb == [0, 0, 0]).all()


def test_unsupported_format_returns_none_rgb():
    page = decode_pvrz(build_pvr(4, 4, b"\x00" * 8, fmt=8))  # DXT2
    assert not page.supported
    assert page.rgb is None


def test_custom_pixel_format_descriptor():
    page = decode_pvrz(build_pvr(4, 4, b"\x00" * 8, fmt=(1 << 32) | 5))
    assert not page.supported
    assert page.pixel_format == -1


def test_bad_zlib_raises():
    with pytest.raises(FormatError):
        _ = decode_pvrz(struct.pack("<I", 100) + b"not zlib data at all")


def test_truncated_header_raises():
    with pytest.raises(FormatError):
        _ = decode_pvrz(b"PVR\x03" + b"\x00" * 10)
