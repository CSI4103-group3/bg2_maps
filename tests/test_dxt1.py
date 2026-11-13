import struct

import pytest

from bg2maps.dxt1 import dxt1_decode


def block(c0: int, c1: int, indices: int) -> bytes:
    return struct.pack("<HHI", c0, c1, indices)


def test_gradient_mode_all_zero_indices():
    img = dxt1_decode(block(0xF800, 0x0000, 0), 4, 4)
    assert img.shape == (4, 4, 3)
    assert (img == [248, 0, 0]).all()


def test_gradient_mode_interpolated_colors():
    # pixel 1 -> index 2 (bits 2..3), pixel 5 -> index 3 (bits 10..11)
    indices = (2 << 2) | (3 << 10)
    img = dxt1_decode(block(0xF800, 0x0000, indices), 4, 4)
    assert tuple(img[0, 1]) == (165, 0, 0)  # (2*c0 + c1) / 3
    assert tuple(img[1, 1]) == (82, 0, 0)  # (c0 + 2*c1) / 3


def test_four_color_mode_and_transparency():
    indices = (2 << 2) | (3 << 14)  # pixel 1 -> idx 2, pixel 7 -> idx 3
    img = dxt1_decode(block(0x0000, 0xF800, indices), 4, 4)
    assert tuple(img[0, 1]) == (124, 0, 0)  # (c0 + c1) / 2
    assert tuple(img[1, 3]) == (0, 0, 0)  # index 3 is transparent in 4-color mode


def test_multi_block_and_crop():
    red = block(0xF800, 0x0000, 0)
    black = block(0x0000, 0x0000, 0)
    img = dxt1_decode(red + black, 6, 4)
    assert img.shape == (4, 6, 3)
    assert (img[:, :4] == [248, 0, 0]).all()
    assert (img[:, 4:6] == [0, 0, 0]).all()


def test_short_data_raises():
    with pytest.raises(ValueError, match="DXT1 data too short"):
        _ = dxt1_decode(b"\x00" * 4, 4, 4)
