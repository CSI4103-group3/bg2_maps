import struct

import pytest

from bg2maps.bif import BiffFile
from bg2maps.errors import FormatError
from bg2maps.keyfile import KeyFile, RType
from tests.helpers import build_bif, build_key


def test_keyfile_parse():
    key = build_key(
        [
            ("AR0022", RType.ARE, 0, 5),
            ("AR0022SR", RType.BMP, 0, 9),
            ("AR0022", RType.TIS, 0, (1 + 1) << 14),
        ],
        ["data/TEST.bif"],
    )
    kf = KeyFile(key)
    assert kf.num_bif == 1
    assert kf.num_res == 3
    assert kf.bifs[0].path == "data/TEST.bif"
    are = kf.find("AR0022", RType.ARE)
    assert are is not None
    assert are.bif_index == 0
    assert are.sub_index == 5
    tis = kf.find("ar0022", RType.TIS)  # case-insensitive lookup
    assert tis is not None
    assert (tis.sub_index >> 14) - 1 == 1
    assert kf.areas() == ["AR0022"]


def test_keyfile_bad_signature():
    with pytest.raises(FormatError):
        _ = KeyFile(b"NOTKEY  " + b"\x00" * 32)


def test_bif_parse_and_read():
    payload = b"hello world resource"
    tile_block = struct.pack("<III", 0, 16, 32) * 2  # two 12-byte records
    bif = build_bif({"7": payload}, [tile_block])
    bf = BiffFile(bif)
    assert bf.num_files == 1
    assert bf.num_tilesets == 1
    assert bf.read_file(0) == payload
    block, entry = bf.tileset_block(0)
    assert entry.count == 2
    assert entry.tile_size == 12
    assert struct.unpack_from("<III", block, 0) == (0, 16, 32)


def test_bif_bad_signature():
    with pytest.raises(FormatError):
        _ = BiffFile(b"BIFFV2  " + b"\x00" * 32)
