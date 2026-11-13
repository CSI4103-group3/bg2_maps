from pathlib import Path

import pytest

from bg2maps.errors import ResourceNotFoundError
from bg2maps.keyfile import RType
from bg2maps.store import ResourceStore
from tests.helpers import make_synthetic_install


def test_store_fetch_and_version(tmp_path: Path):
    install = make_synthetic_install(tmp_path)
    store = ResourceStore(install)
    assert store.version.edition == "legacy"  # TIS present, no PVRZ resources
    assert store.fetch("AR0022", RType.ARE).startswith(b"ARE")
    block = store.tileset_block("AR0022")
    assert block.count == 1
    assert block.tile_size == 12
    assert store.list_areas() == ["AR0022"]


def test_store_missing_resource(tmp_path: Path):
    install = make_synthetic_install(tmp_path)
    store = ResourceStore(install)
    with pytest.raises(ResourceNotFoundError):
        _ = store.fetch("NOPE", RType.ARE)
    with pytest.raises(ResourceNotFoundError):
        _ = store.tileset_block("NOPE")


def test_store_missing_install():
    with pytest.raises(ResourceNotFoundError):
        _ = ResourceStore("/nonexistent/bg2/install")
