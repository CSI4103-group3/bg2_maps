import pytest

from bg2maps.store import find_default_install


@pytest.fixture(scope="session")
def install_dir():
    p = find_default_install()
    assert p is not None, "BG2 install not found (set $BG2_INSTALL)"
    return p
