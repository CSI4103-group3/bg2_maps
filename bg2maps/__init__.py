"""BG2 map extraction: chitin.key/BIFF parsing, background rendering, walkability grids.

This package is BG2-specific by design. Its output is the BG2-independent
``gridpath.map`` JSON format (see :mod:`gridpath.mapmodel`), which is the
contract with the pathfinding engine.
"""

from .area import AreaExtraction, extract_area
from .keyfile import KeyFile, RType
from .store import ResourceStore, VersionInfo, find_default_install

__all__ = [
    "AreaExtraction",
    "KeyFile",
    "RType",
    "ResourceStore",
    "VersionInfo",
    "extract_area",
    "find_default_install",
]
