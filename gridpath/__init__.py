"""BG2-independent grid pathfinding engine and the ``gridpath.map`` format.

Nothing in this package knows about Infinity Engine files; it consumes the
JSON intermediate format produced by :mod:`bg2maps` (or any other source).
"""

from .algorithms import PathResult, find_path
from .mapmodel import FORMAT_NAME, FORMAT_VERSION, MapModel
from .movement import MovementModel

__all__ = ["FORMAT_NAME", "FORMAT_VERSION", "MapModel", "MovementModel", "PathResult", "find_path"]
