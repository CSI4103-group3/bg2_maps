"""Resource store over a BG2 install directory.

Strictly read-only: the store never writes into the install tree. Extraction
outputs are written by callers to separate output directories.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import final

from gridpath.config import config_value

from .bif import BiffFile
from .errors import ResourceNotFoundError
from .keyfile import KeyFile, RType


@dataclass(frozen=True)
class VersionInfo:
    key_format: str  # "V1"
    edition: str  # "ee" | "legacy" | "unknown"
    num_bifs: int
    num_resources: int
    detail: str


@dataclass(frozen=True)
class TilesetBlock:
    name: str
    data: bytes  # raw TIS tile records (or a TIS V1 resource body)
    count: int
    tile_size: int


def find_default_install(explicit: str | Path | None = None) -> Path | None:
    """Locate a usable BG2 install directory.

    Precedence: explicit value (CLI ``--install``), ``$BG2_INSTALL``, then
    ``[game].install`` from config.toml. A candidate is only accepted if it
    contains ``chitin.key``; None when nothing usable is found.
    """
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env = os.environ.get("BG2_INSTALL")
    if env:
        candidates.append(Path(env))
    cfg_install = config_value("game", "install")
    if isinstance(cfg_install, str) and cfg_install:
        candidates.append(Path(cfg_install))
    for p in candidates:
        if (p / "chitin.key").is_file():
            return p
    return None


@final
class ResourceStore:
    """Read-only access to all resources of a BG2 install via chitin.key."""

    def __init__(self, install_dir: str | Path) -> None:
        self.install_dir = Path(install_dir)
        key_path = self.install_dir / "chitin.key"
        if not key_path.is_file():
            raise ResourceNotFoundError(f"chitin.key not found in {self.install_dir}")
        self.key = KeyFile(key_path.read_bytes())
        self._bif_cache: dict[int, BiffFile] = {}
        self.version = self._detect_version()

    def _detect_version(self) -> VersionInfo:
        if self.key.has_type(RType.PVRZ):
            edition, detail = "ee", "PVRZ resources present (BG2 EE PVRZ-based backgrounds)"
        elif self.key.has_type(RType.TIS):
            edition, detail = "legacy", "TIS resources without PVRZ pages (original BG2 layout)"
        else:
            edition, detail = "unknown", "no TIS/PVRZ resources found"
        return VersionInfo("V1", edition, self.key.num_bif, self.key.num_res, detail)

    def _bif(self, index: int) -> BiffFile:
        bif = self._bif_cache.get(index)
        if bif is None:
            entry = self.key.bifs[index]
            path = self.install_dir / entry.path
            if not path.is_file():
                raise ResourceNotFoundError(f"BIFF file missing from install: {path}")
            bif = BiffFile(path.read_bytes())
            self._bif_cache[index] = bif
        return bif

    def fetch(self, name: str, rtype: int) -> bytes:
        """Return the raw bytes of a normal (file-backed) resource."""
        entry = self.key.find(name, rtype)
        if entry is None:
            raise ResourceNotFoundError(f"resource {name!r} (type 0x{rtype:X}) not in chitin.key")
        bif = self._bif(entry.bif_index)
        return bif.read_file(entry.sub_index)

    def tileset_block(self, area_name: str) -> TilesetBlock:
        """Return the raw TIS tile-table block for an area (EE PVRZ layout)."""
        entry = self.key.find(area_name, RType.TIS)
        if entry is None:
            raise ResourceNotFoundError(f"no TIS resource for area {area_name!r}")
        tidx = (entry.sub_index >> 14) - 1
        bif = self._bif(entry.bif_index)
        block, ts_entry = bif.tileset_block(tidx)
        return TilesetBlock(area_name, block, ts_entry.count, ts_entry.tile_size)

    def list_areas(self) -> list[str]:
        return self.key.areas()
