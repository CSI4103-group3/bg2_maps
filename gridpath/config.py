"""Project configuration: optional ``config.toml`` lookup and access.

The config file is looked up in the current working directory first, then in
the repository root (the directory containing this package). Relative paths
stored in the file resolve against the directory that contains the config
file. A missing file or key simply falls back to built-in defaults, so the
config stays optional; see ``config.example.toml`` for the documented keys.

Each consumer reads only its own keys (e.g. ``gridpath`` uses
``[paths].runs_dir``, ``bg2maps`` uses ``[game].install`` and
``[paths].maps_dir``), so this module itself stays BG2-independent.
"""

import tomllib
from pathlib import Path


def find_config() -> Path | None:
    """Locate ``config.toml`` (CWD first, then the repository root)."""
    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (Path.cwd() / "config.toml", repo_root / "config.toml"):
        if candidate.is_file():
            return candidate
    return None


def load_config() -> dict[str, object]:
    """Parse ``config.toml``; an empty dict when no config file exists."""
    path = find_config()
    if path is None:
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    return data if isinstance(data, dict) else {}


def config_value(section: str, key: str) -> object:
    """Read ``[section].key`` from the config; None when absent."""
    cfg = load_config()
    sec = cfg.get(section)
    return sec.get(key) if isinstance(sec, dict) else None


def configured_path(section: str, key: str, default: str) -> Path:
    """Read a path setting (e.g. ``[paths].maps_dir``); ``default`` when absent.

    Relative values resolve against the directory containing the config file
    (or the CWD when there is no config file).
    """
    value = config_value(section, key)
    if not isinstance(value, str) or not value:
        return Path(default)
    path = Path(value)
    if path.is_absolute():
        return path
    base = find_config()
    return (base.parent if base is not None else Path.cwd()) / path
