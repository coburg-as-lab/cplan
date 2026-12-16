"""Data and output locations of the nuScenes example (run_planner.py, open_loop.py, cplan_nuscenes.data).

Part of the nuScenes example. Standard library only. Nothing here is needed by the planners themselves. Every
location is resolved in this order:

1. an explicit argument (the scripts' `--dump-dir` / `--results-dir` flags),
2. an environment variable: `CPLAN_DUMP_DIR`, `CPLAN_RESULTS_DIR`,
3. a user config file: `$CPLAN_PATHS_CONFIG` if set, else `~/.config/cplan/paths.yaml` if it exists
   (flat `key: value` lines with keys `dump_dir`, `results_dir`; see `examples/nuscenes/paths.example.yaml`;
   other keys are ignored),
4. defaults relative to the current working directory: `./dumps` and `./results`.

Relative paths in the config file are relative to the file's directory; `~` and `$VARS` are expanded.
The module attributes `DUMP_DIR` and `RESULTS_DIR` are resolved on first access and then kept (importing the
module never reads the environment or the config file); call [`dump_dir`][cplan_nuscenes.paths.dump_dir] or
[`results_dir`][cplan_nuscenes.paths.results_dir] to re-read the environment.

Environment variables: `CPLAN_DUMP_DIR`, `CPLAN_RESULTS_DIR`, `CPLAN_PATHS_CONFIG`.
"""

import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, "os.PathLike[str]"]

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
"""The nuScenes example's folder (`examples/nuscenes`: presets, path config template)."""

_ENV = {"dump_dir": "CPLAN_DUMP_DIR", "results_dir": "CPLAN_RESULTS_DIR"}
_DEFAULTS = {"dump_dir": "dumps", "results_dir": "results"}


def config_file() -> Optional[Path]:
    """Return the user path config file in effect.

    Returns:
        `$CPLAN_PATHS_CONFIG` if set, else `~/.config/cplan/paths.yaml` if it exists, else None.

    Raises:
        FileNotFoundError: If `CPLAN_PATHS_CONFIG` is set but names no file.
    """
    env = os.environ.get("CPLAN_PATHS_CONFIG")
    if env:
        p = Path(os.path.expandvars(env)).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"CPLAN_PATHS_CONFIG={env}: no such file")
        return p
    p = Path("~/.config/cplan/paths.yaml").expanduser()
    return p if p.is_file() else None


def load_config(path: Optional[PathLike] = None) -> dict[str, str]:
    """Parse a flat `key: value` path file (no PyYAML needed).

    `#` starts a comment, surrounding quotes are removed, empty values are skipped. Values are resolved
    as paths: `~` and `$VARS` expanded, relative paths taken relative to the file's directory.

    Args:
        path: Config file; None means [`config_file`][cplan_nuscenes.paths.config_file].

    Returns:
        Mapping from key to absolute path string; empty if there is no config file.

    Raises:
        FileNotFoundError: If `CPLAN_PATHS_CONFIG` names no file (when `path` is None).
    """
    path = Path(path) if path is not None else config_file()
    if path is None:
        return {}
    cfg = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, val = line.partition(":")
        val = val.strip().strip("'\"")
        if val:
            cfg[key.strip()] = str(_resolve(val, path.parent))
    return cfg


def _resolve(p: PathLike, base: Optional[Path] = None) -> Path:
    """Expand `$VARS` and `~` and make `p` absolute (relative to `base`, default the working directory)."""
    p = Path(os.path.expandvars(str(p))).expanduser()
    if not p.is_absolute():
        p = (base or Path.cwd()) / p
    return p.resolve()


def get_path(key: str, override: Optional[PathLike] = None) -> Path:
    """Resolve one location: argument, environment variable, config file, default (see the module docstring).

    Args:
        key: `"dump_dir"` or `"results_dir"`.
        override: Explicit path; wins over everything else when not None.

    Returns:
        Absolute path.

    Raises:
        KeyError: If `key` is unknown.
        FileNotFoundError: If `CPLAN_PATHS_CONFIG` names no file.
    """
    if key not in _ENV:
        raise KeyError(f"unknown path key {key!r}; known: {sorted(_ENV)}")
    if override is not None:
        return _resolve(override)
    env = os.environ.get(_ENV[key])
    if env:
        return _resolve(env)
    cfg = load_config()
    if key in cfg:
        return Path(cfg[key])
    return _resolve(_DEFAULTS[key])


def dump_dir(override: Optional[PathLike] = None) -> Path:
    """Return the directory of the perception dumps (`<dump_dir>/<split>/<scene>.npz`).

    Args:
        override: Explicit path (e.g. the `--dump-dir` flag); None means environment / config / `./dumps`.

    Returns:
        Absolute path.
    """
    return get_path("dump_dir", override)


def results_dir(override: Optional[PathLike] = None) -> Path:
    """Return the directory the scripts write planner results to.

    Args:
        override: Explicit path (e.g. the `--results-dir` flag); None means environment / config / `./results`.

    Returns:
        Absolute path.
    """
    return get_path("results_dir", override)


_LAZY = {"DUMP_DIR": dump_dir, "RESULTS_DIR": results_dir}


def __getattr__(name: str) -> Path:
    """Resolve `DUMP_DIR` / `RESULTS_DIR` on first access (a broken user config must not break the import)."""
    if name in _LAZY:
        value = _LAZY[name]()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
