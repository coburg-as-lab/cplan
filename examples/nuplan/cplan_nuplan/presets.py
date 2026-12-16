"""Frozen nuPlan planner presets (`examples/nuplan/configs/planner/classical_*_final.yaml`).

Each preset is a nuPlan hydra planner config with one top-level key (= file stem) holding
`_target_: cplan_nuplan.adapter.ClassicalNuPlanPlanner` and its constructor arguments. Use them:

* in nuPlan's `run_simulation.py`: add `file://<checkout>/examples/nuplan/configs` to `hydra.searchpath` and pass
  `planner=classical_route_lattice_final` (see examples/nuplan/run_nuplan.py), or
* from Python: [`build_planner`][cplan_nuplan.presets.build_planner] (OmegaConf + hydra instantiate when available,
  as nuPlan's own runner does).

The preset directory is `$CPLAN_NUPLAN_CONFIGS/planner` if that variable is set, else `configs/planner`
next to this package (`examples/nuplan/configs/planner`).

Benchmark: nuPlan closed loop. Loading a preset needs OmegaConf (hydra) or PyYAML; building the
planner needs nuplan-devkit and tuplan_garage. See examples/nuplan/README.md for the installation.

Module constants: `SOURCES` (path sources) and `TRAJS` (trajectory planners) of the 4 x 4 preset grid.
"""

import copy
import importlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

SOURCES = ("route", "astar", "hybrid_astar", "rrt_star")
TRAJS = ("lattice", "optim", "st", "dwa")


def preset_dir() -> Path:
    """Return the directory holding the planner yamls (`$CPLAN_NUPLAN_CONFIGS/planner` or the checkout's)."""
    env = os.environ.get("CPLAN_NUPLAN_CONFIGS")
    root = Path(env).expanduser() if env else Path(__file__).resolve().parents[1] / "configs"
    return root / "planner"


def final_preset_names() -> list[str]:
    """List the names of the 16 frozen presets, path source x trajectory planner.

    Returns:
        `classical_<source>_<traj>_final` for every source in `SOURCES` and trajectory planner in
        `TRAJS`, grouped by trajectory planner; route+optim is named `classical_optim_final`.
    """
    out = []
    for traj in TRAJS:
        for src in SOURCES:
            out.append(
                "classical_optim_final" if (src, traj) == ("route", "optim") else f"classical_{src}_{traj}_final"
            )
    return out


def list_presets() -> list[str]:
    """List the names (file stems) of all planner yamls in [`preset_dir`][cplan_nuplan.presets.preset_dir], sorted."""
    return sorted(p.stem for p in preset_dir().glob("*.yaml"))


def preset_path(name: str) -> Path:
    """Return the path of a preset.

    Args:
        name: Preset name (e.g. `classical_route_lattice_final`) or the path of an existing `.yaml` file.

    Returns:
        Path of the yaml file.

    Raises:
        FileNotFoundError: If there is no such preset; the message lists the available ones.
    """
    p = Path(name)
    if p.suffix == ".yaml" and p.is_file():
        return p
    p = preset_dir() / f"{name}.yaml"
    if not p.is_file():
        raise FileNotFoundError(
            f"no planner preset {name!r} in {preset_dir()}; available: {list_presets()}. The presets live in the "
            "nuPlan example's configs/ (examples/nuplan/configs); elsewhere set CPLAN_NUPLAN_CONFIGS to a copy of it."
        )
    return p


def _deep_update(base: dict, over: Mapping) -> dict:
    """Merge `over` into `base` in place (nested dicts merged, other values deep-copied) and return `base`."""
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_preset(name: str) -> dict[str, Any]:
    """Load a preset's config as plain Python containers.

    Uses OmegaConf (what hydra uses; interpolations resolved) when installed, else PyYAML.

    Args:
        name: Preset name or yaml path ([`preset_path`][cplan_nuplan.presets.preset_path]).

    Returns:
        The mapping under the file's top-level key: `_target_`, `planner_name`, `planner_params` and the
        adapter options of [`cplan_nuplan.adapter.ClassicalNuPlanPlanner`][cplan_nuplan.adapter.ClassicalNuPlanPlanner].

    Raises:
        FileNotFoundError: If the preset does not exist.
        ImportError: If neither OmegaConf nor PyYAML is installed.
        ValueError: If the file does not have exactly one top-level key.

    Example:
        Inspect a preset's planner and options:

        ```python
        cfg = load_preset("classical_route_lattice_final")
        print(cfg["planner_name"], cfg["planner_params"])
        ```
    """
    path = preset_path(name)
    try:
        from omegaconf import OmegaConf
    except ImportError:
        OmegaConf = None
    if OmegaConf is not None:
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    else:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("loading presets needs omegaconf (hydra) or PyYAML") from e
        cfg = yaml.safe_load(path.read_text())
    if len(cfg) != 1:
        raise ValueError(f"{path}: expected one top-level key, got {list(cfg)}")
    return next(iter(cfg.values()))


def build_planner(name: str, overrides: Optional[Mapping[str, Any]] = None, use_hydra: bool = True):
    """Instantiate a preset's planner (`ClassicalNuPlanPlanner`), optionally with overrides.

    Without overrides and with hydra installed this is exactly `hydra.utils.instantiate(OmegaConf.load(path)[key])`,
    what nuPlan does. Otherwise the config is loaded with [`load_preset`][cplan_nuplan.presets.load_preset],
    the overrides are merged in and the result is instantiated with hydra, or, without hydra (or with
    `use_hydra=False`), by importing `_target_` and calling it with the remaining keys.

    Args:
        name: Preset name or yaml path ([`preset_path`][cplan_nuplan.presets.preset_path]).
        overrides: Nested mapping merged into the preset, e.g. `{"native_dense": True,
            "planner_params": {"traj": {"k_d": 0.2}}}`.
        use_hydra: Instantiate with hydra when it is installed.

    Returns:
        The planner instance (a nuPlan AbstractPlanner).

    Raises:
        FileNotFoundError: If the preset does not exist.
        ImportError: If nuplan-devkit or tuplan_garage is missing (raised by
            [`cplan_nuplan.adapter`][cplan_nuplan.adapter]; hydra wraps it and the adapter's own errors in its
            instantiation exception), or if neither OmegaConf nor PyYAML is installed.

    Example:
        Build a preset with a lower desired speed and use it as a nuPlan planner:

        ```python
        from cplan_nuplan.presets import build_planner

        planner = build_planner("classical_route_lattice_final", {"speed_limit_scale": 0.7})
        planner.initialize(initialization)  # nuPlan PlannerInitialization
        trajectory = planner.compute_planner_trajectory(current_input)  # nuPlan PlannerInput
        ```
    """
    if overrides is None and use_hydra:
        try:
            from hydra.utils import instantiate
            from omegaconf import OmegaConf
        except ImportError:
            pass
        else:
            cfg = OmegaConf.load(preset_path(name))
            return instantiate(cfg[next(iter(cfg))])
    cfg = load_preset(name)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    if use_hydra:
        try:
            from hydra.utils import instantiate
            from omegaconf import OmegaConf
        except ImportError:
            pass
        else:
            return instantiate(OmegaConf.create(cfg))
    cfg = dict(cfg)
    target = cfg.pop("_target_")
    cfg.pop("_convert_", None)
    mod, _, cls = target.rpartition(".")
    return getattr(importlib.import_module(mod), cls)(**cfg)
