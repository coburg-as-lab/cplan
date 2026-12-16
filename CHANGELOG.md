# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

Planner outputs are unchanged for every valid configuration.

### Fixed

- `get_planner`: unknown `goal.*` parameters raise `ValueError` (was `TypeError`); unknown planner, path
  source and trajectory planner names raise `KeyError` listing the known names.
- An unknown `dwa` `offroad_mode` or `optim` `select_offroad` raises `ConfigurationError` instead of
  producing braking fallback plans; `rrt_star` rejects `speed_target` values other than `"current"` and
  `"v_max"`.
- nuScenes example: a `CPLAN_PATHS_CONFIG` naming a missing file no longer breaks
  `import cplan_nuscenes.data` (`DUMP_DIR` / `RESULTS_DIR` are resolved on first access);
  `load_scene` closes the `.npz` file; `open_loop.py` reports an unknown preset or a missing dump as a
  usage error and removes the temporary directory of `--synthetic`.

### Changed

- Packaging: SPDX licence expression (`license = "MIT"`, setuptools >= 77); the `dev` extra includes
  PyYAML.

## [0.1.0] - 2026-12-14

First public release.

### Added

- One planner interface: `PerceptionFrame` in, `PlanOutput` out (`cplan.interface`; one frame: x right,
  y forward; 6 waypoints at 0.5 s), with the BEV grid conventions and `FrameGT` for evaluation.
- Path sources `refline`, `route` (`cplan.route`: a route centreline given by the adapter), `astar`,
  `hybrid_astar`, `rrt_star` and trajectory planners `speed`, `st`, `lattice`, `optim`, `dwa`, freely
  composable as `"<source>+<trajectory>"`, plus stand-alone `lattice`, `optim`, `dwa`, `astar`,
  `hybrid_astar`, `rrt_star` and the baselines `constant_velocity`, `uniad`, `uniad_pre_optim` (the
  perception model's own plan carried in the frame).
- `cv:` prefix for constant-velocity agent predictions.
- Switchable ego vehicle (`cplan.vehicle.use_ego_vehicle`).
- nuScenes example (`examples/nuscenes`): open loop on perception dumps in a documented `.npz` frame
  format (`cplan_nuscenes.data`), an exact replica of UniAD's planning metric (`cplan_nuscenes.eval`),
  `run_planner.py`, `open_loop.py` (also on a synthetic scene) and the 90 presets
  `nuscenes_presets.json`; path configuration by flags, environment variables or
  `~/.config/cplan/paths.yaml`.
- nuPlan example (`examples/nuplan`): adapter `cplan_nuplan.adapter.ClassicalNuPlanPlanner` (a nuPlan
  `AbstractPlanner`), 16 frozen tuned presets `configs/planner/classical_*_final.yaml`,
  `cplan_nuplan.presets` (list / load / build), `run_nuplan.py` and `build_preset.py`.
- Documentation site (mkdocs-material + mkdocstrings, `mkdocs.yml`) with the interface, user guide,
  example pages, API reference generated from the Google-style docstrings and a list of known
  limitations.
- Packaging (`pyproject.toml` with extras `nuscenes`, `docs`, `dev`; the nuPlan example has a tested install recipe for nuplan-devkit's own environment instead of an extra), CI (ruff + pytest of the
  core and the nuScenes example on Python 3.9-3.11, strict docs build), pre-commit configuration, unit
  and integration tests.
