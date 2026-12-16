"""nuPlan example: the cplan planners as a nuPlan planner (closed-loop simulation).

Part of the nuPlan example in `examples/nuplan/` (not installed with cplan; put `examples/nuplan` on `PYTHONPATH`, as
`examples/nuplan/run_nuplan.py` does). Dependencies: nuplan-devkit v1.2 and tuplan_garage (see
`examples/nuplan/README.md`, which installs cplan into the devkit's own environment).

The package consists of these modules:

- [`adapter`][cplan_nuplan.adapter]: [`ClassicalNuPlanPlanner`][cplan_nuplan.adapter.ClassicalNuPlanPlanner], a nuPlan
  `AbstractPlanner` running any cplan planner (needs nuplan-devkit + tuplan_garage).
- [`presets`][cplan_nuplan.presets]: the 16 frozen planner configs
  (`examples/nuplan/configs/planner/classical_*_final.yaml`) and
  [`build_planner()`][cplan_nuplan.presets.build_planner] (OmegaConf / hydra or PyYAML; the planner itself needs the
  devkit).
- [`map_raster`][cplan_nuplan.map_raster]: HD map -> PerceptionFrame masks (devkit map API, shapely).
- [`frames`][cplan_nuplan.frames]: frame transforms and rasterisation helpers (numpy; OpenCV only for
  [`draw_polylines`][cplan_nuplan.frames.draw_polylines]).
- [`trajectory`][cplan_nuplan.trajectory]: 6 waypoints -> dense nuPlan states (numpy, scipy).
- [`oracle`][cplan_nuplan.oracle]: diagnostic oracle planners inside the adapter (never a benchmark entry; needs the
  devkit).

The path source `"route"` that follows the route centreline the adapter puts into `frame.extra` is part of the core
package ([`cplan.route`][cplan.route]).

Frames: nuPlan's global frame (x east, y north, heading counter-clockwise from +x) is converted to cplan's ego
frame (origin on the rear axle, x right, y forward, metres) and back; see [`cplan_nuplan.frames`][cplan_nuplan.frames].
Environment variables: `CPLAN_NUPLAN_CONFIGS` (preset directory, [`cplan_nuplan.presets`][cplan_nuplan.presets]); the
devkit itself reads `NUPLAN_MAPS_ROOT` etc.

This `__init__` imports nothing, so the numpy-only modules work without the devkit.
"""
