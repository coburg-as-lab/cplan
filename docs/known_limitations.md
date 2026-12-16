# Known limitations

This page lists current behaviour that users may not expect. Most items are kept on purpose: the
defaults and presets reproduce the published results bit for bit, so behaviour changes go behind new
options rather than into the defaults (see [contributing](contributing.md)).

## Method limitations

- **Short horizon, soft constraints.** Plans cover 3 s (6 waypoints at 0.5 s). The lattice and ST
  planners check collisions up to `check_horizon` / `t_plan` (up to 4 s); `optim` has soft costs only
  (no hard clearance or drivable constraints) and no terminal condition, so conflicts beyond the
  horizon are seen late.
- **Constant-velocity forecasts in the nuPlan example.** The adapter predicts every agent at constant
  velocity (one mode). Crossing pedestrians and oncoming vehicles are extrapolated through a waiting
  ego, so stopping candidates can look as unsafe as driving on.
- **Circle-cover collision model.** Vehicles are covered by circles along their length; the covers
  reach beyond the bumpers (about 0.5-0.75 m for nuPlan's Pacifica). Queued or adjacent traffic can
  register as a conflict at standstill, and the ego stops further behind a lead vehicle than a box
  model would.
- **Corner cutting of the search path sources.** `astar`, `hybrid_astar` and `rrt_star` minimise
  path length to a goal 10-50 m ahead. In curves the path cuts across the inside of the road; on nuPlan,
  whose drivable area includes oncoming lanes, this lowers driving-direction compliance compared with
  the `route` source.
- **Tracking lag in nuPlan.** nuPlan's LQR tracker follows curvature changes with a lag; the presets
  partly compensate with `time_advance` and `native_dense`.
- **Run time.** Planners are CPU-only and single-threaded. `optim` solves several NLPs per plan (a
  few hundred ms), more than nuPlan's 0.1 s step; nuPlan does not enforce real time.
- **No HD map on nuScenes.** The `refline` source and the stand-alone goal logic work from
  the perception model's BEV masks and the driving command only; in turns the mask-based reference line is not more
  accurate than the current yaw-rate arc.

## Behaviour quirks

Planners:

- `rrt_star` (stand-alone): `speed_target="v_max"` raises the speed cap to `v_max` but keeps cruising
  at `max(v0, 5 m/s)`, so it does not accelerate to `v_max`.
- `astar`: if the ego speed or yaw rate is NaN, no lead vehicle is detected (no error).
- `optim` warm start (`warm_start=True`) shifts the previous solution by 0.5 s regardless of the
  replanning period; with 0.1 s replanning (nuPlan) the initial guess is ahead of the current state.
  The nuPlan presets disable the warm start.
- `lattice` (stand-alone): `ref_turn_deg` and `ref_straight_max_deg` have no effect, because the
  reference-line rule they belong to (`cmd_rule="heading"`) cannot be selected through the lattice's
  parameters.
- `lattice` lead following uses the agent's most likely forecast mode, also with `coll_modes="all"`.

nuPlan example (adapter):

- The `stitched` counter in the adapter's per-scenario summary counts every non-measured start
  state, not only lateral stitching.
- If the fast map path is not available (a map object other than nuPlan's `NuPlanMap`), the drivable
  raster falls back to the public map API with the layers ROADBLOCK, ROADBLOCK_CONNECTOR and
  CARPARK_AREA and ignores `drivable_margin` / `drivable_layers`.
- A few option checks in `cplan_nuplan.oracle` and `cplan_nuplan.map_raster` use `assert` and are
  skipped under `python -O`.

## External dependencies

- **nuplan-devkit v1.2 and tuPlan garage** are not on PyPI in the required versions and are not
  in any extra. The devkit must be an editable checkout (a non-editable install lacks its Hydra yaml
  configs), and its own installation guide no longer works as written (pip 24.1 and later reject
  the metadata of the pre-release omegaconf it needs; its unpinned requirements have drifted), so
  the [nuPlan example](examples/nuplan.md#requirements) resolves its requirements as of its release
  with uv. tuPlan garage requires `nuplan-devkit==1.2.2`, while the devkit's v1.2 tag reports 1.2.0,
  and a non-editable install of it ships only its top-level package, so it is installed as an
  editable clone with `--no-deps`.
- **opencv-python and opencv-python-headless** both install the `cv2` package; with both in one
  environment `cv2` can fail to import. The nuplan-devkit requirements bring opencv-python 4.5.1.48
  and cplan depends on opencv-python-headless, so cplan goes into the devkit environment with
  `--no-deps`. That also keeps the devkit's numpy 1.23.4 (installing cplan with its dependencies can
  upgrade numpy to 2.x and break the devkit).
- **Perception for the nuScenes example** is not produced by cplan: you export your model's outputs
  into the documented `.npz` format ([nuScenes example](examples/nuscenes.md#perception-dump-format)).
  The published nuScenes numbers need UniAD v2.0's outputs on nuScenes val in that format.
- **OpenCV version and exact reproduction.** `rrt_star` (its obstacle raster) and the `cv:` predictions
  (`cplan.predict`) rasterise polygons with `cv2.fillPoly`, whose output changed in
  opencv-python-headless 4.11. The published nuScenes numbers were produced with OpenCV 4.8; 4.8 to
  4.10 give bit-identical plans, 4.11 and later change a few frames (nuScenes val,
  `final_rrt_star_st_lambda1`: 71 of 6019 plans, 3 s collision 0.914 % -> 0.930 %, 3 s L2 2.132 ->
  2.133 m). cplan therefore requires `opencv-python-headless<4.11` (4.10 also works with numpy 2);
  an environment that already has a newer OpenCV (for example through another package) will not
  reproduce those frames exactly.
- The examples (`examples/nuscenes`, `examples/nuplan`), including their presets, live in the source
  checkout, not in the installed package; use them from a checkout (or set `CPLAN_NUPLAN_CONFIGS` and
  pass preset files explicitly).
