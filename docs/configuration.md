# Configuration

Every planner is configured by keyword overrides of its `Params` dataclass (defaults in the code,
see [planners.md](planners.md)). This page describes the preset files shipped with the two examples
and the options that matter most.

## Parameter overrides in Python

```python
from cplan.planners import get_planner

planner = get_planner(
    "route+lattice",
    **{
        "goal_mode": "own",  # Composite option (unprefixed)
        "src.blend_mode": "pose5",  # path source
        "traj.d_offsets": (-1.0, 0.0, 1.0),  # trajectory planner
        "traj.v_des_mode": "speed_limit",
    },
)
print(planner.params())  # every parameter, flattened with the same prefixes
```

Unknown keys raise `ValueError`, so a typo never silently falls back to a default.

## nuPlan presets (`examples/nuplan/configs/planner/`)

Hydra configs for `cplan_nuplan.adapter.ClassicalNuPlanPlanner` of the [nuPlan example](examples/nuplan.md),
found through `hydra.searchpath`. Structure:

```yaml
classical_route_lattice_final:            # = the Hydra config name (planner=classical_route_lattice_final)
  _target_: cplan_nuplan.adapter.ClassicalNuPlanPlanner
  _convert_: all
  planner_name: route+lattice             # any name get_planner accepts
  planner_params:                         # nested groups become "<group>.<param>"
    goal_mode: own
    src: {blend_mode: pose5, blend_dist: 13.4, blend_time: 1.44}
    traj: {v_des_mode: speed_limit, a_max: 2.0, ...}
  native_dense: true                      # everything else: adapter options
  time_advance: 0.2
  ...
```

### Files

| files | what |
|---|---|
| `classical_<source>_<traj>_final.yaml` (16) | **Frozen tuned presets**, one per path source x trajectory planner: `route`, `astar`, `hybrid_astar`, `rrt_star` x `lattice`, `st`, `dwa`, `optim`. The `route+optim` preset is `classical_optim_final.yaml`. |
| `classical_route_lattice.yaml` | the untuned base of `classical_route_lattice_final` (code defaults plus the nuPlan settings below), with a comment on every option; a starting point for new configs |

`cplan_nuplan.presets` lists, loads and builds them from Python (`list_presets`, `load_preset`,
`build_planner`); it reads `$CPLAN_NUPLAN_CONFIGS/planner` if set, else `examples/nuplan/configs/planner`.

How the `_final` presets were made: the parameters of an untuned base config were tuned with the official nuPlan
closed-loop score (non-reactive agents) on 84 scenarios from nuPlan **train** logs, the top
configurations were re-run on a disjoint set of 77 train-log scenarios, and the best of those was
frozen. Each file's header records the selection and both scores next to the untuned defaults. No
benchmark split (Val14, Test14, interPlan) was used for tuning.

### nuPlan settings shared by the presets

These are set in the presets (and the untuned base) because nuPlan differs from the nuScenes
setting the planner defaults were written for:

| option | where | why |
|---|---|---|
| `goal.source: route` (search sources), `goal_mode: own` (route source) | composite | goals and references from the route centreline instead of the map masks |
| `v_des_mode` / `cruise: speed_limit` | lattice, optim, dwa / st | desired speed from the lane speed limit (`speed_limit_scale` x limit) |
| `a_max: 2.0` | lattice, optim | nuPlan's comfort metric fails above about 2.4 m/s^2 |
| `src.blend_mode: pose` / `pose5` | route source (with lattice, st, dwa) | the reference starts at the ego with its heading (stable path following) |
| `traj.d_offsets` without +-3.5 m | lattice | no lane changes into lanes the route does not use |
| `traj.kappa_check: arc` | lattice | curvature limit on 0.5 m chords (pulls away from standstill on curved routes) |
| `traj.offroad_mode: corners_soft` / `corners` | lattice, dwa | footprint corners kept inside the drivable area with a margin |
| `src.lead_corridor: reference` | astar, hybrid_astar, rrt_star | stopped vehicles in the ego's lane along the route are waited for, not avoided |
| `traj.drop_overlapping: false` | optim, dwa | do not drop agents whose circle cover touches the ego (queued traffic) |
| `traj.vref_mode: idm`, `traj.drv_check: corners` | optim | IDM speed reference behind the leader; footprint corners in the drivable hinge |
| `traj.velocity_norm: window`, `goal_mode: end`, `path_eval: arclength`, `v_curve: true` | dwa | velocity term normalised over the window, goal ahead of each candidate, path term over arc length, curve speed limit |
| `traj.vref_ramp: true` | st (`route+st` only) | reachable speed target (no crawl on curved starts) |
| `loop_route_fix: true` | adapter | routes of looping missions start at the ego's roadblock |

### Adapter options

The adapter options with the largest effect (full list with comments in
`ClassicalNuPlanPlanner.__init__`):

| option | default | meaning |
|---|---|---|
| `horizon`, `sample_dt` | 8.0, 0.1 | output trajectory length and spacing (the plan covers 3 s, then constant speed along the final heading) |
| `replan_every` | 1 | plan every k-th simulation step |
| `native_dense` | false | output the planner's own dense trajectory (lattice polynomials, optim's integrated solution) instead of a spline through the 6 waypoints |
| `time_advance`, `time_advance_mode` | 0.0, `full` | controller-lag compensation: the output at t is the plan at t + `time_advance`; `lateral` advances heading / curvature only |
| `speed_limit_scale`, `speed_limit_fallback` | 1.0, 15.0 | desired speed = scale x lane limit; m/s for lanes without a limit |
| `agent_radius`, `reach_filter`, `reach_margin` | 80, true, 3.0 | which tracked objects enter the frame |
| `ignore_collided`, `drop_followers` | true, true | as PDM-Closed: ignore tracks that once overlapped the ego; drop agents behind the rear bumper in the ego's corridor |
| `red_lights` (+ `tl_*`) | true | red lane connectors on the route become stopped virtual boxes at the stop line |
| `start_mode` | `measured` | `plan_lon` / `plan_full`: trajectory stitching from the previous output; `route`: start on the route centreline |
| `drivable_layers` | `drivable_area` | `navsim`: the map layers NAVSIM's scorer treats as drivable (for NAVSIM-style scoring) |
| `yaw_rate_from_steering` | false | diagnostics with nuPlan's perfect-tracking controller (which reports zero angular velocity) |

## nuScenes presets (`examples/nuscenes/nuscenes_presets.json`)

Planner parameters of the nuScenes validation runs (90 entries) of the [nuScenes example](examples/nuscenes.md),
used by `examples/nuscenes/run_planner.py --preset TAG` and `examples/nuscenes/open_loop.py`. They are plain
`get_planner` arguments, so they work in any adapter:

```json
{"description": "...", "runs": [{"tag": "final_refline_lattice_lambda1_r4", "planner": "refline+lattice",
  "params": {"traj.k_d": 0.29, "...": "..."}, "kind": "lambda1", "round": "round4b", "main": true}]}
```

| field | meaning |
|---|---|
| `tag` | name of the entry (`--preset TAG`) |
| `planner`, `params` | arguments of `cplan.planners.get_planner` |
| `kind` | `default` (untuned code defaults), `lambda1` / `lambda4` (tuned with collision weight 1 / 4), `cv_ablation` (same parameters with the `cv:` prefix, constant-velocity forecasts) |
| `round` | selection round; round 4 re-selected the lattice combinations after `traj.v_des_min` was added (their earlier `lambda1` entries are superseded) |
| `main` | the one configuration per path source x trajectory planner used as the headline row (16 entries) |

The `lambda` entries were tuned on nuScenes **train** scenes with the objective
`J = L2_avg + lambda * collision_avg` (UniAD metric, L2 in m and collision in %); lambda = 1 was fixed
as the main configuration before any validation run.

Our HUGSIM closed-loop runs (results not reproducible with this repository) used the 16 `main` entries
unchanged, with the stand-alone `optim` (`final_optim_lambda1`) as `refline+optim`.

## Paths of the nuScenes example (`examples/nuscenes/paths.example.yaml`)

Template for the user path config of the nuScenes example (`cplan_nuscenes.paths`): copy it to
`~/.config/cplan/paths.yaml` or point `CPLAN_PATHS_CONFIG` at a copy. Keys `dump_dir` (perception
dumps) and `results_dir` (planner outputs). Command-line flags and the environment variables
`CPLAN_DUMP_DIR`, `CPLAN_RESULTS_DIR` take precedence; without any of them the scripts use `./dumps`
and `./results`. Relative paths in the file are relative to the file's directory; `~` and `$VARS`
are expanded. The planners themselves need no paths.

## Environment variables

| variable | used by |
|---|---|
| `CPLAN_DUMP_DIR`, `CPLAN_RESULTS_DIR`, `CPLAN_PATHS_CONFIG` | nuScenes example (`cplan_nuscenes.paths`) |
| `CPLAN_NUPLAN_CONFIGS` | preset directory of the nuPlan example (`cplan_nuplan.presets`) |
| `NUPLAN_DEVKIT_ROOT`, `NUPLAN_MAPS_ROOT`, `NUPLAN_MAP_VERSION`, `NUPLAN_DATA_ROOT`, `NUPLAN_EXP_ROOT` | nuPlan example (`examples/nuplan/run_nuplan.py`) and nuplan-devkit |

The `cplan` package itself reads no environment variables.
