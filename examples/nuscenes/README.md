# nuScenes example: open loop on perception dumps

This example runs cplan planners open loop on stored perception frames of nuScenes scenes and scores
the plans with an exact replica of UniAD's planning metric. It is the setting of the published
nuScenes results (UniAD v2.0 perception on nuScenes val). cplan does not run a perception model: you
export your model's outputs once into the `.npz` format below, then run any planner on them.

| file | what |
|---|---|
| `cplan_nuscenes/data.py` | the `.npz` loader: `load_scene`, `iter_frames`, `frame_from_arrays`, synthetic dumps |
| `cplan_nuscenes/eval.py` | `UniADMetric`: UniAD's open-loop metric (L2, box collision) and STP-3 L2 |
| `cplan_nuscenes/paths.py` | dump / result locations (flags, `CPLAN_DUMP_DIR`, `CPLAN_RESULTS_DIR`, user config) |
| `run_planner.py` | command line: a planner or preset on a split, metrics and saved plans |
| `open_loop.py` | minimal example; `--synthetic` runs without any data |
| `nuscenes_presets.json` | the 90 planner configurations of the nuScenes runs (16 `main` entries) |
| `paths.example.yaml` | template of the user path config |
| `tests/` | tests of this example (synthetic dumps, no data) |

## Setup

```bash
pip install -e ".[nuscenes]"   # from the repository root: cplan + scikit-image (for the metric)
python examples/nuscenes/open_loop.py --synthetic
```

`cplan_nuscenes` is not installed with cplan. The scripts here put `examples/nuscenes` on
`sys.path` themselves; to import it elsewhere, add `examples/nuscenes` to `PYTHONPATH`.

## Running

```bash
python examples/nuscenes/run_planner.py refline+lattice --split val --scenes scene-0016
python examples/nuscenes/run_planner.py astar+st --split train --n-scenes 50 --params '{"traj.margin": 0.5}'
python examples/nuscenes/run_planner.py --preset final_refline_lattice_lambda1_r4 --split val
```

`run_planner.py` reads `<dump_dir>/<split>/<scene>.npz`, prints the metric and saves the plans
(`<results_dir>/<planner>/<split>/<tag>.npz` plus a `.json` with the metrics) unless `--no-save`.
`--preset TAG` takes planner and parameters from `nuscenes_presets.json` (or `--preset-file`);
`--params` is applied on top. Without `--scenes` all files named `scene-NNNN.npz` of the split are used.

Locations are resolved in this order: the flags `--dump-dir` / `--results-dir`, the environment
variables `CPLAN_DUMP_DIR` / `CPLAN_RESULTS_DIR`, a user config file (`$CPLAN_PATHS_CONFIG`, else
`~/.config/cplan/paths.yaml`; template `paths.example.yaml`), and finally `./dumps` and `./results`.

Tune on train scenes; the presets were selected on train and evaluated once on val. With
`opencv-python-headless<4.11` (pinned by cplan) the plans of the published tables are reproduced bit
for bit from the same dumps.

## Perception dump format

One `.npz` file per scene (`numpy.savez_compressed` or `numpy.savez`), loaded with
`numpy.load(path)` and therefore **without pickle**: every array, including strings, must be a plain
numeric, boolean or unicode (`<U`) array, never an object array. Store strings as
`np.array("scene-0016")`.

### Files and keys

- Location: `<dump_dir>/<split>/<scene>.npz`, e.g. `dumps/val/scene-0016.npz`.
  `scene_files()` (used when no scenes are named) only lists files matching `scene-NNNN.npz`;
  other names work when passed explicitly.
- Scene keys: `meta/scene` (0-d unicode, the scene name) and `meta/n_frames` (0-d integer, number
  of frames).
- Frame keys: `"<k:03d>/<name>"` for frames k = 0 ... n_frames - 1 in temporal order, 0.5 s
  apart (nuScenes keyframes), e.g. `000/boxes`, `001/boxes`. Planners with memory (the `optim`
  warm start) assume consecutive frames 0.5 s apart.
- Any other key is ignored (e.g. `meta/checkpoint_sha256`, or the UniAD outputs `box_scores`,
  `track_ids`, `sdc_box`, `occ_ins`, `map_panoptic`, `gt_lane_masks`, `gt_lane_labels` that the
  published dumps also contain).

### Frame and grids

Every coordinate is in the **planning frame of that frame's time**: origin at the ego's planned
point, **x right, y forward**, metres; yaw in radians from +x, counter-clockwise (straight ahead =
pi/2). On nuScenes this is UniAD's lidar frame; the default ego footprint of the planners and of the
metric is the nuScenes Renault Zoe, 4.084 m x 1.85 m, box centre 0.5 m ahead of the origin
(`cplan.vehicle`).

Rasters are 200 x 200, **row = +y, column = +x**, on the grids of `cplan.interface` (cell (r, c) has
its centre at x = -half + (c + 0.5) res + ox, y = -half + (r + 0.5) res + oy):

| grid | `half`, `res`, `oy` | cell centres | used by |
|---|---|---|---|
| `OCC_GRID` | 50.25 m, 0.5 m, 0 | (idx - 100) x 0.5 m | `occ_pred` |
| `MAP_GRID` | 51.456 m, 0.512 m, 0 | (idx - 100) x 0.512 m | `map_drivable` |
| `LANE_GRID` | 51.2 m, 0.512 m, -0.96 m | x: (idx - 100) x 0.512 + 0.256 m, y: the same minus 0.96 m | `map_lanes` |

(The `LANE_GRID` offset reproduces UniAD's lane rasteriser, which draws around the rear axle, 0.96 m
behind the lidar.) `gt_occ` is read by the metric, which indexes it as UniAD's metric does:
column = int((x + 49.75) / 0.5), row = int((y + 49.75) / 0.5).

### Per-frame keys

N = number of tracked agents in the frame (may be 0), M = number of forecast modes (>= 1, the same
for all agents and the ego), T = 12 forecast steps at t = 0.5, 1.0, ..., 6 s.

Planner input (`cplan_nuscenes.data.FRAME_KEYS`, plus `token`):

| key | shape, dtype | content | becomes |
|---|---|---|---|
| `token` | 0-d unicode | sample token (any unique id) | `frame.token` |
| `boxes` | (N, >= 9) float | per agent: x, y, z, length, width, height, yaw, vx, vy (centre x, y in m; yaw from +x; velocity in m/s); z and height are not read | `agents.xy` = [:, 0:2], `agents.size` = [:, 3:5], `agents.yaw` = [:, 6], `agents.vel` = [:, 7:9] |
| `box_labels` | (N,) int | class id, index into `cplan.interface.CLASSES` (0 car, 1 truck, 2 construction_vehicle, 3 bus, 4 trailer, 5 barrier, 6 motorcycle, 7 bicycle, 8 pedestrian, 9 traffic_cone) | `agents.labels` |
| `track_scores` | (N,) float | detection / track confidence in [0, 1] | `agents.scores` |
| `forecasts` | (N + 1, M, T, >= 2) float | rows 0 ... N - 1: future displacement of each agent's box centre **relative to its current centre** (x, y in [..., :2]; further channels, e.g. UniAD's Gaussian parameters, are ignored); row N: the ego's own forecast relative to the origin (only stored in `frame.extra`; fill with zeros if you have none) | `agents.forecasts` = centre + offset (absolute positions); `frame.extra["ego_forecast"]` |
| `forecast_scores` | (N + 1, M) float | unnormalised mode scores (logits), same row order; softmax over modes is applied when loading. Probabilities p can be stored as log(p) | `agents.mode_probs`; `frame.extra["ego_forecast_probs"]` |
| `can_bus` | (>= 14,) float | ego state; only [7] longitudinal acceleration (m/s^2), [12] yaw rate (rad/s, positive = turning left) and [13] forward speed (m/s) are read. UniAD's layout (nuScenes CAN bus as built by UniAD's dataset): [0:3] ego-to-global translation, [3:7] rotation quaternion, [7:10] acceleration, [10:13] rotation rate, [13:16] velocity, [16] / [17] yaw in rad / deg | `frame.ego_accel`, `frame.ego_yaw_rate`, `frame.ego_speed` |
| `command` | 0-d int | navigation command: 0 right, 1 left, 2 straight (nuScenes / UniAD: from the ground-truth future, x >= 2 m at the last valid step within 3 s = right, x <= -2 m = left) | `frame.command` |
| `occ_pred` | (5, 200, 200) bool | predicted **vehicle** occupancy at t = 0, 0.5, 1, 1.5, 2 s on `OCC_GRID` (all False if your model has none) | `frame.occupancy` |
| `map_drivable` | (200, 200) bool | drivable area on `MAP_GRID` | `frame.drivable` |
| `map_lanes` | (3, 200, 200) bool | lane dividers, pedestrian crossings, road contour (boundary) lines on `LANE_GRID` | `frame.lanes` |
| `uniad_plan` | (6, 2) float | the perception model's own final plan at t = 0.5 ... 3 s, if it has one; zeros otherwise. Read only by the baseline planner `uniad` | `frame.uniad_plan` |
| `uniad_plan_pre_optim` | (6, 2) float | the model's plan before post-processing (UniAD: before its collision optimizer); zeros otherwise. Read only by the baseline `uniad_pre_optim` | `frame.uniad_plan_pre_optim` |

Ground truth for the metric (`cplan_nuscenes.data.GT_KEYS`; never passed to planners, but required by
`load_scene`):

| key | shape, dtype | content | becomes |
|---|---|---|---|
| `gt_plan` | (6, >= 2) float | the ego's logged future positions at t = 0.5 ... 3 s in the current planning frame ([:, :2] is read; UniAD stores yaw as a third column) | `FrameGT.traj` |
| `gt_plan_mask` | (6, >= 1) float | validity per step: [:, 0] > 0 (0 after the end of the scene) | `FrameGT.mask` |
| `gt_occ` | (>= 7, 200, 200) bool | ground-truth **vehicle** occupancy at t = 0, 0.5, ..., 3 s; steps 1 ... 6 are read. Steps beyond the end of the scene must be **all True** (as UniAD fills them), so the metric skips them | `FrameGT.occ` |

Floats may be float32 or float64; `load_scene` converts agent, ego and plan arrays to float64 and
passes the boolean rasters through unchanged.

### Writing a dump

```python
import numpy as np

arrays = {"meta/scene": np.array("scene-0016"), "meta/n_frames": np.array(len(frames))}
for k, fr in enumerate(frames):  # fr: dict with the per-frame keys above, from your model
    arrays.update({f"{k:03d}/{name}": value for name, value in fr.items()})
np.savez_compressed("dumps/val/scene-0016.npz", **arrays)
```

`cplan_nuscenes.data.synthetic_frame_arrays(k)` returns one complete frame (keys, shapes and dtypes
as in the published UniAD dumps) to compare against, and `save_synthetic_scene(path)` writes a whole
synthetic scene. `load_scene(path)` raises `KeyError` for a missing key.

### Without files

`frame_from_arrays(g, scene, index, token)` is the per-frame conversion of `load_scene`; `g(name)`
returns the array of one planner-input key. A closed-loop client that has these arrays for its
current step can build the planner input directly:

```python
from cplan.planners import get_planner
from cplan_nuscenes.data import frame_from_arrays

planner = get_planner("refline+lattice")
planner.reset()  # once per scenario
frame = frame_from_arrays(step_arrays.__getitem__, "my_scenario", index=k, token=f"my_scenario/{k}")
waypoints = planner.plan(frame).traj  # (6, 2) at t = 0.5 ... 3 s, planning frame
```

## Metric

`cplan_nuscenes.eval.UniADMetric` is an exact numpy replica of UniAD's planning metric: L2 at 1 / 2 /
3 s and box collision rate against ground-truth occupancy, with UniAD's conventions (masked L2
divided by all frames; steps where the ground-truth path itself collides are skipped). Its
`compute()` also returns `L2_stp3`, the L2 convention used by VAD / SparseDrive / DiffusionDrive
tables (mean over the steps up to each horizon, frames with a complete ground truth only). Do not
compare numbers across the two conventions.

Two caveats of UniAD's metric that also hold for the replica: a single frame is 0.017 % of the
collision rate on val (6019 frames), and its box check truncates positions to cells, so plans with a
tiny negative lateral offset are scored half a cell further left.
