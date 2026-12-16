# Results

Selected published results with the configurations in this repository. Parameters were tuned on
training data only (nuScenes train scenes, nuPlan train logs); each evaluation was run once with
frozen settings. What the examples reproduce is stated with each table.

**nuScenes val, open loop on UniAD v2.0 perception** (6019 frames). UniAD metric: L2 averaged over
1 / 2 / 3 s, box collision rate averaged over 1 / 2 / 3 s. BEV-Planner metric ("Is Ego Status All You
Need?", CVPR 2024): collision of the real-size rotated ego box at any step (5119 frames with a full
future). Planner rows use the `main` (lambda = 1) entries of `examples/nuscenes/nuscenes_presets.json`.

| planner | L2 avg (m) | collision avg (%) | BEV-Planner collision (%) |
|---|---|---|---|
| UniAD (its own final plan) | 0.947 | 0.277 | 0.534 |
| constant velocity | 1.161 | 0.543 | 0.807 |
| `refline+lattice` | 0.735 | 0.753 | 0.137 |
| `hybrid_astar+lattice` | 0.783 | 0.366 | 0.182 |
| `optim` (stand-alone, own reference) | 0.893 | 0.797 | 0.267 |
| `refline+st` | 0.949 | 0.941 | 0.260 |
| `refline+dwa` | 1.273 | 1.119 | 0.527 |

UniAD's collision metric is coarse (one frame = 0.017 %, positions truncated to 0.5 m cells); treat
differences of a few hundredths as ties.

**NAVSIM v2 navhard_two_stage, EPDMS** (privileged inputs: ground-truth agents and HD map). The
`_final` nuPlan presets unchanged, run through the nuPlan adapter inside a NAVSIM agent; PDM-Closed
reproduced in the same setup. The NAVSIM agent is not part of this repository, so these rows cannot be
reproduced with it.

| planner | EPDMS |
|---|---|
| PDM-Closed | 53.7 |
| `route+lattice` | 48.9 |
| `astar+lattice` | 43.0 |
| `rrt_star+st` | 35.6 |
| `route+st` | 32.8 |
| `route+optim` | 31.8 |
| `route+dwa` | 30.4 |
| mean of all 16 presets | 33.9 |

Reproduction: the nuScenes rows and the full nuScenes table (all 16 path source x trajectory planner
combinations, default / lambda1 / lambda4 configurations and the `cv:` ablation) are reproduced bit for
bit by the [nuScenes example](examples/nuscenes.md) (`run_planner.py --preset`, UniAD metric columns)
from UniAD v2.0 perception dumps of nuScenes val in the documented `.npz` format; cplan does not produce
these dumps. The BEV-Planner collision column was computed with a separate evaluation script that is
not part of cplan. The 16 `classical_*_final.yaml` presets run unchanged in nuPlan through the
[nuPlan example](examples/nuplan.md).
