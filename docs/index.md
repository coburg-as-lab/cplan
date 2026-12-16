# cplan: classical motion planners behind one interface

cplan is a Python library of classical motion planners for automated driving: grid A*, Hybrid A*,
RRT*, a Frenet lattice, s-t speed planning, the dynamic window approach and nonlinear trajectory
optimisation. They all read the same input, a `PerceptionFrame` (tracked agents with forecasts, BEV
maps, ego state, navigation command), and return the same output, a `PlanOutput` (six waypoints over
3 s). Any data source that can fill a `PerceptionFrame` can run every planner, so planning methods
can be compared under identical inputs. Two complete examples connect it to **nuScenes** (open loop on
perception dumps, with an exact replica of UniAD's planning metric) and **nuPlan** (closed-loop
simulation).

![Plans of five cplan planners on one synthetic scene (a road curving left, a car parked half in the ego lane, an oncoming car) and their speed over time](assets/overview.png)

*Five planners on one synthetic `PerceptionFrame` and their speed over the 3 s plan: one brakes
behind the parked car, one slows down, two overtake at different speeds while the oncoming car is still
far away; the constant-velocity baseline drives into the parked car (X: ego box overlaps its box).*

## Features

- **One interface for every planner**: a `PerceptionFrame` in, a `PlanOutput` out, in one ego frame
  (x right, y forward, metres); the output can be scored by the same metric for every planner.
- **Composable planners**: any path source (where to drive) with any trajectory planner (how to drive
  along it), named `"<source>+<trajectory>"`: 5 x 5 combinations plus stand-alone planners and
  baselines.
- **Forecast ablation built in**: a `cv:` prefix replaces the agents' forecasts and future occupancy
  by constant-velocity extrapolation.
- **Every number is a parameter**: each planner has a `Params` dataclass with documented defaults,
  overridable per call (`src.` / `traj.` / `goal.` prefixes for composites).
- **Failures are flagged, not raised**: planners return a fallback plan with `info["fallback"]`;
  only misconfiguration raises.
- **Reproducible presets**: the frozen nuScenes and nuPlan configurations of the published results
  ship with the examples.

## Install

Python 3.9-3.11, Linux.

```bash
git clone https://github.com/coburg-as-lab/cplan.git && cd cplan
pip install -e .            # core: numpy, scipy, numba, casadi, opencv-python-headless
pip install -e ".[dev]"     # + pytest, ruff, pre-commit
```

Extras: `nuscenes` (metric of the nuScenes example), `docs` (documentation site and figures), `dev`.
The nuPlan example runs in nuplan-devkit's own environment ([install](examples/nuplan.md#requirements)).
Details: [Getting started](getting_started.md).

## Quick start

A straight road with a parked car ahead:

```python
import numpy as np

from cplan.interface import Agents, PerceptionFrame
from cplan.planners import get_planner

# One parked car 25 m ahead, slightly right of the ego (x right, y forward, metres)
agents = Agents(
    xy=np.array([[1.0, 25.0]]),
    size=np.array([[4.5, 1.9]]),
    yaw=np.array([np.pi / 2]),
    vel=np.zeros((1, 2)),
    labels=np.array([0]),
    scores=np.array([0.9]),
    forecasts=np.tile([1.0, 25.0], (1, 1, 12, 1)),
    mode_probs=np.ones((1, 1)),
)
drivable = np.zeros((200, 200), bool)
drivable[:, 90:111] = True  # straight road, |x| <~ 5 m (0.512 m cells)
frame = PerceptionFrame(
    token="demo",
    scene="demo",
    index=0,
    command=2,
    ego_speed=8.0,
    ego_accel=0.0,
    ego_yaw_rate=0.0,
    agents=agents,
    occupancy=np.zeros((5, 200, 200), bool),
    drivable=drivable,
    lanes=np.zeros((3, 200, 200), bool),
    uniad_plan=np.zeros((6, 2)),
    uniad_plan_pre_optim=np.zeros((6, 2)),
)

for name in ["astar+lattice", "refline+st", "cv:hybrid_astar+optim"]:
    out = get_planner(name).plan(frame)  # "<path source>+<trajectory planner>"
    print(name, out.traj.round(2).tolist())  # (6, 2) waypoints at t = 0.5 ... 3 s
```

No dataset at hand? `python examples/nuscenes/open_loop.py --synthetic` runs a nuScenes preset with
UniAD's metric on a generated scene (needs the `nuscenes` extra).

## The interface at a glance

```mermaid
flowchart LR
    A["nuScenes example<br/>perception dumps (.npz)"] --> F
    B["nuPlan example<br/>tracks, HD map, route"] --> F
    C["your adapter"] --> F
    F["PerceptionFrame<br/>agents + forecasts, occupancy,<br/>drivable / lane masks,<br/>ego state, command"] --> G
    subgraph P ["planner = path source + trajectory planner"]
        G["shared goal"] --> S["path source<br/>(geometry)"] --> T["trajectory planner<br/>(timing)"]
    end
    T --> O["PlanOutput<br/>traj: 6 waypoints at 0.5 ... 3 s,<br/>info: diagnostics"]
```

| | type | content |
|---|---|---|
| input | `cplan.interface.PerceptionFrame` | `agents` (boxes, velocities, classes, scores, multi-modal forecasts over 6 s), `occupancy` (predicted vehicle occupancy, 0-2 s), `drivable` and `lanes` (200 x 200 BEV masks), `ego_speed` / `ego_accel` / `ego_yaw_rate`, `command` (0 right, 1 left, 2 straight), adapter-specific `extra` |
| output | `cplan.interface.PlanOutput` | `traj`: (6, 2) waypoints at t = 0.5 ... 3 s; `info`: diagnostics |
| frame | | ego frame at the current time: origin at the planned point, **x right, y forward**, metres; yaw from +x |

Writing your own adapter: per step, transform your data into the planning frame, fill a
`PerceptionFrame`, call `planner.plan(frame)` and transform `out.traj` back. Call `planner.reset()` at
every scenario start, keep frames 0.5 s apart per planner instance and set your vehicle's footprint
with `cplan.vehicle.use_ego_vehicle(...)`. Checklist and a longer sample:
[Interface](interface.md#writing-an-adapter).

## Planners

A planner is a path source (where to drive, geometry only) followed by a trajectory planner (how to
drive along or around that path in time), named `"<source>+<trajectory>"`, e.g. `"astar+lattice"` or
`"route+st"`. The search-based path sources all aim at one shared goal per frame, so they are
compared on the same intent.

| path source | | trajectory planner | |
|---|---|---|---|
| `refline` | reference line fitted into the drivable mask | `speed` | speed and curve limits, stop points |
| `route` | route centreline given by the adapter (`frame.extra`) | `st` | s-t search: dynamic programming + smoothing |
| `astar` | grid A* with soft costs | `lattice` | Frenet lattice (Werling et al.) |
| `hybrid_astar` | Hybrid A* with bicycle primitives | `optim` | multiple-shooting NLP (CasADi / IPOPT) |
| `rrt_star` | RRT* with turning-radius constraint | `dwa` | dynamic window approach (Fox et al.) |

![Path source output (dashed path to the shared goal) and trajectory planner output (waypoints coloured by speed) for three combinations](assets/composition.png)

`lattice`, `optim`, `dwa`, `astar`, `hybrid_astar` and `rrt_star` also exist as stand-alone planners
with their own goal logic. Baselines: `constant_velocity`, and `uniad` / `uniad_pre_optim` (the
perception model's own plan, if the frame carries one). A `cv:` prefix works with every planner. All
25 combinations on the scene above: [gallery](planners.md#all-combinations-on-one-scene); methods
and parameters: [Planners](planners.md).

## Examples

| example | mode | perception | how to run |
|---|---|---|---|
| [nuScenes](examples/nuscenes.md) | open loop | your perception dumps in a documented `.npz` format (published: UniAD v2.0) | `examples/nuscenes/run_planner.py`; `examples/nuscenes/open_loop.py --synthetic` needs no data |
| [nuPlan](examples/nuplan.md) | closed loop | ground truth, HD map, PDM-Closed's route | `examples/nuplan/run_nuplan.py` (nuplan-devkit, tuPlan garage), 16 frozen presets |

## Results

Selected results with the shipped presets ([full tables and reproduction notes](results.md)):

- **nuScenes val, open loop on UniAD v2.0 perception** (UniAD metric, averages over 1 / 2 / 3 s):
  `refline+lattice` L2 0.735 m at 0.753 % collisions, `hybrid_astar+lattice` 0.783 m at 0.366 %,
  UniAD's own plan 0.947 m at 0.277 %. The nuScenes example reproduces these rows bit for bit from
  perception dumps in its documented format (cplan does not produce the dumps).
- **NAVSIM v2 navhard_two_stage** (privileged inputs, EPDMS): `route+lattice` 48.9 and the mean of
  all 16 nuPlan presets 33.9, vs 53.7 for PDM-Closed in the same setup (the NAVSIM agent is not part
  of this repository).

## Where to go next

- [Getting started](getting_started.md): installation, extras, quick start, examples
- [Interface](interface.md): `PerceptionFrame`, frames and units, grids, composition, writing an adapter
- [Planners](planners.md): each planner's method and key parameters
- [Configuration](configuration.md): parameter overrides, presets, environment variables
- [Results](results.md) and [known limitations](known_limitations.md)
- Examples: [nuScenes](examples/nuscenes.md) (incl. the `.npz` frame format) and [nuPlan](examples/nuplan.md)
- [API reference](api/core.md), generated from the docstrings

## Contributing, citation, licence

Contributions are welcome, see [contributing](contributing.md) and the [changelog](changelog.md).

If you use cplan, please cite the repository:

```bibtex
@software{cplan,
  title  = {cplan: classical motion planners behind one interface},
  author = {{the cplan authors}},
  url    = {https://github.com/coburg-as-lab/cplan},
  year   = {2026},
  version = {0.1.0}
}
```

The examples build on nuPlan, tuPlan garage (PDM-Closed), NAVSIM, nuScenes and UniAD (whose planning
metric is replicated), and the planners on the original methods; please cite them when you use the
corresponding parts ([acknowledgements](acknowledgements.md)).

MIT licence.
