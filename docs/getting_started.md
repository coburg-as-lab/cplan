# Getting started

## Installation

cplan needs Python 3.9-3.11 on Linux. Install from a source checkout:

```bash
git clone https://github.com/coburg-as-lab/cplan.git && cd cplan
pip install -e .            # core planners
pip install -e ".[dev]"     # + pytest, ruff, pre-commit
```

Core dependencies: numpy, scipy, numba, casadi, opencv-python-headless.

| extra | for | adds |
|---|---|---|
| `nuscenes` | the nuScenes example's metric (`cplan_nuscenes.eval`) | scikit-image |
| `docs` | this documentation site and its figures | mkdocs, mkdocs-material, mkdocstrings, ruff, matplotlib |
| `dev` | development | pytest, ruff, pre-commit |

The examples in `examples/` are not part of the installed package: their scripts put their own
folder (`examples/nuscenes`, `examples/nuplan`) on the import path; add it to `PYTHONPATH` to import
`cplan_nuscenes` / `cplan_nuplan` from your own code. Datasets, simulators and perception models are
not installed by any extra. The nuPlan example has no extra: it runs in nuplan-devkit's own
environment, with cplan installed `--no-deps` ([nuPlan example](examples/nuplan.md#requirements)).

## Quick start

Plan on a synthetic frame, a straight road with a parked car ahead:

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

planner = get_planner("astar+lattice")  # "<path source>+<trajectory planner>"
out = planner.plan(frame)
print(out.traj)  # (6, 2) waypoints at t = 0.5 ... 3 s
```

`out.traj` holds the waypoints in the ego frame (x right, y forward, metres); `out.info` holds
diagnostics, including `fallback` with a reason whenever the planner had to fall back.

Parameters are keyword overrides of each planner's `Params` dataclass, prefixed `src.` / `traj.` /
`goal.` for composites:

```python
planner = get_planner("astar+lattice", **{"src.w_divider": 4.0, "traj.k_d": 0.5})
print(planner.params())  # every parameter with its current value
```

Any planner name works the same way: `"refline+optim"`, `"rrt_star+dwa"`, `"lattice"` (stand-alone),
`"cv:astar+st"` (constant-velocity predictions), ...

## Examples

| example | shows | needs |
|---|---|---|
| `python examples/nuscenes/open_loop.py --synthetic` | a nuScenes preset with UniAD's open-loop metric on a generated scene | `nuscenes` extra |
| `python examples/nuscenes/open_loop.py --dump-dir <dumps> --split val --scenes scene-0016` | the same on your perception dumps ([format](examples/nuscenes.md#perception-dump-format)) | dumps |
| `python examples/nuscenes/run_planner.py --preset final_refline_lattice_lambda1_r4 --split val` | the full open-loop command line (metrics, saved plans) | dumps, `nuscenes` extra |
| `python examples/nuplan/build_preset.py classical_route_lattice_final` | building a frozen nuPlan preset as a nuPlan planner | nuplan-devkit, tuPlan garage ([install](examples/nuplan.md#requirements)) |
| `python examples/nuplan/run_nuplan.py classical_route_lattice_final` | nuPlan closed-loop simulation with a preset | nuPlan devkit and data |

## Documentation and figures

```bash
pip install -e ".[docs]"
mkdocs serve                          # this site with the API reference, live preview
python docs/figures/make_figures.py   # regenerates docs/assets/*.png
```

The figures are planner outputs on a synthetic scene built in `docs/figures/make_figures.py` with
cplan's public API (a road curving left, a car parked half in the ego lane, an oncoming car). No
dataset is needed and the run is deterministic, so the PNGs only change when the planners do; the
script also prints a summary of every plan. The road is drawn from the curves the script rasterises into
the frame's drivable and lane masks (the planners see those 0.5 m masks); the X in the overview marks the
first waypoint at which the ego box overlaps an agent's box at its forecast position, a check done in the
script itself.
Rerun it after changing a planner's behaviour.

## Next steps

- [Interface](interface.md): the input frame, units, how planners are composed and how to write an adapter.
- [Planners](planners.md): what each planner does and which parameters matter.
- Examples: [nuScenes](examples/nuscenes.md) and [nuPlan](examples/nuplan.md).
- [API reference](api/core.md): generated from the docstrings.
