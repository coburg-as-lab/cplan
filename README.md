# cplan: classical motion planners behind one interface

cplan is a Python library of classical motion planners for automated driving: A*, Hybrid A*, RRT*,
a Frenet lattice, s-t speed planning, the dynamic window approach and trajectory optimisation. Every
planner reads the same input, a `PerceptionFrame` (other agents with forecasts, a bird's-eye-view map,
ego state, navigation command), and returns the same output, six waypoints over 3 s. That makes it
easy to compare planning methods on identical inputs.

![Five cplan planners on one synthetic scene with a parked car and an oncoming car, and their speed over time](docs/assets/overview.png)

*Five planners on one scene: one brakes behind the parked car, one slows down, two overtake at
different speeds; the constant-velocity baseline drives into the parked car (X).*

## Install

Python 3.9-3.11 on Linux:

```bash
git clone https://github.com/coburg-as-lab/cplan.git && cd cplan
pip install -e .
```

## Minimal example

A straight road with a car parked 25 m ahead:

```python
import numpy as np

from cplan.interface import Agents, PerceptionFrame
from cplan.planners import get_planner

# Planning frame: ego at the origin, x right, y forward, metres
car = Agents(
    xy=np.array([[1.0, 25.0]]),
    size=np.array([[4.5, 1.9]]),  # length, width
    yaw=np.array([np.pi / 2]),
    vel=np.zeros((1, 2)),
    labels=np.array([0]),  # car
    scores=np.array([0.9]),
    forecasts=np.full((1, 1, 12, 2), [1.0, 25.0]),  # 1 mode, 12 steps of 0.5 s: it stays put
    mode_probs=np.ones((1, 1)),
)
road = np.zeros((200, 200), bool)
road[:, 90:111] = True  # drivable area: a straight road about 10 m wide

frame = PerceptionFrame(
    token="demo",
    scene="demo",
    index=0,
    command=2,  # 0 right, 1 left, 2 straight
    ego_speed=8.0,
    ego_accel=0.0,
    ego_yaw_rate=0.0,
    agents=car,
    drivable=road,
    occupancy=np.zeros((5, 200, 200), bool),
    lanes=np.zeros((3, 200, 200), bool),
    uniad_plan=np.zeros((6, 2)),
    uniad_plan_pre_optim=np.zeros((6, 2)),
)

plan = get_planner("astar+lattice").plan(frame)
print(plan.traj)  # (6, 2) waypoints at t = 0.5, 1.0, ..., 3.0 s
```

Swap `"astar+lattice"` for any planner name below. The fields are explained in
[Interface](docs/interface.md).

## Planners

A planner combines a **path source** (where to drive) with a **trajectory planner** (how to drive
along that path in time), written `"<path source>+<trajectory planner>"`:

| path source | | trajectory planner | |
|---|---|---|---|
| `refline` | reference line fitted into the road | `speed` | baseline: keeps the path, only plans the speed |
| `route` | route centreline from the adapter | `st` | s-t search |
| `astar` | grid A* | `lattice` | Frenet lattice |
| `hybrid_astar` | Hybrid A* | `optim` | trajectory optimisation (CasADi / IPOPT) |
| `rrt_star` | RRT* | `dwa` | dynamic window approach |

All 25 combinations work, plus stand-alone versions and a `constant_velocity` baseline. Prefix any
name with `cv:` to replace the agents' forecasts with constant-velocity ones.
[Planners](docs/planners.md) describes each method and its parameters.

## Examples

- [nuScenes](examples/nuscenes/README.md): open loop on perception dumps, scored with UniAD's
  planning metric. `python examples/nuscenes/open_loop.py --synthetic` runs without any data.
- [nuPlan](examples/nuplan/README.md): closed-loop simulation with 16 frozen presets.

Benchmark numbers are in [Results](docs/results.md).

## Documentation

[Getting started](docs/getting_started.md) · [Interface](docs/interface.md) ·
[Planners](docs/planners.md) · [Configuration](docs/configuration.md) · [Results](docs/results.md) ·
[Known limitations](docs/known_limitations.md) · [Contributing](CONTRIBUTING.md)

## Citation and licence

```bibtex
@software{cplan,
  title   = {cplan: classical motion planners behind one interface},
  author  = {{the cplan authors}},
  url     = {https://github.com/coburg-as-lab/cplan},
  year    = {2026},
  version = {0.1.0}
}
```

Please also cite the original methods and the datasets you use ([acknowledgements](docs/acknowledgements.md)).
MIT licence, see [LICENSE](LICENSE).
