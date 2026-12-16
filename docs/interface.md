# Interface and architecture

cplan separates *what the planner sees* (one input type, `PerceptionFrame`) from *where it comes from*
(an adapter you write for your dataset or simulator) and from *how a plan is made* (path source +
trajectory planner). Every planner returns the same output, `PlanOutput`, so all planners can be
scored by the same metrics and swapped in any adapter.

```mermaid
flowchart LR
    A["nuScenes example<br/>perception dumps (.npz)"] --> F
    B["nuPlan example<br/>tracks, HD map, route"] --> F
    C["your adapter"] --> F
    F["PerceptionFrame<br/>(cplan.interface)"] --> G
    subgraph P ["planner = path source + trajectory planner"]
        G["shared goal"] --> S["path source<br/>(geometry)"] --> T["trajectory planner<br/>(timing)"]
    end
    T --> O["PlanOutput<br/>(6 x 2 waypoints)"]
```

The package `cplan` contains only this interface, the planners and their shared components. The
repository's `examples/nuscenes` (open loop on perception dumps) and `examples/nuplan` (nuPlan
closed-loop simulation) are two complete adapters; see [Writing an adapter](#writing-an-adapter).

## Frame, units and time

One frame is used everywhere (`cplan/interface.py`):

- Origin at the ego's *planned point* at the current time; **x right, y forward**, metres.
- Yaw is measured from +x, counter-clockwise, so driving straight ahead has yaw = pi/2.
  Positive yaw rate = turning left (towards -x).
- Times in seconds, speeds in m/s, accelerations in m/s^2.
- The planned point is chosen by the adapter: in the nuScenes example it is UniAD's reference point
  (the lidar, 0.5 m behind the ego box centre, the default footprint); in the nuPlan example it is the
  rear axle. The ego footprint around it is set with `cplan.vehicle.use_ego_vehicle(...)` (see below).

There is no mirroring between adapters: left turns go to negative x in every adapter.

## Input: `PerceptionFrame`

`cplan.interface.PerceptionFrame` holds everything a planner may use. The fields follow the outputs
of modular end-to-end driving models (the package was first built on UniAD perception); the nuPlan
example fills the same fields from ground-truth tracks and the HD map.

| field | shape / type | meaning |
|---|---|---|
| `token`, `scene`, `index` | str, str, int | identifiers; `index` = frame index within the scene (planners with memory use it) |
| `command` | int | navigation command: 0 right, 1 left, 2 straight |
| `ego_speed`, `ego_accel`, `ego_yaw_rate` | float | forward speed (m/s), longitudinal acceleration (m/s^2), yaw rate (rad/s, + = left) |
| `agents` | `Agents` | tracked objects, ego excluded (below) |
| `occupancy` | (5, 200, 200) bool | predicted vehicle occupancy at t = 0, 0.5, ..., 2 s on `OCC_GRID` |
| `drivable` | (200, 200) bool | drivable area on `MAP_GRID` |
| `lanes` | (3, 200, 200) bool | divider, crossing, contour masks on `LANE_GRID` |
| `uniad_plan`, `uniad_plan_pre_optim` | (6, 2) | the perception model's own plan, if any (read only by the baselines `uniad`, `uniad_pre_optim`; zeros or NaN otherwise) |
| `extra` | dict | adapter-specific inputs, e.g. `route_centerline` (path source `route`), `speed_limit` (`speed_limit` modes), `ego_curvature` (nuPlan example) |

`Agents` (all arrays share the first dimension N):

| field | shape | meaning |
|---|---|---|
| `xy` | (N, 2) | box centre |
| `size` | (N, 2) | length, width |
| `yaw` | (N,) | heading (from +x) |
| `vel` | (N, 2) | velocity |
| `labels` | (N,) | class ids into `CLASSES` (car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone) |
| `scores` | (N,) | track confidence (1 for ground truth) |
| `forecasts` | (N, M, 12, 2) | M future modes, absolute centres at t = 0.5 ... 6 s |
| `mode_probs` | (N, M) | mode probabilities |

### Grids

All BEV grids are 200 x 200, **row = +y, column = +x**. `cplan.interface.Grid` converts between
metres and cells (`to_cell`, `cell_centres`, `lookup`).

| grid | cell size | extent | used for |
|---|---|---|---|
| `OCC_GRID` | 0.5 m | about +-50 m, cell centres at (idx - 100) x 0.5 | `occupancy` |
| `MAP_GRID` | 0.512 m | about +-51 m, cell centres at (idx - 100) x 0.512 | `drivable` |
| `LANE_GRID` | 0.512 m | as `MAP_GRID` but shifted by -0.96 m in y | `lanes` |

The cell-centre conventions and the `LANE_GRID` offset reproduce UniAD's rasterisers (its lane masks
are drawn around the ego rear axle, not the lidar origin). Adapters that build masks themselves
(the nuPlan example's `map_raster.py`) draw with the same grid objects, so the conventions hold everywhere.

## Output: `PlanOutput`

`PlanOutput.traj` is a (6, 2) array of waypoints at t = 0.5, 1.0, ..., 3.0 s (`N_STEPS = 6`,
`DT = 0.5`) in the frame above; the constructor rejects other shapes and non-finite values.
`PlanOutput.info` is a free-form dict of diagnostics (timings, chosen candidate, and `fallback` with a
reason whenever a planner had to fall back). Adapters turn the waypoints into their simulator's
format, e.g. a dense 0.1 s trajectory of rear-axle states for nuPlan (the nuPlan example's `trajectory.py`).

## Planners

All planners derive from `cplan.planners.base.Planner`:

```python
class Planner(ABC):
    Params = Params  # dataclass with every tunable number and its default

    def __init__(self, **overrides): ...  # unknown keys raise ValueError
    def plan(self, frame: PerceptionFrame) -> PlanOutput: ...
    def params(self) -> dict: ...
    def reset(self): ...  # called at each scene start
```

`cplan.planners.get_planner(name, **params)` builds a planner by name:

- a stand-alone planner from `cplan.planners.REGISTRY` (`lattice`, `optim`, `dwa`, `astar`,
  `hybrid_astar`, `rrt_star`, `constant_velocity`, `uniad`, `uniad_pre_optim`);
- a composite `"<path source>+<trajectory planner>"` (`cplan.compose.Composite`), e.g. `astar+lattice`;
- either of them prefixed with `cv:` (`cplan.predict.CVPrediction`), which replaces the agents'
  forecasts and future occupancy by constant-velocity extrapolation before planning (an ablation of
  the motion forecasts).

Modules are imported lazily, so a planner whose dependency is missing does not break the others.

### Composition: path source + trajectory planner (`cplan/compose.py`)

The planning hierarchy of the lecture: a *path source* decides where to drive (geometry only), a
*trajectory planner* decides how to drive along or around that path in time.

| role | interface | implementations (registry key) |
|---|---|---|
| goal | `shared_goal(frame, GoalParams) -> Goal` | one goal for every path source |
| path source | `PathSource.plan_path(frame, goal) -> PathResult` | `refline`, `route`, `astar`, `hybrid_astar`, `rrt_star` (`PATH_SOURCES`) |
| trajectory planner | `TrajPlanner.plan_traj(frame, ref) -> PlanOutput` | `speed`, `st`, `lattice`, `optim`, `dwa` (`TRAJ_PLANNERS`) |

`PathResult.path` is a forward-ordered (P, 2) polyline starting at the ego; `ok=False` marks a
fallback path. Consumers extend short paths straight.

![Path source output and trajectory planner output for three combinations](assets/composition.png)

*The two stages on one synthetic frame: the path source's path (dashed) towards the shared goal
(star), and the trajectory planner's six waypoints coloured by speed. `st` only times the path (here it
slows down for the parked car), `lattice` and `optim` may also deviate from it sideways. Axes are the
planning frame (x right, y forward, metres).*

**Shared goal.** So that path sources are compared on the same intent, `Composite` computes one goal
per frame (`goal_mode="shared"`, default): the point at look-ahead distance
`L = clip(v0 * t_look + a_look * t_look^2 / 2 + margin, l_min, l_max)` (defaults 3 s, 2 m/s^2, 5 m,
10-50 m) along a reference line. The reference line is
- `goal.source="refline"` (default): a line fitted into the drivable mask in the direction of the
  command (`cplan/refline.py`), for inputs without an HD map (nuScenes);
- `goal.source="route"`: the route centreline in `frame.extra["route_centerline"]` (nuPlan example).

`goal_mode="own"` lets a source use its own goal logic instead (the `route` source ignores the goal).

**Parameter overrides** for a composite are prefixed: `src.` (path source), `traj.` (trajectory
planner), `goal.` (`GoalParams`), unprefixed keys go to the composite itself:

```python
get_planner("astar+lattice", **{"src.goal_snap_lat": 3.0, "traj.k_d": 0.5, "goal.margin": 8.0})
```

`planner.params()` returns the full flattened parameter set with the same prefixes.

### Failure handling

Planners do not raise on ordinary failures. A source that finds no path returns a straight fallback
path with `ok=False`; trajectory planners fall back to braking profiles; if anything inside a
composite raises, it returns a constant-velocity plan with `info["fallback"]` set. The exception is
`cplan.planners.base.ConfigurationError` (for example the `route` source or `v_des_mode="speed_limit"`
on a frame without the required `extra` keys): it is re-raised so a misconfigured run fails loudly.

## Shared components

| module | purpose |
|---|---|
| `cplan/collision.py` | circle-cover collision model (n circles along each box), checks against forecasts, occupancy and drivable area, signed distance to the drivable edge |
| `cplan/speed.py` | speed profiles along a fixed path (speed and curve limit, forward / backward passes) and the simple stop-point search used by `speed` and the stand-alone search planners |
| `cplan/refline.py` | reference line from the map masks and a `Frenet` frame (`to_sd`, `to_xy`, `heading`, `curvature`) |
| `cplan/predict.py` | constant-velocity predictions for the `cv:` prefix and the nuPlan example |
| `cplan/vehicle.py` | ego footprint and kinematics (`EgoVehicle`, `use_ego_vehicle`, `ego_vehicle`) |
| `cplan/route.py` | path source `route`: the route centreline an adapter puts into `frame.extra["route_centerline"]` |

### Ego vehicle

The default footprint is the nuScenes Renault Zoe used by UniAD's metric (4.084 x 1.85 m, centre
0.5 m ahead of the planned point, no kinematic limits: planners keep their own lecture values).
Other vehicles are set for a block of code:

```python
from cplan.vehicle import EgoVehicle, use_ego_vehicle

pacifica = EgoVehicle(5.176, 2.297, centre_offset=1.461, wheel_base=3.089, turn_radius=6.05)
with use_ego_vehicle(pacifica):
    out = planner.plan(frame)
```

The setting is a `contextvars.ContextVar`, local to the current thread or task. The nuPlan example
uses exactly this vehicle (nuPlan's Chrysler Pacifica, planned point = rear axle). `optim` builds its
NLP in the constructor, so construct it inside the same context.

## Writing an adapter

An adapter does three things per step: build a `PerceptionFrame` in the planning frame, call
`planner.plan(frame)`, and convert `PlanOutput.traj` back into its own world. A minimal one:

```python
import numpy as np

from cplan.interface import Agents, PerceptionFrame
from cplan.planners import get_planner

planner = get_planner("astar+lattice")
planner.reset()  # once per scenario: planners with memory (optim's warm start) start fresh


def plan_step(k, ego_speed, boxes, drivable):
    """boxes: (N, 7) x, y, length, width, yaw, vx, vy in the planning frame; drivable: (200, 200) bool on MAP_GRID."""
    n = len(boxes)
    t = 0.5 * np.arange(1, 13)  # 12 forecast steps, 0.5 ... 6 s
    agents = Agents(
        xy=boxes[:, 0:2],
        size=boxes[:, 2:4],
        yaw=boxes[:, 4],
        vel=boxes[:, 5:7],
        labels=np.zeros(n, int),  # all "car" (cplan.interface.CLASSES)
        scores=np.ones(n),
        forecasts=(boxes[:, None, None, 0:2] + boxes[:, None, None, 5:7] * t[None, None, :, None]),  # 1 mode
        mode_probs=np.ones((n, 1)),
    )
    frame = PerceptionFrame(
        token=f"step{k}",
        scene="my_scenario",
        index=k,
        command=2,  # 0 right, 1 left, 2 straight
        ego_speed=ego_speed,
        ego_accel=0.0,
        ego_yaw_rate=0.0,
        agents=agents,
        occupancy=np.zeros((5, 200, 200), bool),  # vehicle occupancy at 0 ... 2 s, if you have it
        drivable=drivable,
        lanes=np.zeros((3, 200, 200), bool),
        uniad_plan=np.zeros((6, 2)),
        uniad_plan_pre_optim=np.zeros((6, 2)),  # no model plan
    )
    out = planner.plan(frame)
    return out.traj  # (6, 2) waypoints at t = 0.5 ... 3 s: convert to your simulator's frame / controls
```

Points to get right:

- **Frame.** Transform everything into the planning frame of the current step (origin at the planned
  point, x right, y forward), and the waypoints back. From the common vehicle frame (x forward, y left)
  that is (x, y) = (-y_vehicle, x_vehicle), and yaw + pi/2; a mirrored axis sends turns the wrong way
  (left must be negative x).
- **Time.** Frames are expected 0.5 s apart when `index` increases by one (`optim`'s warm start);
  call `reset()` at every scenario start. A simulator that steps faster can keep several planner
  instances and give each every n-th step, or replan from a fresh planner.
- **Ego vehicle.** Planners check collisions with the active footprint around the planned point; set
  yours with `use_ego_vehicle(...)` around construction and planning.
- **Drivable area.** Fill `drivable`: the planners keep the ego on it (A* blocks cells off the mask,
  the lattice limits the off-road footprint), so an all-False mask leads to fallback plans. Other
  masks you do not have can stay all False; `cv:` planners compute constant-velocity forecasts and
  future occupancy from the boxes themselves (`cplan.predict`).

The nuScenes example builds frames from stored `.npz` arrays (`cplan_nuscenes.data.frame_from_arrays`,
the format is documented on its page); the nuPlan example from nuPlan's planner inputs, the HD map and
the route.

## Examples

| example | code | input source | runs |
|---|---|---|---|
| nuScenes open loop ([page](examples/nuscenes.md)) | `examples/nuscenes/` (`cplan_nuscenes`: `data`, `eval`, `paths`; `run_planner.py`) | perception dumps you export into the documented `.npz` format (the published results: UniAD v2.0) | planners on stored frames, UniAD's metric |
| nuPlan closed loop ([page](examples/nuplan.md)) | `examples/nuplan/` (`cplan_nuplan`: `ClassicalNuPlanPlanner`, `presets`; `configs/planner/`, `run_nuplan.py`) | ground-truth tracks with constant-velocity forecasts, HD-map rasters, PDM-Closed's route centreline | nuPlan simulation (`AbstractPlanner`) |
