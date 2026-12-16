"""nuPlan closed-loop adapter: any cplan planner as a nuPlan AbstractPlanner.

```python
ClassicalNuPlanPlanner(planner_name="route+lattice", planner_params={...}, **adapter options)
```

Benchmark: nuPlan closed loop (the nuPlan example). Needs nuplan-devkit and tuplan_garage, whose PDM-Closed route
and drivable-area utilities are used here (see examples/nuplan/README.md); importing this module without them
raises ImportError. No environment variables are read here (the devkit reads `NUPLAN_MAPS_ROOT` etc.).

Conventions (details in cplan_nuplan/frames.py and cplan/vehicle.py):

- Planned point = nuPlan's rear axle (EgoState.rear_axle). cplan frame: origin at the rear axle, x right,
  y forward. Output waypoints are rear-axle positions, which is what nuPlan's trajectory / LQR tracker
  uses; no reference-point conversion. (For a bicycle model the rear axle moves along the heading, so
  headings taken from the path are the vehicle heading; a point ahead of it would not be.)
- Footprint: the planners run inside cplan.vehicle.use_ego_vehicle(Pacifica): length 5.176 m, width
  2.297 m, box centre rear_axle_to_center = 1.461 m ahead of the planned point (nuScenes: Zoe, 0.5 m),
  wheel base 3.089 m, turning radius 6.05 m (half the ~12.1 m kerb-to-kerb circle; nuPlan's vehicle
  parameters have none). Only vehicle-aware components are accepted (cplan.vehicle.VEHICLE_AWARE) unless
  allow_nominal_vehicle.

Inputs built per step ([`build_frame`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.build_frame]):

- agents: DetectionsTracks (ground truth) within agent_radius of the rear axle, boxes / yaw / velocity
  in the cplan frame, score 1; classes: vehicle -> car, pedestrian, bicycle, barrier, traffic cone,
  czone sign / generic object -> traffic_cone (static). Optional: tracks that ever overlapped the ego box
  are ignored afterwards (as PDM-Closed), agents entirely behind the rear bumper in the ego's corridor
  are dropped (rear-end collisions are not at-fault in nuPlan; the planners would otherwise flee from
  constant-velocity followers).
- red lights: RED lane connectors on the route centreline get virtual stopped boxes (label car, so the
  lattice follows them as a stopped lead) across the lane + margins at the connector start (stop line);
  ignored once the ego is inside the connector, entered it at speed, or cannot stop before it (`_red_light_boxes`).
- forecasts / occupancy: cplan.predict.cv_frame (constant velocity, one mode; vehicle boxes rasterised
  at t = 0 ... 2 s on OCC_GRID).
- drivable / lanes: cplan_nuplan.map_raster (HD map).
- ego speed / accel / yaw rate: rear-axle longitudinal velocity and acceleration, angular velocity.
- route centreline (frame.extra["route_centerline"], for the "route" path source): PDM-Closed's method,
  computed at the first step; command from it by the benchmark rule (cplan_nuplan.frames.command_from_line).
- speed limit (frame.extra["speed_limit"]): route lane at the ego's projection (None -> fallback),
  times speed_limit_scale; used by the planners' v_des_mode="speed_limit".

Output: cplan_nuplan.trajectory.dense_states -> InterpolatedTrajectory of rear-axle EgoStates every
sample_dt up to `horizon` s (plan 3 s, then constant speed along the final heading). With native_dense the
planner's own dense trajectory (lattice polynomials / optim's integrated solution, export_dense) is used instead
of re-fitting a spline + Hermite through the 6 waypoints (trajectory.dense_from_native).

Start state (`_start_state`): measured (default), or taken from the previous output trajectory at the current time
(start_mode plan_lon / plan_full, trajectory stitching) while the measured state stays close to it,
or projected onto the route centreline (start_mode route).

Never used: the scenario / expert / log future (requires_scenario = False). The planner sees only what
PlannerInitialization (map, route roadblocks, mission goal) and PlannerInput (ego state history,
current tracked objects, traffic lights) give, like PDM-Closed.
"""

import itertools
import logging
import math
import time
import zlib
from dataclasses import fields, replace
from typing import Optional

import numpy as np

try:
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.abstract_map_objects import LaneConnector
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from tuplan_garage.planning.simulation.planner.pdm_planner.abstract_pdm_planner import AbstractPDMPlanner
    from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import (
        get_drivable_area_map,
    )
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.graph_search.dijkstra import Dijkstra
except ImportError as _e:  # pragma: no cover - depends on the environment
    raise ImportError(
        f"cplan_nuplan.adapter needs nuplan-devkit and tuplan_garage (missing: {_e.name}). See the install "
        "steps in examples/nuplan/README.md."
    ) from _e

from cplan.interface import CLASSES, DT, OCC_GRID, VEHICLE_IDS, Agents, PerceptionFrame
from cplan.planners.base import ConfigurationError
from cplan.predict import cv_frame
from cplan.vehicle import EgoVehicle, is_vehicle_aware, use_ego_vehicle

from . import frames as F
from .map_raster import MapRasterizer
from .trajectory import brake_straight, dense_from_native, dense_states

logger = logging.getLogger(__name__)

_LABEL = {
    TrackedObjectType.VEHICLE: CLASSES.index("car"),
    TrackedObjectType.PEDESTRIAN: CLASSES.index("pedestrian"),
    TrackedObjectType.BICYCLE: CLASSES.index("bicycle"),
    TrackedObjectType.TRAFFIC_CONE: CLASSES.index("traffic_cone"),
    TrackedObjectType.BARRIER: CLASSES.index("barrier"),
    TrackedObjectType.CZONE_SIGN: CLASSES.index("traffic_cone"),
    TrackedObjectType.GENERIC_OBJECT: CLASSES.index("traffic_cone"),
}
_SCENE_IDS = itertools.count()


PACIFICA_TURN_RADIUS = 6.05  # m, half the kerb-to-kerb turning circle of the Chrysler Pacifica (~39.7 ft = 12.1 m)


def pacifica_ego_vehicle(vp=None) -> EgoVehicle:
    """Return the cplan EgoVehicle of nuPlan's ego (Chrysler Pacifica).

    Args:
        vp: nuPlan VehicleParameters; None means get_pacifica_parameters().

    Returns:
        EgoVehicle with the length, width, rear-axle-to-centre offset and wheel base of `vp` and the turning
        radius PACIFICA_TURN_RADIUS (6.05 m; nuPlan's vehicle parameters have none).
    """
    vp = vp or get_pacifica_parameters()
    return EgoVehicle(
        length=float(vp.length),
        width=float(vp.width),
        centre_offset=float(vp.rear_axle_to_center),
        name=f"nuplan_{vp.vehicle_name}",
        wheel_base=float(vp.wheel_base),
        turn_radius=PACIFICA_TURN_RADIUS,
    )


def flatten_params(params) -> dict:
    """Flatten planner params from Hydra into the dotted keys cplan's planners take.

    Nested `{"traj": {"v_des_mode": ...}}` becomes `{"traj.v_des_mode": ...}` (YAML keys with dots are
    awkward to override on the command line); flat dotted keys pass through. Only one level is flattened.

    Args:
        params: Mapping (or None) of planner params.

    Returns:
        Flat dict.
    """
    out = {}
    for k, v in dict(params or {}).items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = v2
        else:
            out[str(k)] = v
    return out


def effective_params(planner_name: str, params: dict) -> dict:
    """Resolve all params (defaults + overrides) of a cplan planner name without constructing it.

    The optim NLP takes seconds to build and must be built inside the simulation worker, so the adapter
    validates its options with this function instead.

    Args:
        planner_name: Registry name or composite `"<path source>+<trajectory planner>"`, optionally with the
            `"cv:"` prefix.
        params: Flat params ([`flatten_params`][cplan_nuplan.adapter.flatten_params]); composites take `src.`, `traj.`
            and `goal.` prefixes, unprefixed keys belong to the composite itself.

    Returns:
        Flat dict of every param with its effective value (composites with the prefixes).

    Raises:
        ValueError: For an unknown planner or composite, unknown params or unknown prefixes.
    """
    import importlib

    from cplan.compose import PATH_SOURCES, TRAJ_PLANNERS, CompositeParams, GoalParams, _load
    from cplan.planners import REGISTRY

    name = planner_name[3:] if planner_name.startswith("cv:") else planner_name

    def merged(P, over, prefix=""):
        """Defaults of Params class P updated with `over`, keys prefixed; ValueError for unknown keys."""
        known = {f.name for f in fields(P)}
        bad = set(over) - known
        if bad:
            raise ValueError(f"{planner_name}: unknown params {sorted(prefix + b for b in bad)}")
        return {prefix + k: v for k, v in vars(replace(P(), **over)).items()}

    params = dict(params or {})
    if "+" in name:
        src, traj = name.split("+", 1)
        if src not in PATH_SOURCES or traj not in TRAJ_PLANNERS:
            raise ValueError(f"unknown composite {name}")
        own = {k: v for k, v in params.items() if "." not in k}
        out = merged(CompositeParams, own)
        for pre, P in (
            ("src.", _load(PATH_SOURCES[src]).Params),
            ("traj.", _load(TRAJ_PLANNERS[traj]).Params),
            ("goal.", GoalParams),
        ):
            out.update(merged(P, {k[len(pre) :]: v for k, v in params.items() if k.startswith(pre)}, pre))
        bad = [k for k in params if "." in k and not k.startswith(("src.", "traj.", "goal."))]
        if bad:
            raise ValueError(f"{planner_name}: unknown param prefixes {bad}")
        return out
    if name not in REGISTRY:
        raise ValueError(f"unknown planner {name}")
    mod, cls = REGISTRY[name].split(":")
    return merged(getattr(importlib.import_module(f"cplan.planners.{mod}"), cls).Params, params)


class ClassicalNuPlanPlanner(AbstractPDMPlanner):
    """Run any cplan planner as a nuPlan AbstractPlanner (PDM-Closed's route and map utilities underneath).

    Per simulation step the adapter builds a PerceptionFrame in the cplan frame of the rear axle (x right, y forward,
    metres) from ground-truth tracks, traffic lights and the HD map
    ([`build_frame`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.build_frame]), runs the cplan planner inside
    `use_ego_vehicle(Pacifica)` and converts its 6 rear-axle waypoints (0.5 ... 3 s) into an InterpolatedTrajectory of
    rear-axle EgoStates every `sample_dt` up to `horizon` s in nuPlan's global frame. Agents get constant-velocity
    forecasts (one mode) and the occupancy holds their vehicle boxes at t = 0 ... 2 s; this is not configurable.
    Errors while building the frame or planning, a composite's "composite exception" fallback and non-finite plans are
    replaced by a straight braking plan (`fallback_brake`), logged and counted; ConfigurationError is re-raised.

    All constructor arguments are keyword options with defaults except `planner_name`. The frozen presets
    ([`cplan_nuplan.presets`][cplan_nuplan.presets]) set them in hydra yamls. By topic:

    Planner options:

    - `planner_name` (str): cplan planner registry name or composite `"<path source>+<trajectory
      planner>"`, optionally prefixed `"cv:"` (cplan.planners.get_planner), e.g. `"route+lattice"`.
    - `planner_params` (dict, default None): planner params, nested (`{"traj": {"k_d": 0.2}}`) or flat dotted keys
      (`{"traj.k_d": 0.2}`); validated at construction
      ([`effective_params`][cplan_nuplan.adapter.effective_params]).
    - `allow_nominal_vehicle` (bool, default False): accept planners with components outside
      cplan.vehicle.VEHICLE_AWARE (they would use the nuScenes footprint); all current components are
      vehicle-aware.
    - `fallback_brake` (float, default 4.0 m/s^2): deceleration of the straight braking fallback plan.

    Timing options:

    - `replan_every` (int, default 1): plan every k-th simulation step (0.1 s each) and return the
      previous trajectory in between while it still reaches 1 s past now. Planners with `warm_start`
      need 5 (0.5 s between plans).
    - `horizon` (float, default 8.0 s): output trajectory length; must exceed 3 s + `sample_dt`.
      nuPlan's LQR tracker looks 1 s ahead; 8 s also covers the open-loop metrics.
    - `sample_dt` (float, default 0.1 s): output trajectory spacing.

    Agent options (ground-truth tracks; see [`build_frame`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.build_frame]):

    - `agent_radius` (float, default 80.0 m): tracked objects whose centre is farther from the rear
      axle are ignored.
    - `ignore_collided` (bool, default True): a track whose box once intersected the ego footprint is
      ignored for the rest of the scenario, as in PDM-Closed.
    - `drop_followers` (bool, default True): drop agents entirely behind the rear bumper with
      |x| < `follower_halfwidth` (rear-end collisions are not at fault in nuPlan; the planners would
      otherwise flee from constant-velocity followers).
    - `follower_halfwidth` (float, default 1.75 m): lateral half width of that corridor.
    - `reach_filter` (bool, default True): drop agents whose constant-velocity box cannot come within
      `reach_margin` of the ego's footprint covers in 3 s for any ego motion with |accel| <=
      `reach_accel`; vehicles in the forward corridor (|x| < 8 m, 0 < y < 80 m) are always kept.
    - `reach_accel` (float, default 3.0 m/s^2): ego acceleration bound of the reach filter.
    - `reach_margin` (float, default 3.0 m): distance margin of the reach filter.

    Traffic light options (virtual stopped boxes on RED lane connectors of the route):

    - `red_lights` (bool, default True): add the boxes (label car, so planners follow them as a stopped
      lead) across the lane at the connector start (stop line).
    - `tl_box_depth` (float, default 1.0 m): box length along the route (rear edge on the stop line).
    - `tl_box_width` (float, default 2.5 m): width of each box; several boxes side by side cover the lane.
    - `tl_lateral_margin` (float, default 1.5 m): added on each side of the connector's lane width.
    - `tl_commit` (float, default 0.5 m): nose past the stop line by more than this at more than
      `tl_creep_speed`: the light is ignored (entered at speed).
    - `tl_creep_speed` (float, default 1.0 m/s): speed threshold of `tl_commit`.
    - `tl_brake` (float, default 6.0 m/s^2): if the ego cannot stop before the line with this
      deceleration, the light is ignored (dilemma zone).
    - `tl_gap` (float, default 0.3 m): boxes start at least this far ahead of the nose (a stopped ego
      past the line holds where it is).
    - `tl_max_dist` (float, default 100.0 m): red lights further ahead along the route are ignored.

    Speed limit options (`frame.extra["speed_limit"]`, used by the planners' `v_des_mode="speed_limit"`):

    - `speed_limit_scale` (float, default 1.0): desired speed = scale * speed limit of the route lane at
      the ego's projection.
    - `speed_limit_fallback` (float, default 15.0 m/s): limit for lanes without one (PDM-Closed's).

    Map and route options:

    - `map_radius` (float, default 50.0 m): radius of PDM's drivable-area map used to find the starting
      lane (first step).
    - `map_query_radius` (float, default 120.0 m): map geometry cache, see
      [`MapRasterizer`][cplan_nuplan.map_raster.MapRasterizer].
    - `map_refresh_dist` (float, default 40.0 m): ego displacement that triggers a new map query;
      `map_query_radius - map_refresh_dist` must exceed the grid half-diagonal + 1 m (AssertionError).
    - `drivable_margin` (float, default 0.0 m): erode the drivable area by this before rasterising.
    - `drivable_layers` (str, default `"drivable_area"`): `"drivable_area"` (nuPlan's DRIVABLE_AREA
      layer, what nuPlan's drivable_area_compliance checks) or `"navsim"` (ROADBLOCK + INTERSECTION +
      CARPARK_AREA, the polygons NAVSIM's PDM scorer counts).
    - `route_ahead` (float, default 150.0 m): route centreline put into `frame.extra["route_centerline"]`.
    - `route_ds` (float, default 0.5 m): centreline resampling step.
    - `route_smooth` (float, default 0.0 m): Gaussian smoothing (sigma along the arclength) of the
      centreline, against the curvature steps at lane / connector joints; 0 = PDM-Closed's raw centreline.
    - `loop_route_fix` (bool, default False): for missions that list roadblocks twice, build the route
      from the ego's roadblock onward instead of PDM's first occurrence.

    Start state options (where each plan starts):

    - `start_mode` (str, default `"measured"`): `"measured"`: the measured rear-axle state;
      `"plan_lon"`: measured pose and yaw rate, speed and acceleration from the previous output
      trajectory at the current time (longitudinal stitching); `"plan_full"`: also pose and curvature
      from it; `"route"`: projection of the rear axle onto the route centreline with the centreline's
      heading and curvature. Each falls back to the measured state beyond its bounds below.
    - `start_max_dv` (float, default 1.0 m/s): plan_lon / plan_full: maximum speed deviation.
    - `start_max_lat` (float, default 0.5 m): plan_full: maximum lateral deviation.
    - `start_max_lon` (float, default 1.0 m): plan_full: maximum along-track deviation.
    - `start_max_yaw` (float, default 0.2 rad): plan_full: maximum heading deviation.
    - `route_start_max_lat` (float, default 1.0 m): route: maximum offset from the centreline.
    - `route_start_max_yaw` (float, default 0.35 rad): route: maximum heading error.
    - `route_start_frac` (float, default 1.0): route: start pose = measured + frac * (projection -
      measured); 1 = on the centreline, 0 = measured.
    - `stitch` (bool, default False): lateral stitching: start on the previous output trajectory's path
      (projection of the rear axle, path heading, yaw rate = v * curvature), speed and acceleration
      measured. Exclusive with `start_mode != "measured"`.
    - `stitch_max_lat` (float, default 0.5 m): stitch: larger lateral deviation -> measured pose.
    - `stitch_max_yaw` (float, default 0.2 rad): stitch: same for the heading deviation.
    - `stitch_window` (float, default 1.5 s): stitch: part of the previous trajectory (from now) searched.
    - `yaw_rate_from_steering` (bool, default False): measured yaw rate = v tan(steering angle) / wheel
      base instead of the reported angular velocity (identical under nuPlan's LQR + bicycle model; with the
      perfect-tracking controller the reported angular velocity is 0).

    Output conversion options:

    - `native_dense` (bool, default False): output the planner's own dense trajectory (switches on its
      `export_dense`; lattice, optim) through [`dense_from_native`][cplan_nuplan.trajectory.dense_from_native]
      instead of a spline + monotone Hermite fitted through the 6 waypoints
      ([`dense_states`][cplan_nuplan.trajectory.dense_states]).
    - `dense_robust` (bool, default False): waypoint output: waypoints behind the direction of travel or
      < 0.1 m apart add no progress (no 180 deg cusps).
    - `time_advance` (float, default 0.0 s): controller-lag compensation, a non-negative multiple of
      `sample_dt`: the output state at time t is the plan's state at t + time_advance; 0 = off.
    - `time_advance_mode` (str, default `"full"`): `"full"` advances the whole state (also the speed
      profile, which the LQR then tracks more aggressively); `"lateral"` advances only heading and
      curvature (steering lead), positions and speeds keep their timing.

    Options for NAVSIM-style scoring (off in the presets):

    - `native_xy8` (bool, default False): use the planner's own 0.5 ... 4 s positions
      (`info["xy_out8"]`; switches on `export_xy4` of ST / DWA and DWA's `export_extend`) in
      dense_states instead of the 6 waypoints, when their first 6 match the plan; NAVSIM scores 4 s.
    - `drivable_layers="navsim"` (see the map options).

    Attributes:
        requires_scenario: False: the planner never sees the scenario, expert or log future, only
            PlannerInitialization and PlannerInput, like PDM-Closed.
        last_info: The planner's info dict of the last plan (set after the first plan).

    Raises:
        ConfigurationError: From the constructor for inconsistent options (unknown `start_mode` or
            `time_advance_mode`, bad `time_advance`, `stitch` with another start mode, a non
            vehicle-aware planner, `native_dense` / `native_xy8` without a suitable trajectory planner,
            `warm_start` with a replanning period other than 0.5 s).
        ValueError: From the constructor for `replan_every < 1`, a too short `horizon` or unknown planner
            names or params.

    Example:
        As a hydra planner config (see examples/nuplan/configs/planner/), or directly:

        ```python
        from cplan_nuplan.adapter import ClassicalNuPlanPlanner

        planner = ClassicalNuPlanPlanner(
            planner_name="route+lattice",
            planner_params={
                "src": {"blend_mode": "pose5", "blend_dist": 10.0},
                "traj": {"v_des_mode": "speed_limit"},
            },
            native_dense=True,
        )
        planner.initialize(initialization)  # nuPlan PlannerInitialization, once per scenario
        trajectory = planner.compute_planner_trajectory(current_input)  # nuPlan PlannerInput, every step
        ```
    """

    requires_scenario: bool = False

    def __init__(
        self,
        planner_name: str,
        planner_params: Optional[dict] = None,
        replan_every: int = 1,  # plan every k-th simulation step (0.1 s each), reuse the trajectory in between
        horizon: float = 8.0,  # s, output trajectory length
        sample_dt: float = 0.1,  # s, output trajectory spacing
        agent_radius: float = 80.0,  # m, tracked objects considered (from the rear axle)
        ignore_collided: bool = True,  # ignore tracks that overlapped the ego box once (PDM-Closed)
        drop_followers: bool = True,  # drop agents entirely behind the rear bumper with |x| < follower_halfwidth
        follower_halfwidth: float = 1.75,  # m
        reach_filter: bool = True,  # drop agents that cannot come within reach_margin of any ego motion in
        # 3 s (|accel| <= reach_accel; constant-velocity agents); vehicles in a
        # forward corridor (|x| < 8 m, 0 < y < 80 m) are always kept (lead following)
        reach_accel: float = 3.0,  # m/s^2 (lattice / optim a_max)
        reach_margin: float = 3.0,  # m beyond the footprint covers (lattice safety_margin 1 m, optim col_margin .5 m)
        red_lights: bool = True,  # virtual stopped boxes at red lane connectors on the route
        tl_box_depth: float = 1.0,  # m, along the route (rear edge on the stop line)
        tl_box_width: float = 2.5,  # m, across; several boxes side by side (circle covers stay tight)
        tl_lateral_margin: float = 1.5,  # m, added on each side of the connector's lane width
        tl_commit: float = 0.5,  # m, nose past the line by more than this at > tl_creep_speed: keep going
        tl_creep_speed: float = 1.0,  # m/s
        tl_brake: float = 6.0,  # m/s^2, cannot stop before the line with this: keep going (dilemma zone)
        tl_gap: float = 0.3,  # m, boxes at least this far ahead of the nose (ego stopped over the line)
        tl_max_dist: float = 100.0,  # m, red lights further ahead along the route are ignored
        speed_limit_scale: float = 1.0,  # desired speed = scale * lane speed limit (speed_limit mode)
        speed_limit_fallback: float = 15.0,  # m/s, lanes without a speed limit (PDM-Closed's fallback)
        route_ahead: float = 150.0,  # m of route centreline put into the frame
        route_ds: float = 0.5,  # m, centreline resampling
        map_radius: float = 50.0,  # m, PDM's drivable-area map for the starting lane (first step)
        map_query_radius: float = 120.0,  # m, map geometry cache (see map_raster)
        map_refresh_dist: float = 40.0,  # m
        allow_nominal_vehicle: bool = False,  # allow planners outside cplan.vehicle.VEHICLE_AWARE (all are aware)
        fallback_brake: float = 4.0,  # m/s^2, plan when building the frame or planning raises
        yaw_rate_from_steering: bool = False,  # ego yaw rate = v tan(steering) / wheel base instead of angular_velocity
        # (identical under nuPlan's LQR + bicycle model; nuPlan's perfect-tracking
        # controller loses angular_velocity, InterpolatedTrajectory's split state has
        # no slot for it, so every state reports 0 there: diagnostics only)
        loop_route_fix: bool = False,  # looping missions: route from the ego's roadblock onward (see _init_route_pdm)
        stitch: bool = False,  # plan from the previous trajectory's path (lateral stitching, see _start_state)
        stitch_max_lat: float = 0.5,  # m, larger lateral deviation from the previous path -> measured pose
        stitch_max_yaw: float = 0.2,  # rad, same for the heading deviation
        stitch_window: float = 1.5,  # s, part of the previous trajectory (from now) searched for the projection
        native_dense: bool = False,  # output the planner's own dense trajectory (sets its export_dense) instead of
        # a spline + monotone Hermite re-fitted through the 6 waypoints
        start_mode: str = "measured",  # "measured" | "plan_lon": speed and acceleration of the plan start from the
        # previous output trajectory at the current time (pose and yaw rate measured)
        # | "plan_full": pose, speed, acceleration and curvature from it (Werling et
        # al. 2010 / Apollo trajectory stitching); measured state when the deviation
        # exceeds the start_max_* bounds (or there is no previous trajectory)
        start_max_dv: float = 1.0,  # m/s, |measured - previous plan| speed
        start_max_lat: float = 0.5,  # m, plan_full: lateral deviation from the previous plan's point at now
        start_max_lon: float = 1.0,  # m, plan_full: along-track deviation
        start_max_yaw: float = 0.2,  # rad, plan_full: heading deviation
        time_advance: float = 0.0,  # s (multiple of sample_dt), controller-lag compensation: the output state at
        # time t is the plan's state at t + time_advance (the tracker sees the
        # curvature / speed changes that much earlier); 0 = off
        native_xy8: bool = False,  # NAVSIM: planner's own 0.5 ... 4 s positions info["xy_out8"] (ST / DWA export_xy4,
        # switched on; DWA also export_extend) in dense_states instead of the 6 waypoints
        dense_robust: bool = False,  # waypoint output (dense_states, not native_dense): waypoints behind the
        # direction of travel / < 0.1 m apart add no progress (no 180 deg cusps)
        drivable_margin: float = 0.0,  # m, drivable area eroded by this before rasterising (map_raster); 0 = off
        drivable_layers: str = "drivable_area",  # map_raster: "drivable_area" (DRIVABLE_AREA) | "navsim" (ROADBLOCK +
        # INTERSECTION + CARPARK_AREA, the polygons NAVSIM's PDMScorer counts)
        route_smooth: float = 0.0,  # m, Gaussian smoothing (sigma along the arclength) of the route centreline:
        # lane / connector joints have curvature steps (e.g. 0 -> 0.13 1/m) that the
        # LQR + bicycle cannot follow; 0 = off (PDM-Closed's raw centreline)
        route_start_max_lat: float = 1.0,  # m, start_mode "route": larger offsets from the centreline -> measured start
        route_start_max_yaw: float = 0.35,  # rad, start_mode "route": same for the heading error
        route_start_frac: float = 1.0,  # start_mode "route": start pose = measured + frac (projection - measured)
        # (1 = on the centreline, 0 = measured)
        time_advance_mode: str = "full",  # "full": whole state advanced (also the speed profile, which the LQR
        # then tracks more aggressively) | "lateral": only heading and curvature
        # advanced, positions / speeds keep their timing (steering lead only)
    ):
        """Validate the options and store them.

        The cplan planner itself is built in [`initialize`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.initialize].
        The options are documented in the class docstring, grouped by topic. Planner params are flattened and
        validated here without building the planner; `native_dense` / `native_xy8` switch on the planner's
        export params.

        Raises:
            ConfigurationError: For inconsistent options (see the class docstring).
            ValueError: For `replan_every < 1`, `horizon < 3 + sample_dt` or unknown planner names / params.
        """
        super().__init__(map_radius)
        self._planner_name = str(planner_name)
        self._planner_params = flatten_params(planner_params)
        self._opt = dict(
            replan_every=int(replan_every),
            horizon=float(horizon),
            sample_dt=float(sample_dt),
            agent_radius=agent_radius,
            ignore_collided=ignore_collided,
            drop_followers=drop_followers,
            follower_halfwidth=follower_halfwidth,
            reach_filter=reach_filter,
            reach_accel=reach_accel,
            reach_margin=reach_margin,
            red_lights=red_lights,
            tl_box_depth=tl_box_depth,
            tl_box_width=tl_box_width,
            tl_lateral_margin=tl_lateral_margin,
            tl_commit=tl_commit,
            tl_creep_speed=tl_creep_speed,
            tl_brake=tl_brake,
            tl_gap=tl_gap,
            tl_max_dist=tl_max_dist,
            speed_limit_scale=speed_limit_scale,
            speed_limit_fallback=speed_limit_fallback,
            route_ahead=route_ahead,
            route_ds=route_ds,
            map_query_radius=map_query_radius,
            map_refresh_dist=map_refresh_dist,
            fallback_brake=fallback_brake,
            loop_route_fix=bool(loop_route_fix),
            yaw_rate_from_steering=bool(yaw_rate_from_steering),
            stitch=bool(stitch),
            stitch_max_lat=float(stitch_max_lat),
            stitch_max_yaw=float(stitch_max_yaw),
            stitch_window=float(stitch_window),
            native_dense=bool(native_dense),
            start_mode=str(start_mode),
            start_max_dv=float(start_max_dv),
            start_max_lat=float(start_max_lat),
            start_max_lon=float(start_max_lon),
            start_max_yaw=float(start_max_yaw),
            time_advance=float(time_advance),
            time_advance_mode=str(time_advance_mode),
            route_start_max_lat=float(route_start_max_lat),
            route_start_max_yaw=float(route_start_max_yaw),
            route_start_frac=float(route_start_frac),
            drivable_margin=float(drivable_margin),
            drivable_layers=str(drivable_layers),
            native_xy8=bool(native_xy8),
            dense_robust=bool(dense_robust),
            route_smooth=float(route_smooth),
        )
        if self._opt["time_advance_mode"] not in ("full", "lateral"):
            raise ConfigurationError(f"unknown time_advance_mode {time_advance_mode!r}")
        n_adv = self._opt["time_advance"] / self._opt["sample_dt"]
        if self._opt["time_advance"] < 0 or abs(n_adv - round(n_adv)) > 1e-6:
            raise ConfigurationError("time_advance must be a non-negative multiple of sample_dt")
        if self._opt["start_mode"] not in ("measured", "plan_lon", "plan_full", "route"):
            raise ConfigurationError(f"unknown start_mode {start_mode!r}")
        if self._opt["start_mode"] != "measured" and stitch:
            raise ConfigurationError("stitch and start_mode != measured are alternatives: enable one")
        if self._opt["replan_every"] < 1:
            raise ValueError("replan_every must be >= 1")
        if self._opt["horizon"] < 3.0 + self._opt["sample_dt"]:
            raise ValueError("horizon must exceed the 3 s plan")
        if not allow_nominal_vehicle and not is_vehicle_aware(self._planner_name):
            raise ConfigurationError(
                f"{self._planner_name}: contains components that use the nuScenes footprint "
                "(see cplan.vehicle.VEHICLE_AWARE); pass allow_nominal_vehicle=True to run anyway"
            )
        eff = effective_params(self._planner_name, self._planner_params)  # validates names, cheap
        if self._opt["native_dense"]:
            key = next((k for k in eff if k.split(".")[-1] == "export_dense"), None)
            if key is None:
                raise ConfigurationError(
                    f"{self._planner_name}: native_dense needs a trajectory planner with export_dense (lattice, optim)"
                )
            self._planner_params[key] = True
        if self._opt["native_xy8"]:
            keys = [k for k in eff if k.split(".")[-1] in ("export_xy4", "export_extend")]
            if not any(k.split(".")[-1] == "export_xy4" for k in keys):
                raise ConfigurationError(
                    f"{self._planner_name}: native_xy8 needs a trajectory planner with export_xy4 (st, dwa)"
                )
            for k in keys:
                self._planner_params[k] = True
        period = self._opt["replan_every"] * 0.1
        warm = [k for k, v in eff.items() if k.split(".")[-1] == "warm_start" and v]
        if warm and abs(period - 0.5) > 1e-6:
            raise ConfigurationError(
                f"{self._planner_name}: {warm} assume 0.5 s between consecutive plans, the "
                f"adapter plans every {period:.1f} s: set warm_start false or replan_every 5"
            )
        self._vehicle_params = get_pacifica_parameters()
        self._ego = pacifica_ego_vehicle(self._vehicle_params)
        self._planner = None

    # ------------------------------------------------------------------ AbstractPlanner
    def name(self) -> str:
        """Return the nuPlan planner name, `Classical[<planner_name>]`."""
        return f"Classical[{self._planner_name}]"

    def observation_type(self) -> type[Observation]:
        """Return the observation type the planner needs: ground-truth tracked objects (DetectionsTracks)."""
        return DetectionsTracks  # type: ignore

    def initialize(self, initialization: PlannerInitialization) -> None:
        """Reset for a new scenario: map rasteriser, route dictionaries, deterministic scene id, fresh cplan planner.

        The route centreline itself is computed at the first
        [`compute_planner_trajectory`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.compute_planner_trajectory] call.
        The scene id is a CRC of the route roadblock ids and the mission goal, so seeded planners (RRT*) do not depend
        on how many scenarios a worker ran before.

        Args:
            initialization: nuPlan PlannerInitialization (map API, route roadblock ids, mission goal).
        """
        self._iteration = 0
        self._map_api = initialization.map_api
        self._mission_goal = initialization.mission_goal
        self._load_route_dicts(initialization.route_roadblock_ids)
        self._raster = MapRasterizer(
            self._map_api,
            self._opt["map_query_radius"],
            self._opt["map_refresh_dist"],
            drivable_margin=self._opt.get("drivable_margin", 0.0),
            drivable_layers=self._opt.get("drivable_layers", "drivable_area"),
        )
        self._route = None
        self._s_ego = None
        self._collided = set()
        self._last_traj = None
        self._last_plan_step = None
        self._last_dense = None
        self._route_ids_raw = list(initialization.route_roadblock_ids)
        # deterministic per scenario: a process-wide counter made RRT*'s seed (crc32 of the frame
        # token) depend on how many scenarios the ray worker had run before
        g = initialization.mission_goal
        key = ",".join(map(str, initialization.route_roadblock_ids)) + f"|{g.x:.2f},{g.y:.2f},{g.heading:.3f}"
        self._scene_id = f"nuplan_{zlib.crc32(key.encode()):08x}"
        self._stats = dict(plans=0, fallbacks=0, errors=0, ms=[], tiers={}, stitched=0, src_fail=0)
        with use_ego_vehicle(self._ego):
            self._planner = get_cplan_planner(self._planner_name, self._planner_params)
            self._planner.reset()

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """Plan one simulation step, or reuse the last trajectory between replans.

        Builds the route at the first call, picks the start state (`start_mode` / `stitch`), builds the
        frame, runs the cplan planner and converts the plan. Adapter or planner errors, composite exceptions
        and non-finite plans give the straight braking fallback (logged and counted).

        Args:
            current_input: nuPlan PlannerInput (ego state / observation history, iteration, traffic lights).

        Returns:
            InterpolatedTrajectory of rear-axle EgoStates in nuPlan's global frame, from now to `horizon` s
            at `sample_dt`.

        Raises:
            ConfigurationError: If the planner raises one (e.g. path source "route" without a route).
        """
        ego_state, observation = current_input.history.current_state
        step = int(current_input.iteration.index)
        if (
            self._last_traj is not None
            and step - self._last_plan_step < self._opt["replan_every"]
            and self._last_traj.end_time.time_us >= ego_state.time_point.time_us + 1_000_000
        ):
            return self._last_traj
        t0 = time.perf_counter()
        info = {}
        start = None
        try:
            if self._route is None:
                self._init_route(ego_state)
            start = self._start_state(ego_state)
            frame = self.build_frame(ego_state, observation, current_input.traffic_light_data or [], step, start=start)
            with use_ego_vehicle(self._ego):
                out = self._planner.plan(frame)
            plan, info = out.traj, out.info
        except ConfigurationError:
            raise
        except Exception as e:  # noqa: BLE001  never lose a scenario to an adapter / planner bug: brake, count, log
            logger.exception("cplan adapter step %d failed, braking", step)
            v0 = float(ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
            plan, info = (
                brake_straight(v0, self._opt["fallback_brake"]),
                dict(fallback=f"adapter: {type(e).__name__}: {e}"),
            )
            self._stats["errors"] += 1
        fb = info.get("fallback") if isinstance(info, dict) else None
        bad_plan = not np.all(np.isfinite(np.asarray(plan, float)))
        if (isinstance(fb, str) and fb.startswith("composite exception")) or bad_plan:
            # the Composite reports planner exceptions as a "composite exception" fallback plan, and a non-finite
            # plan would crash the simulation in _to_trajectory; brake straight, log and count instead
            logger.warning("cplan adapter step %d: %s, braking", step, fb if not bad_plan else "non-finite plan")
            v0 = float(ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
            plan, info = (
                brake_straight(v0, self._opt["fallback_brake"]),
                dict(fallback=f"adapter: {fb or 'non-finite plan'}"),
            )
            self._stats["errors"] += 1
        traj = self._to_trajectory(plan, ego_state, start, info)
        self._record(info, time.perf_counter() - t0)
        self._last_traj, self._last_plan_step = traj, step
        self._iteration += 1
        return traj

    def generate_planner_report(self, clear_stats: bool = True):
        """Log plan, fallback and error counts, timing and planner tiers, then return PDM's report.

        Args:
            clear_stats: Passed to AbstractPDMPlanner.generate_planner_report.

        Returns:
            The planner report of AbstractPDMPlanner (computation times).
        """
        st = getattr(self, "_stats", None)
        if st and st["plans"]:
            logger.info(
                "cplan %s: %d plans, %d fallbacks, %d adapter errors, %.1f ms/plan (p95 %.1f), tiers %s, stitched %d, "
                "path source failed %d",
                self._planner_name,
                st["plans"],
                st["fallbacks"],
                st["errors"],
                1000 * np.mean(st["ms"]),
                1000 * np.percentile(st["ms"], 95),
                st["tiers"],
                st.get("stitched", 0),
                st.get("src_fail", 0),
            )
        return super().generate_planner_report(clear_stats)

    def _record(self, info, dt):
        """Count the plan, its fallback / path-source failure / tier, store its time and keep info as last_info."""
        st = self._stats
        st["plans"] += 1
        st["ms"].append(dt)
        info = info if isinstance(info, dict) else {}
        ti = info.get("traj_info", info)
        ti = ti if isinstance(ti, dict) else {}
        if info.get("fallback") or ti.get("fallback"):  # optim reports fallback=None when there was none
            st["fallbacks"] += 1
        if info.get("src_ok") is False:  # composite: path source fell back (straight path)
            st["src_fail"] = st.get("src_fail", 0) + 1
        # lattice tier / optim's chosen initial guess / st mode / dwa output mode
        tier = ti.get("tier") or ti.get("chosen") or ti.get("mode") or ti.get("out_mode")
        if tier:
            st["tiers"][tier] = st["tiers"].get(tier, 0) + 1
        self.last_info = info

    # ------------------------------------------------------------------ route
    def _init_route(self, ego_state):
        """PDM-Closed's centreline (once per scenario); if that fails: straight ahead, logged and flagged."""
        try:
            self._init_route_pdm(ego_state)
            self._route["ok"] = True
        except Exception:  # noqa: BLE001
            logger.exception("cplan adapter: route centreline failed, using a straight line along the ego heading")
            ra = ego_state.rear_axle
            xy = np.array([ra.x, ra.y]) + np.outer(
                np.arange(-10.0, 300.0, 1.0), [np.cos(ra.heading), np.sin(ra.heading)]
            )
            s = F.arclength(xy)
            seg = dict(id="none", s0=0.0, s1=float(s[-1]), lane=None, connector=False, speed_limit=None)
            self._route = dict(xy=xy, s=s, segs=[seg], ids={}, seg_heading=np.full(len(xy) - 1, ra.heading), ok=False)

    def _init_route_pdm(self, ego_state):
        """PDM-Closed's centreline: route correction, starting lane, Dijkstra over on-route lanes."""
        self._route_roadblock_correction(ego_state)
        self._drivable_area_map = get_drivable_area_map(self._map_api, ego_state, self._map_radius)
        lane = self._get_starting_lane(ego_state)
        # Looping missions list roadblocks twice; PDM's dedup keeps the first occurrence, so an ego on a roadblock
        # whose first occurrence is near the end of the list got a route of a few metres (then straight on).
        # Route = the raw list from the ego's roadblock onward (deduplicated), when it repeats roadblocks.
        raw = getattr(self, "_route_ids_raw", None) or []
        rb0 = str(lane.get_roadblock_id())
        if self._opt.get("loop_route_fix") and len(set(raw)) < len(raw) and rb0 in raw:
            ahead = list(dict.fromkeys(raw[raw.index(rb0) :]))
            keys = list(self._route_roadblock_dict.keys())
            if len(ahead) > (len(keys) - keys.index(rb0) if rb0 in keys else 0):
                self._load_route_dicts(ahead)
                self._route_roadblock_correction(ego_state)
                lane = self._get_starting_lane(ego_state)
                logger.info("cplan adapter: looping route, roadblocks re-ordered from the ego's roadblock %s", rb0)
        roadblock_ids = list(self._route_roadblock_dict.keys())
        start = int(np.argmax(np.array(roadblock_ids) == lane.get_roadblock_id()))
        window = list(self._route_roadblock_dict.values())[start : start + 30]
        route_plan, _ = Dijkstra(lane, list(self._route_lane_dict.keys())).search(window[-1])
        xy, segs = [], []
        s_acc = 0.0
        for ln in route_plan:
            pts = np.array([[p.x, p.y] for p in ln.baseline_path.discrete_path], float)
            L = float(F.arclength(pts)[-1]) if len(pts) > 1 else 0.0
            if xy:  # consecutive baselines usually share their joint point: keep it once
                gap = float(np.linalg.norm(pts[0] - xy[-1][-1]))
                s0 = s_acc + gap  # this lane starts at its own first point (= the joint)
                if gap <= 1e-3:
                    pts = pts[1:]
                if len(pts) == 0:
                    continue
            else:
                s0 = 0.0
            segs.append(
                dict(
                    id=str(ln.id),
                    s0=s0,
                    s1=s0 + L,
                    lane=ln,
                    connector=isinstance(ln, LaneConnector),
                    speed_limit=ln.speed_limit_mps,
                )
            )
            s_acc = s0 + L
            xy.append(pts)
        xy = np.concatenate(xy, 0)
        keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
        xy = xy[keep]
        if self._opt.get("route_smooth", 0.0) > 0:
            xy, segs = _smooth_route(xy, segs, self._opt["route_smooth"])
        dxy = np.diff(xy, axis=0)
        self._route = dict(
            xy=xy,
            s=F.arclength(xy),
            segs=segs,
            ids={sg["id"]: sg for sg in segs},
            seg_heading=np.arctan2(dxy[:, 1], dxy[:, 0]),
        )

    def _route_state(self, ego_xy, ego_yaw):
        """Return the arclength and lateral offset of the ego on the centreline (and remember the arclength).

        Search window [s - 10, s + 40] m around the previous arclength (keeps the projection on the right
        branch where the route passes itself); if the ego is > 2 m off there, the nearest segment of the whole
        centreline with a heading within 90 deg of the ego's is taken when it is closer (first step: always).
        """
        R = self._route
        aligned = np.abs(F.wrap(R["seg_heading"] - ego_yaw)) < np.pi / 2
        s = d = None
        if self._s_ego is not None:
            s, d, _ = F.project_point(R["xy"], R["s"], ego_xy, self._s_ego - 10.0, self._s_ego + 40.0)
        if s is None or abs(d) > 2.0:
            sg, dg, _ = F.project_point(R["xy"], R["s"], ego_xy, seg_mask=aligned)
            if s is None or abs(dg) < abs(d) - 0.5:
                s, d = sg, dg
        self._s_ego = s
        return s, d

    def _segment_at(self, s):
        """Route segment (lane or connector dict) containing arclength s; first / last segment outside the route."""
        for sg in self._route["segs"]:
            if sg["s0"] - 1e-6 <= s <= sg["s1"] + 1e-6:
                return sg
        return self._route["segs"][-1] if s > 0 else self._route["segs"][0]

    # ------------------------------------------------------------------ start state
    def _measured_state(self, ego_state):
        """Return (x, y, yaw, v, a, yaw rate, False, curvature) of the rear axle as measured.

        Curvature is tan(steering angle) / wheel base; global frame.
        """
        ra = ego_state.rear_axle
        dyn = ego_state.dynamic_car_state
        v0 = float(dyn.rear_axle_velocity_2d.x)
        w0 = float(dyn.angular_velocity)
        if self._opt.get("yaw_rate_from_steering"):
            w0 = v0 * float(np.tan(ego_state.tire_steering_angle)) / float(self._vehicle_params.wheel_base)
        kap = float(np.tan(ego_state.tire_steering_angle)) / float(self._vehicle_params.wheel_base)
        return (float(ra.x), float(ra.y), float(ra.heading), v0, float(dyn.rear_axle_acceleration_2d.x), w0, False, kap)

    def _start_state(self, ego_state):
        """Return the state the plan starts from: (x, y, yaw, v, a, yaw rate, flag, curvature), global, rear axle.

        The flag is False for the measured state, else truthy (True, "lon" or "route"). Default: the measured state;
        start_mode != "measured" delegates to _start_from_route / _start_from_plan. With `stitch` (lateral trajectory
        stitching, as in Werling et al. 2010 / Apollo): the measured rear axle is projected onto the path of the
        previous output trajectory (its part from now to now + stitch_window); if it is within stitch_max_lat /
        stitch_max_yaw of it, the plan starts at the projection with the path's heading and yaw rate = v * path
        curvature; speed and acceleration stay measured (longitudinal unchanged). The output then continues the previous
        plan's path and nuPlan's LQR tracker removes the tracking error, instead of every plan restarting from the
        deviated pose and heading (which closes the loop through the planner and can make the lattice oscillate around
        the centreline with growing amplitude in curves).
        """
        o = self._opt
        ra = ego_state.rear_axle
        meas = self._measured_state(ego_state)
        v0, a0 = meas[3], meas[4]
        D = self._last_dense
        if o["start_mode"] == "route":
            return self._start_from_route(meas)
        if o["start_mode"] != "measured":
            return self._start_from_plan(ego_state, meas, D)
        if not o["stitch"] or D is None:
            return meas
        t_now = ego_state.time_point.time_us
        sel = (D["t_us"] >= t_now - 100_000) & (D["t_us"] <= t_now + o["stitch_window"] * 1e6)
        if sel.sum() < 2:
            return meas
        xy, yaw, kap = D["xy"][sel], D["yaw"][sel], D["kappa"][sel]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if seg.sum() < 0.05:  # previous plan stands still: nothing to stitch to
            return meas
        q = np.array([ra.x, ra.y])
        a, b = xy[:-1], xy[1:]
        ab = b - a
        L2 = np.maximum((ab**2).sum(1), 1e-12)
        u = np.clip(((q - a) * ab).sum(1) / L2, 0.0, 1.0)
        proj = a + u[:, None] * ab
        dist = np.linalg.norm(q - proj, axis=1)
        i = int(np.argmin(dist))
        y_p = float(yaw[i] + u[i] * F.wrap(yaw[i + 1] - yaw[i]))
        k_p = float(kap[i] + u[i] * (kap[i + 1] - kap[i]))
        if dist[i] > o["stitch_max_lat"] or abs(float(F.wrap(ra.heading - y_p))) > o["stitch_max_yaw"]:
            return meas
        return (float(proj[i, 0]), float(proj[i, 1]), y_p, v0, a0, max(v0, 0.0) * k_p, True, k_p)

    def _start_from_route(self, meas):
        """Return the start state for start_mode "route" (projection onto the route centreline).

        Plan from the projection of the measured rear axle onto the route centreline, with the centreline's heading and
        curvature there (speed / acceleration measured), as PDM-Closed's proposals start on their path. The output
        trajectory then starts on the centreline, so nuPlan's LQR tracker sees the ego's lateral and heading error at t0
        and corrects it; with the measured start every output begins exactly at the ego pose, the tracker's initial
        error is identically 0 and only the replanning closes the loop. Measured start when the ego is more than
        route_start_max_lat / _yaw off (or the route failed).
        """
        o, R = self._opt, self._route
        if R is None or not R.get("ok", False):
            return meas
        s, d = self._route_state(np.array(meas[:2], float), meas[2])
        L = float(R["s"][-1])
        pts = F.interp_polyline(
            R["xy"], R["s"], np.clip(np.array([s - 1.0, s + 1.0, s - 3.0, s - 1.0, s + 1.0, s + 3.0]), 0, L)
        )
        h = float(np.arctan2(*(pts[1] - pts[0])[::-1]))
        h_a = float(np.arctan2(*(pts[3] - pts[2])[::-1]))
        h_b = float(np.arctan2(*(pts[5] - pts[4])[::-1]))
        span = float(np.linalg.norm(pts[4] - pts[3])) + 2.0
        k = float(F.wrap(h_b - h_a)) / max(span, 1.0)
        if abs(d) > o["route_start_max_lat"] or abs(float(F.wrap(meas[2] - h))) > o["route_start_max_yaw"]:
            return meas
        p = F.interp_polyline(R["xy"], R["s"], s)
        v0 = meas[3]
        f = o.get("route_start_frac", 1.0)
        if f < 1.0:  # partial anchor: between the measured pose and the projection
            p = np.asarray(meas[:2], float) + f * (np.asarray(p, float) - np.asarray(meas[:2], float))
            h = float(meas[2] + f * F.wrap(h - meas[2]))
            k = f * k + (1 - f) * meas[7]
        return (float(p[0]), float(p[1]), h, v0, meas[4], max(v0, 0.0) * k, "route", k)

    def _start_from_plan(self, ego_state, meas, D):
        """Return the start state for start_mode plan_lon / plan_full (previous output trajectory at now).

        State of the previous output trajectory at the current time (linear interpolation of its 0.1 s states).
        plan_lon: measured pose and yaw rate, the plan's speed and acceleration (longitudinal stitching: consecutive
        plans share a continuous speed / acceleration profile; nuPlan's LQR takes the speed error). plan_full: also the
        plan's pose and curvature (yaw rate = v kappa); the LQR removes the pose deviation. Falls back to the measured
        state when the deviation exceeds start_max_*.
        """
        o = self._opt
        if D is None or "v" not in D:
            return meas
        t_now = ego_state.time_point.time_us
        tq = D["t_us"]
        if not (tq[0] <= t_now <= tq[-1]) or len(tq) < 2:
            return meas
        f = lambda arr: float(np.interp(t_now, tq, arr))  # noqa: E731
        v_p, a_p, k_p = f(D["v"]), f(D["a"]), f(D["kappa"])
        if abs(v_p - meas[3]) > o["start_max_dv"]:
            return meas
        if o["start_mode"] == "plan_lon":
            return (meas[0], meas[1], meas[2], v_p, a_p, meas[5], "lon", meas[7])
        x_p, y_p = f(D["xy"][:, 0]), f(D["xy"][:, 1])
        h_p = float(np.interp(t_now, tq, np.unwrap(D["yaw"])))
        dx, dy = meas[0] - x_p, meas[1] - y_p
        lat = -dx * np.sin(h_p) + dy * np.cos(h_p)
        lon = dx * np.cos(h_p) + dy * np.sin(h_p)
        if (
            abs(lat) > o["start_max_lat"]
            or abs(lon) > o["start_max_lon"]
            or abs(float(F.wrap(meas[2] - h_p))) > o["start_max_yaw"]
        ):
            return meas
        return (x_p, y_p, h_p, v_p, a_p, max(v_p, 0.0) * k_p, True, k_p)

    # ------------------------------------------------------------------ frame
    def build_frame(self, ego_state, observation, traffic_light_data, step: int = 0, start=None) -> PerceptionFrame:
        """Build the PerceptionFrame of the current step (see the module docstring for what goes into it).

        Needs the route (built by the first
        [`compute_planner_trajectory`][cplan_nuplan.adapter.ClassicalNuPlanPlanner.compute_planner_trajectory] call).
        The frame is the cplan frame of the start pose (origin on the rear axle, x right, y forward, metres).
        `frame.extra` holds `dataset="nuplan"`, `route_centerline` ((P, 2)), `route_ok`, `route_s`, `route_offset`,
        `speed_limit` (m/s), `command_x`, `command_s3`, `lane_id`, `virtual_agents` (bool per agent,
        True for red-light boxes), `agent_tokens`, `red_lights` (one info dict per red light),
        `first_frame`, `ego_global` (x, y, heading of the start pose) and `ego_curvature` (1/m or None).
        UniAD's plans are NaN.

        Args:
            ego_state: nuPlan EgoState (measured).
            observation: DetectionsTracks of the current step.
            traffic_light_data: Iterable of nuPlan TrafficLightStatusData.
            step: Simulation iteration, used in the frame token.
            start: `(x, y, yaw, v, a, yaw rate, stitched[, curvature])` the plan starts from, global frame
                (`_start_state`); None means the measured state.

        Returns:
            The PerceptionFrame, with constant-velocity forecasts (cplan.predict.cv_frame) and the union
            occupancy raster of vehicle boxes at t = 0 ... 2 s.
        """
        o = self._opt
        if start is None:
            start = self._measured_state(ego_state)
        ego_xy, ego_yaw = np.array(start[:2], float), float(start[2])
        v0, a0, w0 = float(start[3]), float(start[4]), float(start[5])
        if start[6]:
            self._stats["stitched"] = self._stats.get("stitched", 0) + 1

        # --- route centreline (cplan frame, from the ego's projection forward), speed limit, command
        R = self._route
        s_ego, d_ego = self._route_state(ego_xy, ego_yaw)
        s_end = min(s_ego + o["route_ahead"], R["s"][-1])
        s_q = np.r_[np.arange(s_ego, s_end, o["route_ds"]), s_end] if s_end > s_ego + 1e-3 else np.array([s_ego])
        line_g = F.interp_polyline(R["xy"], R["s"], s_q)
        line = F.global_to_local(line_g, ego_xy, ego_yaw)
        if len(line) < 2:  # route exhausted: continue along the last centreline heading
            h = F.heading_at(R["xy"], R["s"], R["s"][-1])
            line_g = line_g[-1] + np.outer(np.arange(0, o["route_ahead"], 1.0), [np.cos(h), np.sin(h)])
            line = F.global_to_local(line_g, ego_xy, ego_yaw)
        command, cmd_x, cmd_s3 = F.command_from_line(line, v0, a0)
        seg = self._segment_at(s_ego)
        lim = seg["speed_limit"]
        speed_limit = float(lim) if lim is not None and np.isfinite(lim) and lim > 0 else o["speed_limit_fallback"]
        speed_limit *= o["speed_limit_scale"]

        # --- tracked objects
        objs = [ob for ob in observation.tracked_objects if ob.tracked_object_type != TrackedObjectType.EGO]
        if objs:
            cen = np.array([[ob.box.center.x, ob.box.center.y] for ob in objs])
            near = np.linalg.norm(cen - ego_xy, axis=1) <= o["agent_radius"]
            objs = [ob for ob, k in zip(objs, near) if k]
        if o["ignore_collided"] and objs:
            ego_poly = ego_state.car_footprint.geometry
            ctr = np.array([[ob.box.center.x, ob.box.center.y] for ob in objs])
            close = np.linalg.norm(ctr - np.array([ego_state.center.x, ego_state.center.y]), axis=1) < 15.0
            for ob, c in zip(objs, close):
                if c and ob.box.geometry.intersects(ego_poly):
                    self._collided.add(ob.track_token)
            objs = [ob for ob in objs if ob.track_token not in self._collided]
        n = len(objs)
        xy_g = np.array([[ob.box.center.x, ob.box.center.y] for ob in objs]).reshape(n, 2)
        yaw_g = np.array([ob.box.center.heading for ob in objs], float)
        size = np.array([[ob.box.length, ob.box.width] for ob in objs], float).reshape(n, 2)
        vel_g = np.array(
            [
                [ob.velocity.x, ob.velocity.y] if getattr(ob, "velocity", None) is not None else [0.0, 0.0]
                for ob in objs
            ],
            float,
        ).reshape(n, 2)
        vel_g = np.where(np.isfinite(vel_g), vel_g, 0.0)
        labels = np.array([_LABEL.get(ob.tracked_object_type, CLASSES.index("traffic_cone")) for ob in objs], int)
        tokens = [ob.track_token for ob in objs]
        xy = F.global_to_local(xy_g, ego_xy, ego_yaw).reshape(n, 2)
        yaw = F.yaw_global_to_local(yaw_g, ego_yaw).reshape(n)
        vel = F.vec_global_to_local(vel_g, ego_yaw).reshape(n, 2)
        keep = np.ones(n, bool)
        if o["drop_followers"] and n:
            ext_y = 0.5 * (size[:, 0] * np.abs(np.sin(yaw)) + size[:, 1] * np.abs(np.cos(yaw)))
            keep &= ~((xy[:, 1] + ext_y < -self._ego.rear) & (np.abs(xy[:, 0]) < o["follower_halfwidth"]))
        if o["reach_filter"] and n:
            keep &= self._reachable(xy, size, vel, labels, v0)
        xy, yaw, size, vel, labels = xy[keep], yaw[keep], size[keep], vel[keep], labels[keep]
        tokens = [t for t, k in zip(tokens, keep) if k]

        # --- red lights -> virtual stopped boxes
        vb, tl_info = (
            self._red_light_boxes(traffic_light_data, s_ego, v0) if o["red_lights"] else (np.zeros((0, 5)), [])
        )
        virtual = np.r_[np.zeros(len(xy), bool), np.ones(len(vb), bool)]
        if len(vb):
            xy = np.vstack([xy, F.global_to_local(vb[:, :2], ego_xy, ego_yaw)])
            yaw = np.r_[yaw, F.yaw_global_to_local(vb[:, 2], ego_yaw)]
            size = np.vstack([size, vb[:, 3:5]])
            vel = np.vstack([vel, np.zeros((len(vb), 2))])
            labels = np.r_[labels, np.full(len(vb), CLASSES.index("car"))]
            tokens += [f"red_light_{i}" for i in range(len(vb))]
        na = len(xy)
        agents = Agents(
            xy=xy.reshape(na, 2),
            size=size.reshape(na, 2),
            yaw=yaw.reshape(na),
            vel=vel.reshape(na, 2),
            labels=labels.astype(int),
            scores=np.ones(na),
            forecasts=np.zeros((na, 1, 12, 2)),
            mode_probs=np.ones((na, 1)),
        )

        # --- maps
        drivable, lanes = self._raster.rasterize(ego_xy, ego_yaw)
        # occupancy t = 0, .5, ..., 2 s: vehicle boxes (incl. virtual red-light boxes) at their constant-velocity
        # positions with the current yaw, as cplan.predict.cv_frame, drawn as a union (frames.rasterise_boxes_union)
        veh = np.isin(agents.labels, VEHICLE_IDS)
        occ = np.stack(
            [
                F.rasterise_boxes_union(
                    OCC_GRID, agents.xy[veh] + agents.vel[veh] * (k * DT), agents.yaw[veh], agents.size[veh]
                )
                for k in range(5)
            ]
        )
        nan_plan = np.full((6, 2), np.nan)
        frame = PerceptionFrame(
            token=f"{self._scene_id}_{step}",
            scene=self._scene_id,
            index=int(self._iteration),
            command=int(command),
            ego_speed=v0,
            ego_accel=a0,
            ego_yaw_rate=w0,
            agents=agents,
            occupancy=occ,
            drivable=drivable,
            lanes=lanes,
            uniad_plan=nan_plan,
            uniad_plan_pre_optim=nan_plan.copy(),
            extra=dict(
                dataset="nuplan",
                route_centerline=line,
                route_ok=R["ok"],
                route_s=float(s_ego),
                route_offset=float(d_ego),
                speed_limit=float(speed_limit),
                command_x=cmd_x,
                command_s3=cmd_s3,
                lane_id=seg["id"],
                virtual_agents=virtual,
                agent_tokens=tokens,
                red_lights=tl_info,
                first_frame=self._iteration == 0,
                ego_global=(float(ego_xy[0]), float(ego_xy[1]), ego_yaw),
                ego_curvature=float(start[7]) if len(start) > 7 else None,
            ),
        )
        frame = cv_frame(frame, occ_score_thresh=0.3)  # constant-velocity forecasts (one mode, 12 steps)
        frame.occupancy = occ  # union raster (cv_frame's is even-odd)
        return frame

    def _reachable(self, xy, size, vel, labels, v0, horizon=3.0):
        """Return a bool mask of agents that can come within reach_margin of the ego within `horizon` s.

        Agents move at constant velocity; the ego's reach is v0 t + reach_accel t^2 / 2 plus its farthest cover
        point. Vehicles in the forward corridor (|x| < 8 m, 0 < y < 80 m) are always kept (lead following).
        """
        o, e = self._opt, self._ego
        t = np.arange(0.0, horizon + 1e-9, 0.25)
        pos = xy[:, None, :] + vel[:, None, :] * t[None, :, None]
        ego_r = np.hypot(e.front, e.width / 2) + 1.0  # rear axle -> farthest cover point
        R = (
            max(v0, 0.0) * t
            + 0.5 * o["reach_accel"] * t**2
            + ego_r
            + 0.5 * np.hypot(size[:, :1], size[:, 1:])
            + o["reach_margin"]
        )
        near = (np.linalg.norm(pos, axis=-1) < R).any(1)
        lead = np.isin(labels, VEHICLE_IDS) & (np.abs(xy[:, 0]) < 8.0) & (xy[:, 1] > 0) & (xy[:, 1] < 80.0)
        return near | lead

    def _red_light_boxes(self, traffic_light_data, s_ego, v0):
        """Return (K, 5) global boxes x, y, heading, length, width at RED connectors on the route, and their info.

        Stop line = the connector's start s_a (along the centreline). Logged egos stop with the nose up to
        ~1.5 m past it, so a nose over the line alone does not mean "already in the intersection":

        - rear bumper past s_a (ego inside the connector): ignored (clear the intersection)
        - nose more than tl_commit past s_a while faster than tl_creep_speed: ignored (entered at speed)
        - cannot stop before s_a even with tl_brake m/s^2 (dilemma zone): ignored
        - otherwise boxes with their rear edge at max(s_a, nose + tl_gap): a stopped ego holds where it is.
        """
        o, R, e = self._opt, self._route, self._ego
        boxes, info = [], []
        s_front = s_ego + e.front
        for data in traffic_light_data:
            if data.status != TrafficLightStatusType.RED:
                continue
            sg = R["ids"].get(str(data.lane_connector_id))
            if sg is None:
                continue
            s_a = sg["s0"]
            d = s_a - s_front
            v = max(v0, 0.0)
            if (
                s_ego - e.rear > s_a
                or (d < -o["tl_commit"] and v > o["tl_creep_speed"])
                or (d >= -o["tl_commit"] and d < v * v / (2 * o["tl_brake"]) - o["tl_commit"])
                or s_a - s_ego > o["tl_max_dist"]
            ):
                continue
            s_a = max(s_a, s_front + o["tl_gap"])
            width = _lane_width(sg)
            total = width + 2 * o["tl_lateral_margin"]
            k = max(int(math.ceil(total / o["tl_box_width"])), 1)
            sc = s_a + o["tl_box_depth"] / 2
            p = F.interp_polyline(R["xy"], R["s"], sc)
            h = F.heading_at(R["xy"], R["s"], sc)
            nrm = np.array([-np.sin(h), np.cos(h)])
            for j in range(k):
                c = p + ((j - (k - 1) / 2) * o["tl_box_width"]) * nrm
                boxes.append([c[0], c[1], h, o["tl_box_depth"], o["tl_box_width"]])
            info.append(
                dict(
                    connector=sg["id"],
                    dist=float(sg["s0"] - s_front),
                    box_s=float(s_a - s_ego),
                    n_boxes=k,
                    lane_width=width,
                )
            )
        return np.array(boxes, float).reshape(-1, 5), info

    # ------------------------------------------------------------------ output
    def _to_trajectory(self, plan, ego_state, start=None, info=None) -> InterpolatedTrajectory:
        """Convert a plan (cplan frame of `start`, default the measured state) into rear-axle EgoStates from now.

        Also stores the dense plan (before any time advance) for the start-state modes.
        """
        o, vp = self._opt, self._vehicle_params
        ra = ego_state.rear_axle
        if start is None:
            start = (
                float(ra.x),
                float(ra.y),
                float(ra.heading),
                float(ego_state.dynamic_car_state.rear_axle_velocity_2d.x),
            )
        x0, y0, h0, v0 = (float(v) for v in start[:4])
        native = _native_dense(info) if o.get("native_dense") else None
        if native is None and o.get("native_xy8"):
            x8 = _native_xy8(info, plan)
            if x8 is not None:
                plan = x8
                self._stats["native8"] = self._stats.get("native8", 0) + 1
        n_adv = int(round(o.get("time_advance", 0.0) / o["sample_dt"]))
        hor = o["horizon"] + n_adv * o["sample_dt"]
        if native is not None:
            D = dense_from_native(native, hor, o["sample_dt"])
            self._stats["native"] = self._stats.get("native", 0) + 1
        else:
            D = dense_states(plan, v0, hor, o["sample_dt"], robust=o.get("dense_robust", False))
        xy = F.local_to_global(D["xy"], [x0, y0], h0)
        yaw = D["yaw"] + h0 - np.pi / 2
        t0 = ego_state.time_point.time_us
        self._last_dense = dict(
            t_us=t0 + np.round(D["t"] * 1e6).astype(np.int64),
            xy=xy,
            yaw=np.asarray(yaw, float),
            kappa=np.asarray(D["kappa"], float),
            v=np.asarray(D["v"], float),
            a=np.asarray(D["a"], float),
        )
        if n_adv and o.get("time_advance_mode", "full") == "lateral":
            # steering lead only: heading / curvature at t from the plan at t + time_advance, positions / speeds kept
            m = len(D["t"]) - n_adv
            D = dict(D, t=D["t"][:m], xy=D["xy"][:m], v=D["v"][:m], a=D["a"][:m], kappa=D["kappa"][n_adv:])
            xy, yaw = xy[:m], yaw[n_adv:]
        elif (
            n_adv
        ):  # time advance: output state at t = plan state at t + time_advance (the plan itself stays in _last_dense)
            D = dict(
                D,
                t=D["t"][: len(D["t"]) - n_adv],
                xy=D["xy"][n_adv:],
                yaw=D["yaw"][n_adv:],
                v=D["v"][n_adv:],
                a=D["a"][n_adv:],
                kappa=D["kappa"][n_adv:],
            )
            xy, yaw = xy[n_adv:], yaw[n_adv:]
        states = []
        for k in range(len(D["t"])):
            kap, v = float(D["kappa"][k]), float(D["v"][k])
            states.append(
                EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(float(xy[k, 0]), float(xy[k, 1]), float(yaw[k])),
                    rear_axle_velocity_2d=StateVector2D(v, 0.0),
                    rear_axle_acceleration_2d=StateVector2D(float(D["a"][k]), 0.0),
                    tire_steering_angle=float(np.arctan(vp.wheel_base * kap)),
                    time_point=TimePoint(int(t0 + round(D["t"][k] * 1e6))),
                    vehicle_parameters=vp,
                    is_in_auto_mode=True,
                    angular_vel=v * kap,
                    angular_accel=0.0,
                )
            )
        return InterpolatedTrajectory(states)


def _native_xy8(info, plan):
    """Return info["xy_out8"] (composite: in info["traj_info"]) if it continues the 6 waypoints `plan`, else None."""
    if not isinstance(info, dict):
        return None
    x = info.get("xy_out8")
    if x is None and isinstance(info.get("traj_info"), dict):
        x = info["traj_info"].get("xy_out8")
    if x is None or np.shape(x) != (8, 2):
        return None
    x = np.asarray(x, float)
    return x if np.all(np.isfinite(x)) and np.allclose(x[:6], plan, atol=1e-6) else None


def _native_dense(info):
    """Return the valid info["dense"] of the trajectory planner (composite: in info["traj_info"]), else None."""
    if not isinstance(info, dict):
        return None
    d = info.get("dense")
    if d is None and isinstance(info.get("traj_info"), dict):
        d = info["traj_info"].get("dense")
    if not isinstance(d, dict) or not all(k in d for k in ("t", "xy", "yaw", "v", "a", "kappa")):
        return None
    if not all(np.all(np.isfinite(np.asarray(d[k], float))) for k in ("xy", "yaw", "v", "a", "kappa")):
        return None
    return d


def _smooth_route(xy, segs, sigma, ds=0.25):
    """Smooth a centreline polyline with a Gaussian (sigma m along the arclength), resampled every ds m.

    Ends are extended straight along their tangents before filtering (no shrinkage at the ends). Segment
    arclengths s0 / s1 are mapped onto the new line. Lines shorter than 4 ds are returned unchanged.
    """
    S = F.arclength(xy)
    if S[-1] < 4 * ds:
        return xy, segs
    sq = np.r_[np.arange(0.0, S[-1], ds), S[-1]]
    P = F.interp_polyline(xy, S, sq)
    m = int(math.ceil(3 * sigma / ds))
    t0 = P[1] - P[0]
    t0 /= max(np.linalg.norm(t0), 1e-9)
    t1 = P[-1] - P[-2]
    t1 /= max(np.linalg.norm(t1), 1e-9)
    k = np.arange(1, m + 1)[:, None] * ds
    ext = np.vstack([P[0] - k[::-1] * t0, P, P[-1] + k * t1])
    w = np.exp(-0.5 * (np.arange(-m, m + 1) * ds / sigma) ** 2)
    w /= w.sum()
    Q = np.stack([np.convolve(ext[:, 0], w, mode="valid"), np.convolve(ext[:, 1], w, mode="valid")], 1)
    S2 = F.arclength(Q)
    segs = [dict(sg, s0=float(np.interp(sg["s0"], sq, S2)), s1=float(np.interp(sg["s1"], sq, S2))) for sg in segs]
    return Q, segs


def _lane_width(seg, default=3.5):
    """Lane width at the segment start (clipped to 2.5 ... 6 m, default if unavailable), cached in the segment."""
    if "width" not in seg:
        try:
            ln = seg["lane"]
            l0, r0 = ln.left_boundary.discrete_path[0], ln.right_boundary.discrete_path[0]
            w = float(np.hypot(l0.x - r0.x, l0.y - r0.y))
            seg["width"] = float(np.clip(w, 2.5, 6.0)) if np.isfinite(w) else default
        except Exception:  # noqa: BLE001
            seg["width"] = default
    return seg["width"]


def get_cplan_planner(name: str, params: dict):
    """Build a cplan planner by registry name with params, as the adapter does.

    Args:
        name: Planner registry name or composite (cplan.planners.get_planner).
        params: Flat params with dotted keys ([`flatten_params`][cplan_nuplan.adapter.flatten_params]).

    Returns:
        The cplan planner instance.

    Raises:
        KeyError: For an unknown planner name.
        ValueError: For unknown params.
    """
    from cplan.planners import get_planner

    return get_planner(name, **params)
