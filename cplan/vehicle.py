"""Ego footprint and kinematics used by the planners' collision models, switchable per dataset.

Shared component. Default (nuScenes): the Renault Zoe footprint of UniAD's planning metric
(interface.EGO_LENGTH x EGO_WIDTH) with its centre 0.5 m ahead of the planned point.

Other datasets (e.g. the nuPlan example: Chrysler Pacifica, planned point = rear axle) run the planners inside
`use_ego_vehicle(...)`. The setting is a contextvars.ContextVar, so it is local to the current thread
/ task and is restored when the `with` block ends; nothing global changes for other code.

Vehicle-aware modules read `ego_vehicle()` at call time: cplan.collision (ego circles and footprint
points, so everything built on CollisionChecker: speed, st, lattice), cplan.st, cplan.planners.lattice,
cplan.planners.optim (whose NLP is built in the constructor: construct it inside the context;
it refuses to plan under a different vehicle), cplan.planners.astar (grid A* obstacle inflation, Hybrid A*
footprint, bicycle wheel base), cplan.planners.rrt_star (covering-circle inflation, turning radius, ego
checks) and cplan.planners.dwa (reach / rear / box-centre geometry, curvature limit).

Kinematics (optional fields, None on the nuScenes vehicle): `wheel_base` and `turn_radius` (half the
kerb-to-kerb turning circle, used as the minimum radius of the planned point's path). Planner params that
default to None take them from the active vehicle; when the vehicle leaves them None (nuScenes) the
planners keep their own nominal defaults (astar wheelbase 2.6 m; rrt_star r_min_turn 5.0 m; dwa
kappa_max 0.19 1/m), see [`kinematic`][cplan.vehicle.kinematic].

Example:
    ```python
    from cplan.vehicle import EgoVehicle, use_ego_vehicle

    car = EgoVehicle(length=5.2, width=2.3, centre_offset=1.5, name="my_car", wheel_base=3.1)
    with use_ego_vehicle(car):
        out = planner.plan(frame)
    ```
"""

import contextvars
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

from .interface import EGO_LENGTH, EGO_WIDTH


@dataclass(frozen=True)
class EgoVehicle:
    """Rectangular ego footprint relative to the planned reference point (all lengths in m).

    Attributes:
        length: Bumper-to-bumper length in metres.
        width: Width in metres.
        centre_offset: Distance in metres of the box centre ahead of the planned point (the
            trajectory's reference point); negative if the centre is behind it.
        name: Label of the vehicle.
        wheel_base: Wheel base in metres for the bicycle model; None lets planners use their own
            default.
        turn_radius: Minimum turning radius in metres (half the kerb-to-kerb circle); None lets
            planners use their own default.
    """

    length: float  # m, bumper to bumper
    width: float  # m
    centre_offset: float  # m, box centre ahead of the planned point (the trajectory's reference point)
    name: str = ""
    wheel_base: Optional[float] = None  # m (bicycle model); None: planners use their own default
    # m, minimum turning radius (half the kerb-to-kerb circle); None: planner default
    turn_radius: Optional[float] = None

    @property
    def front(self) -> float:
        """Distance in metres from the planned point to the front bumper."""
        return self.centre_offset + self.length / 2

    @property
    def rear(self) -> float:
        """Distance in metres from the planned point back to the rear bumper (positive)."""
        return self.length / 2 - self.centre_offset

    def circle_radius(self, n: int) -> float:
        """Return the radius of each of n circles covering the box along its length.

        Args:
            n: Number of circles (as in cplan.collision.circles).

        Returns:
            Radius in metres, sqrt((length / 2n)^2 + (width / 2)^2).
        """
        return math.sqrt((self.length / (2 * n)) ** 2 + (self.width / 2) ** 2)  # == np.sqrt (both IEEE exact)


NUSCENES_EGO = EgoVehicle(EGO_LENGTH, EGO_WIDTH, 0.5, "nuscenes_zoe")

_EGO = contextvars.ContextVar("cplan_ego_vehicle", default=NUSCENES_EGO)

# Components that read the footprint from ego_vehicle() (stand-alone planners, path sources and
# trajectory planners of cplan.compose). Path sources without footprint (refline, route) count as aware.
VEHICLE_AWARE = dict(
    planners={"constant_velocity", "lattice", "optim", "astar", "hybrid_astar", "rrt_star", "dwa"},
    sources={"refline", "route", "astar", "hybrid_astar", "rrt_star"},
    trajs={"speed", "st", "lattice", "optim", "dwa"},
)


def ego_vehicle() -> EgoVehicle:
    """Return the footprint active in the current context.

    Returns:
        The active EgoVehicle (NUSCENES_EGO unless inside `use_ego_vehicle`).
    """
    return _EGO.get()


def kinematic(value: Optional[float], field: str, nominal: float) -> float:
    """Resolve a kinematic planner param.

    Args:
        value: The planner param; used if not None.
        field: Name of the EgoVehicle field to fall back to ("wheel_base" or "turn_radius").
        nominal: The planner's own nominal (nuScenes) value, used if the vehicle leaves `field` None.

    Returns:
        The resolved value as a float (metres).
    """
    if value is not None:
        return float(value)
    v = getattr(ego_vehicle(), field)
    return float(nominal) if v is None else float(v)


@contextmanager
def use_ego_vehicle(vehicle: EgoVehicle):
    """Plan with `vehicle` as the ego footprint inside the `with` block.

    The previous footprint is restored when the block ends, also on exceptions. The setting is
    local to the current thread / asyncio task.

    Args:
        vehicle: The footprint to activate.

    Yields:
        The activated vehicle.
    """
    token = _EGO.set(vehicle)
    try:
        yield vehicle
    finally:
        _EGO.reset(token)


def is_vehicle_aware(planner_name: str) -> bool:
    """Check whether every component of a planner name reads the active ego footprint.

    Args:
        planner_name: A get_planner name, optionally with `"cv:"` prefix and in `"<src>+<traj>"` form.

    Returns:
        True if the planner (or both the path source and trajectory planner) is in VEHICLE_AWARE.
    """
    name = planner_name[3:] if planner_name.startswith("cv:") else planner_name
    if "+" in name:
        src, traj = name.split("+", 1)
        return src in VEHICLE_AWARE["sources"] and traj in VEHICLE_AWARE["trajs"]
    return name in VEHICLE_AWARE["planners"]
