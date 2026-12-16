"""Synthetic PerceptionFrames for the core unit tests (no dataset needed).

Planning frame of cplan.interface: ego at the origin heading +y, x right, metres, seconds.
"""

from __future__ import annotations

import numpy as np

from cplan.interface import LANE_GRID, MAP_GRID, OCC_GRID, Agents, PerceptionFrame
from cplan.predict import rasterise_boxes
from cplan.refline import STRAIGHT

N_FC = 12  # forecast steps of 0.5 s (UniAD)


def agents(boxes=()) -> Agents:
    """Agents from a list of dicts with keys xy, size (length, width), yaw, vel, label (default car)."""
    n = len(boxes)
    if n == 0:
        return Agents(
            xy=np.zeros((0, 2)),
            size=np.zeros((0, 2)),
            yaw=np.zeros(0),
            vel=np.zeros((0, 2)),
            labels=np.zeros(0, int),
            scores=np.zeros(0),
            forecasts=np.zeros((0, 1, N_FC, 2)),
            mode_probs=np.zeros((0, 1)),
        )
    xy = np.array([b["xy"] for b in boxes], float)
    vel = np.array([b.get("vel", (0.0, 0.0)) for b in boxes], float)
    t = 0.5 * np.arange(1, N_FC + 1)
    fc = xy[:, None, None, :] + vel[:, None, None, :] * t[None, None, :, None]
    return Agents(
        xy=xy,
        size=np.array([b.get("size", (4.5, 1.9)) for b in boxes], float),
        yaw=np.array([b.get("yaw", np.pi / 2) for b in boxes], float),
        vel=vel,
        labels=np.array([b.get("label", 0) for b in boxes], int),
        scores=np.array([b.get("score", 0.9) for b in boxes], float),
        forecasts=fc,
        mode_probs=np.ones((n, 1)),
    )


def _mask(grid, inside) -> np.ndarray:
    r, c = np.mgrid[0 : grid.size, 0 : grid.size]
    xy = grid.cell_centres(r, c)
    return inside(xy[..., 0], xy[..., 1])


def straight_road(half_width: float = 5.25):
    """Drivable mask of a straight road |x| < half_width and its contour lane layer."""
    drv = _mask(MAP_GRID, lambda x, y: np.abs(x) < half_width)
    edge = _mask(LANE_GRID, lambda x, y: np.abs(np.abs(x) - half_width) < 0.3)
    return drv, edge


def curved_road(radius: float = 30.0, half_width: float = 5.25, left: bool = True):
    """Road curving left (centre at (-radius, 0)) or right, starting straight ahead at the ego."""
    cx = -radius if left else radius

    def inside(x, y):
        d = np.hypot(x - cx, y)
        on_arc = (np.abs(d - radius) < half_width) & (y >= 0)
        behind = (y < 0) & (np.abs(x) < half_width)
        return on_arc | behind

    def edge(x, y):
        d = np.hypot(x - cx, y)
        return (np.abs(np.abs(d - radius) - half_width) < 0.3) & (y >= 0)

    return _mask(MAP_GRID, inside), _mask(LANE_GRID, edge)


def make_frame(
    speed: float = 8.0,
    boxes=(),
    road: str = "straight",
    command: int = STRAIGHT,
    yaw_rate: float = 0.0,
    accel: float = 0.0,
    token: str = "synthetic",
) -> PerceptionFrame:
    """A frame on a synthetic road with the given agents; occupancy = vehicle boxes moved at their velocity."""
    if road == "straight":
        drv, contour = straight_road()
    elif road == "narrow":  # single lane: no room to pass a stopped car
        drv, contour = straight_road(half_width=2.0)
    elif road == "curve_left":
        drv, contour = curved_road(left=True)
    elif road == "empty":
        drv, contour = np.ones((200, 200), bool), np.zeros((200, 200), bool)
    else:
        raise ValueError(road)
    a = agents(boxes)
    occ = np.zeros((5, 200, 200), bool)
    for k in range(5):
        occ[k] = rasterise_boxes(a.xy + a.vel * (0.5 * k), a.yaw, a.size, OCC_GRID)
    lanes = np.zeros((3, 200, 200), bool)
    lanes[2] = contour
    t = 0.5 * np.arange(1, 7)
    plan = np.stack([np.zeros(6), speed * t], -1)
    return PerceptionFrame(
        token=token,
        scene="synthetic",
        index=0,
        command=command,
        ego_speed=float(speed),
        ego_accel=float(accel),
        ego_yaw_rate=float(yaw_rate),
        agents=a,
        occupancy=occ,
        drivable=drv,
        lanes=lanes,
        uniad_plan=plan,
        uniad_plan_pre_optim=plan.copy(),
    )


STOPPED_CAR_Y = 25.0  # m ahead of the planned point


def scenarios() -> dict:
    """Named frames used across the tests."""
    return {
        "empty": make_frame(speed=6.0, road="empty"),
        "straight": make_frame(speed=8.0),
        "standstill": make_frame(speed=0.0),
        "stopped_car": make_frame(speed=10.0, boxes=[dict(xy=(0.0, STOPPED_CAR_Y))]),
        "blocked_lane": make_frame(speed=10.0, road="narrow", boxes=[dict(xy=(0.0, STOPPED_CAR_Y))]),
        "curve_left": make_frame(speed=7.0, road="curve_left", yaw_rate=7.0 / 30.0),
        "oncoming": make_frame(
            speed=8.0,
            boxes=[dict(xy=(-3.5, 40.0), yaw=-np.pi / 2, vel=(0.0, -8.0)), dict(xy=(4.0, 15.0), vel=(0.0, 8.0))],
        ),
    }
