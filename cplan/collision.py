"""Collision checking against the predicted agents, occupancy and drivable area of a frame.

Shared component used by the speed profile (cplan.speed), the s-t planner (cplan.st) and most planners. It provides
covering-circle and footprint geometry for the ego and the agents, and
[`CollisionChecker`][cplan.collision.CollisionChecker], the predicted world of one frame (agent forecasts, occupancy
grid, drivable mask) queried with candidate ego trajectories.

Boxes are covered by n circles along their length (centres at l/2n, 3l/2n, ... from the rear;
radius sqrt((l/2n)^2 + (w/2)^2)). Ego waypoints are the planned reference point, which on the
default nuScenes vehicle sits 0.5 m behind the ego box centre (as in UniAD's planning metric); other
footprints come from the active vehicle (cplan.vehicle.ego_vehicle()).

Conventions: the planning frame of cplan.interface (x right, y forward, metres; yaw in rad from +x,
so straight ahead is pi/2). Trajectories are (T, 2) or batched (K, T, 2) float arrays of waypoints
at times t in seconds (default DT, 2 DT, ..., i.e. 0.5 s steps starting at 0.5 s).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .interface import DT, MAP_GRID, OCC_GRID, PerceptionFrame
from .vehicle import ego_vehicle

# m, box centre ahead of the planned point (nuScenes default; the functions below read the active
# footprint from cplan.vehicle.ego_vehicle())
EGO_CENTRE_OFFSET = 0.5


def headings_from_traj(traj, start=np.pi / 2):
    """Compute the yaw at each waypoint from consecutive differences, starting at the origin.

    The first step is measured from the ego at (0, 0). Steps shorter than 5 cm hold the previous yaw
    (`start` before the first move), so a standing ego keeps a defined heading.

    Args:
        traj: (T, 2) or (K, T, 2) float array of waypoints (x, y) in metres.
        start: Yaw in rad used until the first step longer than 5 cm (default pi/2, straight ahead).

    Returns:
        (T,) or (K, T) float array of yaws in rad from +x, matching the batch shape of `traj`.
    """
    traj = np.asarray(traj, dtype=float)
    single = traj.ndim == 2
    if single:
        traj = traj[None]
    prev = np.concatenate([np.zeros_like(traj[:, :1]), traj[:, :-1]], axis=1)
    d = traj - prev
    yaw = np.arctan2(d[..., 1], d[..., 0])
    moving = np.linalg.norm(d, axis=-1) > 0.05
    out = np.empty(yaw.shape)
    last = np.full(len(traj), start)
    for t in range(traj.shape[1]):
        last = np.where(moving[:, t], yaw[:, t], last)
        out[:, t] = last
    return out[0] if single else out


def circles(centre, yaw, length, width, n=3):
    """Cover boxes with n equal circles placed along their length.

    Args:
        centre: (..., 2) float array of box centres in metres.
        yaw: (...) float array of box headings in rad from +x (the length axis).
        length: Box length(s) in metres, scalar or broadcastable to `yaw`'s shape.
        width: Box width(s) in metres, scalar or broadcastable to `yaw`'s shape.
        n: Number of circles per box.

    Returns:
        Tuple (centres, radius): centres is a (..., n, 2) float array, radius a (...) float array in
        metres (sqrt((length / 2n)^2 + (width / 2)^2)).
    """
    centre, yaw = np.asarray(centre, float), np.asarray(yaw, float)
    length, width = np.broadcast_to(length, yaw.shape), np.broadcast_to(width, yaw.shape)
    offs = (np.arange(n) * 2 + 1) / (2 * n) - 0.5  # (n,) fractions of length
    d = np.stack([np.cos(yaw), np.sin(yaw)], -1)  # (..., 2)
    c = centre[..., None, :] + offs[:, None] * length[..., None, None] * d[..., None, :]
    r = np.sqrt((length / (2 * n)) ** 2 + (width / 2) ** 2)
    return c, r


def ego_circles(traj, yaw=None, n=3):
    """Cover the active ego footprint with n circles at each planned point.

    The box centre is placed `centre_offset` ahead of the planned point along the heading
    (cplan.vehicle.ego_vehicle()).

    Args:
        traj: (..., 2) float array of planned points in metres.
        yaw: (...) float array of headings in rad; None derives them with
            [`headings_from_traj`][cplan.collision.headings_from_traj].
        n: Number of circles.

    Returns:
        Tuple (centres, radius): centres is a (..., n, 2) float array in metres, radius a (...) float array
        (m, the same value everywhere; it broadcasts like a scalar).
    """
    traj = np.asarray(traj, float)
    if yaw is None:
        yaw = headings_from_traj(traj)
    v = ego_vehicle()
    d = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    return circles(traj + v.centre_offset * d, yaw, v.length, v.width, n)


def footprint_points(traj, yaw=None, nl=5, nw=3):
    """Sample a regular grid of points on the active ego box, for raster lookups.

    Args:
        traj: (..., 2) float array of planned points in metres.
        yaw: (...) float array of headings in rad; None derives them with
            [`headings_from_traj`][cplan.collision.headings_from_traj].
        nl: Number of samples along the length (including front and rear edges).
        nw: Number of samples across the width (including both sides).

    Returns:
        (..., nl * nw, 2) float array of points (x, y) in metres.
    """
    traj = np.asarray(traj, float)
    if yaw is None:
        yaw = headings_from_traj(traj)
    v = ego_vehicle()
    ls = np.linspace(-v.length / 2, v.length / 2, nl) + v.centre_offset
    ws = np.linspace(-v.width / 2, v.width / 2, nw)
    L, Wd = np.meshgrid(ls, ws, indexing="ij")
    L, Wd = L.ravel(), Wd.ravel()
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    x = traj[..., None, 0] + L * c - Wd * s
    y = traj[..., None, 1] + L * s + Wd * c
    return np.stack([x, y], -1)


@dataclass
class CollisionParams:
    """Which predicted agents count and how they are covered by circles.

    Attributes:
        score_thresh: Tracks with a score below this are ignored.
        modes: Forecast modes checked: "top" (the most likely mode per agent) or "all" (every mode
            with probability >= min_mode_prob).
        min_mode_prob: Minimum mode probability with modes "all"; unused with "top".
        n_circles: Circles per box, for the ego and the agents.
    """

    score_thresh: float = 0.3  # ignore tracks below this score
    modes: str = "top"  # "top": most likely forecast mode; "all": every mode with prob >= min_mode_prob
    min_mode_prob: float = 0.1  # modes "all": minimum mode probability
    n_circles: int = 5  # circles per box (ego and agents); 3 over-covers long trucks laterally by ~0.8 m


class CollisionChecker:
    """Predicted world of one frame, queried with candidate ego trajectories.

    Agents are the tracks with score >= score_thresh (and `keep`); boxes wider than long are turned by
    90 degrees so the circles run along the long side. Forecast modes follow CollisionParams.modes; the
    current box centre is prepended as t = 0 and positions between the 0.5 s forecast steps are
    linearly interpolated; after the last forecast step (6 s) agents stay at their last position.

    All query methods accept a single (T, 2) or a batched (K, T, 2) trajectory and return (T,) or
    (K, T) results accordingly.

    Attributes:
        p: The CollisionParams in use.
        frame: The PerceptionFrame the checker was built from.
        labels: (A,) class ids of the kept agents.
        size: (A, 2) (length, width) in metres after the wide-box swap.
        raw_size: (A, 2) (length, width) in metres as given by the frame.
        yaw0: (A,) current headings in rad (turned by pi/2 for swapped boxes).
        xy0: (A, 2) current box centres in metres.
        mode_mask: (A, M) bool, which forecast modes are checked.
        paths: (A, M, 13, 2) agent centres at t = 0, 0.5, ..., 6 s.
    """

    def __init__(self, frame: PerceptionFrame, params: Optional[CollisionParams] = None, keep=None):
        """Select the agents and build their forecast paths.

        Args:
            frame: The perception frame.
            params: Agent filter and circle settings; None uses CollisionParams() defaults.
            keep: Optional (N,) bool mask over frame.agents, combined with the score filter (e.g. to
                drop followers or static infrastructure handled elsewhere).
        """
        self.p = params or CollisionParams()
        self.frame = frame
        a = frame.agents
        keep = (a.scores >= self.p.score_thresh) & (np.ones(len(a), bool) if keep is None else np.asarray(keep, bool))
        self.labels = a.labels[keep]
        self.size = a.size[keep]
        self.raw_size = self.size.copy()  # (length, width) before the wide-box swap below
        self.yaw0 = a.yaw[keep]
        # boxes wider than long (barriers come as l 0.5, w 2): put the circles along the long side
        wide = self.size[:, 1] > self.size[:, 0]
        self.size = np.where(wide[:, None], self.size[:, ::-1], self.size)
        self.yaw0 = np.where(wide, self.yaw0 + np.pi / 2, self.yaw0)
        self.xy0 = a.xy[keep]
        fc, pr = a.forecasts[keep], a.mode_probs[keep]  # (A, M, 12, 2), (A, M)
        if self.p.modes == "top":
            idx = pr.argmax(1) if len(pr) else np.zeros(0, int)
            fc = fc[np.arange(len(fc)), idx][:, None]
            pr = np.ones((len(fc), 1))
        self.mode_mask = pr >= (self.p.min_mode_prob if self.p.modes == "all" else 0)  # (A, M)
        # prepend t = 0 (current box centre)
        self.paths = np.concatenate([np.broadcast_to(self.xy0[:, None, None], (len(fc), fc.shape[1], 1, 2)), fc], 2)

    def agent_state(self, t):
        """Interpolate agent centres and headings at the given times.

        The heading is the direction of the forecast segment, or the current yaw where the agent
        moves less than 0.1 m in that 0.5 s segment.

        Args:
            t: Scalar or (T,) float array of times in seconds.

        Returns:
            Tuple (pos, yaw): pos is an (A, M, T, 2) float array of centres in metres, yaw an
            (A, M, T) float array in rad.
        """
        t = np.atleast_1d(np.asarray(t, float))
        tt = np.arange(self.paths.shape[2]) * DT
        i = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(tt) - 2)
        w = np.clip((t - tt[i]) / DT, 0, 1)[None, None, :, None]
        p0, p1 = self.paths[:, :, i], self.paths[:, :, i + 1]
        pos = p0 * (1 - w) + p1 * w
        d = p1 - p0
        moving = np.linalg.norm(d, axis=-1) > 0.1
        yaw = np.where(moving, np.arctan2(d[..., 1], d[..., 0]), self.yaw0[:, None, None])
        return pos, yaw

    def clearance(self, traj, t=None, yaw=None):
        """Compute the minimum gap between the ego and all checked agents at each step.

        The gap is the smallest distance between any ego circle and any agent circle (centre distance
        minus both radii) over all agents and checked modes.

        Args:
            traj: (T, 2) or (K, T, 2) float array of planned points in metres.
            t: (T,) float array of times in seconds; None means DT, 2 DT, ..., T DT.
            yaw: Ego headings matching `traj`'s batch shape; None derives them from `traj`.

        Returns:
            (T,) or (K, T) float array in metres; negative means overlap, inf when there are no agents.
        """
        traj = np.asarray(traj, float)
        single = traj.ndim == 2
        if single:
            traj = traj[None]
            yaw = None if yaw is None else np.asarray(yaw, float)[None]
        T = traj.shape[1]
        t = np.arange(1, T + 1) * DT if t is None else np.asarray(t, float)
        if len(self.xy0) == 0:
            out = np.full(traj.shape[:2], np.inf)
            return out[0] if single else out
        ec, er = ego_circles(traj, yaw, self.p.n_circles)  # (K, T, n, 2), scalar
        pos, ayaw = self.agent_state(t)  # (A, M, T, 2)
        ac, ar = circles(pos, ayaw, self.size[:, 0, None, None], self.size[:, 1, None, None], self.p.n_circles)
        # (K, 1, 1, T, n, 1, 2) - (1, A, M, T, 1, n, 2)
        diff = ec[:, None, None, :, :, None, :] - ac[None, :, :, :, None, :, :]
        dist = np.linalg.norm(diff, axis=-1) - er[:, None, None, :, None, None] - ar[None, :, :, :, None, None]
        dist = dist.min(axis=(4, 5))  # (K, A, M, T)
        dist = np.where(self.mode_mask[None, :, :, None], dist, np.inf)
        out = dist.min(axis=(1, 2))
        return out[0] if single else out

    def occupancy_hits(self, traj, t=None, yaw=None):
        """Check whether the ego footprint touches the predicted (vehicle) occupancy.

        Each time uses the nearest occupancy step of frame.occupancy (0.5 s spacing); beyond the last step (2 s) the
        last grid is used. Footprint points are sampled with [`footprint_points`][cplan.collision.footprint_points].

        Args:
            traj: (T, 2) or (K, T, 2) float array of planned points in metres.
            t: (T,) float array of times in seconds; None means DT, 2 DT, ..., T DT.
            yaw: Ego headings matching `traj`'s batch shape; None derives them from `traj`.

        Returns:
            (T,) or (K, T) bool array, True where any footprint point lies on an occupied cell.
        """
        traj = np.asarray(traj, float)
        single = traj.ndim == 2
        if single:
            traj = traj[None]
            yaw = None if yaw is None else np.asarray(yaw, float)[None]
        T = traj.shape[1]
        t = np.arange(1, T + 1) * DT if t is None else np.asarray(t, float)
        pts = footprint_points(traj, yaw)  # (K, T, P, 2)
        out = np.zeros(traj.shape[:2], bool)
        for j, tj in enumerate(t):
            g = self.frame.occupancy[min(int(round(tj / DT)), self.frame.occupancy.shape[0] - 1)]
            out[:, j] = OCC_GRID.lookup(g, pts[:, j]).any(-1)
        return out[0] if single else out

    def off_drivable(self, traj, yaw=None):
        """Compute the fraction of ego footprint points outside the drivable mask.

        Points off the MAP_GRID raster count as drivable.

        Args:
            traj: (T, 2) or (K, T, 2) float array of planned points in metres.
            yaw: Ego headings matching `traj`'s batch shape; None derives them from `traj`.

        Returns:
            (T,) or (K, T) float array in [0, 1].
        """
        traj = np.asarray(traj, float)
        pts = footprint_points(traj, yaw)
        return 1.0 - MAP_GRID.lookup(self.frame.drivable, pts, outside=True).mean(-1)

    def drivable_distance(self, traj, yaw=None):
        """Compute the signed distance of the ego footprint's corners to the drivable-area edge.

        The result is the smallest value over the 4 corners: positive means every corner is inside by
        at least that much, negative means a corner is that far outside. It comes from a signed
        Euclidean distance field of frame.drivable on MAP_GRID (edge midway between drivable and
        non-drivable cell centres), bilinearly interpolated; off the grid the border value is
        continued. The field is computed on the first call and cached. Used by the lattice's
        offroad_mode "corners" (nuPlan's drivable_area_compliance fails when any corner is more than
        0.3 m outside).

        Args:
            traj: (T, 2) or (K, T, 2) float array of planned points in metres.
            yaw: Ego headings matching `traj`'s batch shape; None derives them from `traj`.

        Returns:
            (T,) or (K, T) float array of signed distances in metres.
        """
        from scipy.ndimage import distance_transform_edt, map_coordinates

        if getattr(self, "_sdf", None) is None:
            drv = np.asarray(self.frame.drivable, bool)
            if drv.all() or not drv.any():
                self._sdf = np.full(drv.shape, 1e3 if drv.all() else -1e3)
            else:
                d_in = distance_transform_edt(drv)
                d_out = distance_transform_edt(~drv)
                self._sdf = np.where(drv, d_in - 0.5, -(d_out - 0.5)) * MAP_GRID.res
        traj = np.asarray(traj, float)
        cs = footprint_corners(traj, yaw)  # (..., 4, 2)
        col = (cs[..., 0] - MAP_GRID.ox + MAP_GRID.half) / MAP_GRID.res - 0.5
        row = (cs[..., 1] - MAP_GRID.oy + MAP_GRID.half) / MAP_GRID.res - 0.5
        d = map_coordinates(self._sdf, [row.ravel(), col.ravel()], order=1, mode="nearest").reshape(row.shape)
        return d.min(-1)


def footprint_corners(traj, yaw=None):
    """Return the 4 corners of the active ego box at each planned point.

    Args:
        traj: (..., 2) float array of planned points in metres.
        yaw: (...) float array of headings in rad; None derives them with
            [`headings_from_traj`][cplan.collision.headings_from_traj].

    Returns:
        (..., 4, 2) float array of corners in metres: front-left, front-right, rear-right, rear-left.
    """
    traj = np.asarray(traj, float)
    if yaw is None:
        yaw = headings_from_traj(traj)
    v = ego_vehicle()
    ls = np.array([v.front, v.front, -v.rear, -v.rear])
    ws = np.array([v.width / 2, -v.width / 2, -v.width / 2, v.width / 2])
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    return np.stack([traj[..., None, 0] + ls * c - ws * s, traj[..., None, 1] + ls * s + ws * c], -1)
