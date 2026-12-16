"""Speed profiles along a fixed geometric path: turn a path into a timed trajectory.

Shared component: the "speed" trajectory planner of cplan.compose and the stand-alone path planners
(astar, hybrid_astar, rrt_star) use it to time their paths.

- [`speed_profile`][cplan.speed.speed_profile]: the fastest drivable v(s) under a speed cap and the curve limit, from a
  backward pass (braking in time for later limits) and a forward pass (acceleration limit).
- [`plan_along_path`][cplan.speed.plan_along_path]: the fastest collision-free profile along the path: tries the desired
  speed cap, then lower caps, then stops at successively closer points, until the collision
  checker accepts the trajectory.

Conventions: paths are (P, 2) float polylines in the planning frame (x right, y forward, metres)
starting at the ego (0, 0); speeds in m/s, accelerations in m/s^2, times in s. Output trajectories
are sampled at t = DT, 2 DT, ..., HORIZON (0.5 s steps, N_STEPS = 6) unless other times are given.
"""

from dataclasses import dataclass

import numpy as np

from .interface import DT, N_STEPS


@dataclass
class SpeedParams:
    """Speed limits and comfort bounds of speed_profile / plan_along_path.

    Attributes:
        v_max: Hard speed cap in m/s.
        cruise: Desired speed rule: "current" = min(v_max, max(v0, v_des_min)) (keep the current
            speed, as no speed limits are known) or "v_max" (accelerate to v_max).
        v_des_min: Floor of the desired speed in m/s with cruise "current" (so a stopped ego pulls
            away).
        a_lat_max: Lateral acceleration limit in m/s^2; curve limit v <= sqrt(a_lat_max / kappa).
        a_max: Longitudinal acceleration limit in m/s^2.
        b_max: Comfortable braking deceleration in m/s^2 (positive).
        b_emergency: Braking deceleration in m/s^2 allowed when stopping for an obstacle.
        ds: Path resampling step in metres.
        min_clearance: Required gap in metres to the predicted agents (CollisionChecker.clearance).
    """

    v_max: float = 15.0  # m/s hard cap
    # desired speed: "current" = max(v0, v_des_min) (no speed limits are known, so keep the current
    # speed); "v_max" = accelerate to v_max
    cruise: str = "current"
    v_des_min: float = 5.0  # m/s floor of the desired speed (so a stopped ego pulls away)
    a_lat_max: float = 2.0  # m/s^2, curve limit v <= sqrt(a_lat / kappa)
    a_max: float = 2.0  # m/s^2 acceleration
    b_max: float = 4.0  # m/s^2 comfortable braking
    b_emergency: float = 8.0  # m/s^2 braking allowed when stopping for an obstacle
    ds: float = 0.25  # m, path resampling
    min_clearance: float = 0.3  # m, required gap to predicted agents


def arclength(path) -> np.ndarray:
    """Compute the cumulative arclength of a polyline.

    Args:
        path: (P, 2) float array of points in metres.

    Returns:
        (P,) float array of arclengths in metres, starting at 0.
    """
    path = np.asarray(path, float)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def resample(path, ds):
    """Resample a polyline at a fixed arclength spacing.

    The last sample is at the largest multiple of `ds` not beyond the path end. A path of
    (near-)zero length returns its first point.

    Args:
        path: (P, 2) float array of points in metres.
        ds: Spacing in metres.

    Returns:
        Tuple (pts, s): pts is a (Q, 2) float array of resampled points, s the (Q,) arclengths in
        metres.
    """
    s = arclength(path)
    if s[-1] < 1e-6:
        return np.asarray(path[:1], float), np.zeros(1)
    q = np.arange(0.0, s[-1] + 1e-9, ds)
    pts = np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], -1)
    return pts, q


def extend_path(path, total_length, dir_len=2.0, n_min=20):
    """Drop duplicate points and extend the path straight up to a total length.

    The extension follows the direction from the point about `dir_len` m of arclength before the end
    to the end point, which is robust to tiny or kinked final segments. Paths with fewer than 2
    distinct points, or already long enough, are returned without extension.

    Args:
        path: (P, 2) float array of points in metres.
        total_length: Minimum arclength in metres of the result.
        dir_len: Arclength in metres over which the extension direction is measured.
        n_min: Minimum number of points added by the extension.

    Returns:
        (P', 2) float array: the de-duplicated path, possibly extended.
    """
    path = np.asarray(path, float)
    if len(path) >= 2:
        keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]
        path = path[keep]
    if len(path) < 2:
        return path
    s = arclength(path)
    if s[-1] >= total_length:
        return path
    j = int(np.searchsorted(s, s[-1] - dir_len, side="right")) - 1
    d = path[-1] - path[max(j, 0)]
    n = np.linalg.norm(d)
    if n < 1e-6:
        return path
    k = max(n_min, int(np.ceil(total_length - s[-1])) + 1)
    ext = path[-1] + (d / n) * np.linspace(0, total_length - s[-1], k)[1:, None]
    return np.vstack([path, ext])


def curvature(pts):
    """Compute the unsigned curvature at each point of a resampled polyline by finite differences.

    Args:
        pts: (Q, 2) float array of (roughly evenly spaced) points in metres.

    Returns:
        (Q,) float array of curvatures in 1/m; zeros for fewer than 3 points.
    """
    if len(pts) < 3:
        return np.zeros(len(pts))
    d1 = np.gradient(pts, axis=0)
    d2 = np.gradient(d1, axis=0)
    num = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    den = np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
    return num / den


def speed_profile(s, kappa, v0, p: SpeedParams, v_cap=None, stop_s=None, brake=None):
    """Compute the fastest physically drivable speed profile v(s).

    The profile starts at v0, accelerates at most a_max and brakes at most `brake`; its targets are
    the speed cap, the curve limit sqrt(a_lat_max / kappa) and, optionally, rest from arclength
    stop_s on. If a target cannot be met in time (e.g. a stop closer than v0^2 / 2 brake), the
    profile brakes as hard as allowed and overshoots it; collision checks then decide whether that
    is acceptable.

    Args:
        s: (Q,) float array of arclengths in metres (increasing).
        kappa: (Q,) float array of unsigned curvatures in 1/m.
        v0: Initial speed in m/s.
        p: Limits (v_max, a_lat_max, a_max, b_max).
        v_cap: Speed cap in m/s; None uses p.v_max.
        stop_s: Arclength in metres from which the speed must be 0; None for no stop.
        brake: Braking deceleration in m/s^2; None uses p.b_max.

    Returns:
        (Q,) float array of speeds in m/s at the arclengths `s`.
    """
    v_cap = p.v_max if v_cap is None else v_cap
    brake = p.b_max if brake is None else brake
    lim = np.minimum(v_cap, np.sqrt(p.a_lat_max / np.maximum(kappa, 1e-6)))
    if stop_s is not None:
        lim = np.where(s >= stop_s, 0.0, lim)
    tgt = lim.copy()
    for i in range(len(s) - 2, -1, -1):  # backward: brake in time for later targets
        tgt[i] = min(tgt[i], np.sqrt(tgt[i + 1] ** 2 + 2 * brake * (s[i + 1] - s[i])))
    v = np.empty_like(tgt)
    v[0] = v0
    for i in range(1, len(s)):  # forward from v0 within the accel / brake limits
        ds = s[i] - s[i - 1]
        up = np.sqrt(v[i - 1] ** 2 + 2 * p.a_max * ds)
        lo = np.sqrt(max(v[i - 1] ** 2 - 2 * brake * ds, 0.0))
        v[i] = min(max(tgt[i], lo), up)
    return v


def time_parametrize(pts, s, v, t_query):
    """Sample positions at the given times when driving the speed profile v(s) along a path.

    Each segment is traversed at the mean speed of its end points; a segment with both speeds 0
    is never left. Times past the end of the profile stay at the last reachable point.

    Args:
        pts: (Q, 2) float array of path points in metres.
        s: (Q,) float array of their arclengths in metres.
        v: (Q,) float array of speeds in m/s at those points.
        t_query: (T,) float array of times in seconds.

    Returns:
        (T, 2) float array of positions in metres.
    """
    # time to traverse each segment with the average speed
    vm = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-3)
    dt = np.diff(s) / vm
    stopped = (v[1:] < 1e-3) & (v[:-1] < 1e-3)
    dt = np.where(stopped, np.inf, dt)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    tq = np.asarray(t_query, float)
    finite = np.isfinite(t)
    sq = np.interp(tq, t[finite], s[finite])
    return np.stack([np.interp(sq, s, pts[:, 0]), np.interp(sq, s, pts[:, 1])], -1)


def plan_along_path(path, v0, checker=None, p: SpeedParams = None, t_query=None):
    """Plan the fastest collision-free trajectory along a fixed path starting at the ego (0, 0).

    The desired speed follows p.cruise. Candidates are tried in order until the checker accepts one
    (clearance > p.min_clearance at every query time): the desired speed cap, five lower caps
    down to 1/6 of it (braking with b_max), then stops (braking with b_emergency) at those of 12
    evenly spaced points from the path end back to the ego that are at least v0^2 / (2 b_emergency)
    away, farthest first. If none passes, the
    hardest physical stop is returned. A path shorter than the distance the ego can cover in the
    horizon is extended straight along its last direction.

    Args:
        path: (P, 2) float array of path points in metres, starting at the ego.
        v0: Current speed in m/s (negative values are treated as 0).
        checker: A CollisionChecker; None accepts the first candidate (pure speed profile).
        p: Speed limits; None uses SpeedParams() defaults.
        t_query: (T,) float array of output times in seconds; None means DT, 2 DT, ..., HORIZON.

    Returns:
        Tuple (traj, info): traj is a (T, 2) float array of waypoints in metres; info a dict with
        "mode" ("cap", "stop", "emergency_stop" or "no_path") and, for "cap"/"stop", "v_cap" (m/s)
        and "stop_s" (m).
    """
    p = p or SpeedParams()
    t_query = np.arange(1, N_STEPS + 1) * DT if t_query is None else t_query
    path = np.asarray(path, float)
    v0 = max(float(v0), 0.0)
    v_top = p.v_max if p.cruise == "v_max" else min(p.v_max, max(v0, p.v_des_min))
    T = float(np.max(t_query))
    reach = max(v0, v_top) * T + 0.5 * p.a_max * T**2 + 5.0
    path = extend_path(path, reach)
    pts, s = resample(path, p.ds)
    if len(s) < 2:
        return np.zeros((len(t_query), 2)), dict(mode="no_path")
    kappa = curvature(pts)

    def ok(traj):
        if checker is None:
            return True
        return bool(np.all(checker.clearance(traj, t_query) > p.min_clearance))

    d_min = v0**2 / (2 * p.b_emergency)
    caps = np.r_[v_top, np.linspace(v_top, 0, 7)[1:-1]]
    candidates = [("cap", c, None) for c in caps]
    candidates += [("stop", None, st) for st in np.linspace(s[-1], 0, 12) if st >= d_min]
    for mode, cap, stop in candidates:
        brake = p.b_emergency if mode == "stop" else p.b_max
        v = speed_profile(s, kappa, v0, p, v_cap=cap, stop_s=stop, brake=brake)
        traj = time_parametrize(pts, s, v, t_query)
        if ok(traj):
            return traj, dict(mode=mode, v_cap=cap, stop_s=stop)
    v = speed_profile(s, kappa, v0, p, stop_s=d_min, brake=p.b_emergency)
    return time_parametrize(pts, s, v, t_query), dict(mode="emergency_stop")
