"""Frenet-frame lattice planner (Werling et al., ICRA 2010), as trajectory planner and stand-alone planner.

Two entry points (path source -> trajectory planner hierarchy of cplan.compose):

- [`LatticeTraj`][cplan.planners.lattice.LatticeTraj] (`"lattice"` trajectory planner): local planner around an
  external reference path (compose.PathResult from any path source: refline, astar, hybrid_astar, rrt_star).
- [`LatticePlanner`][cplan.planners.lattice.LatticePlanner] (`"lattice"` stand-alone): the map reference line
  (cplan.refline, `ref_*` params) as source + LatticeTraj.

Pipeline per frame (replanned every cycle, no memory):

1. Reference r(s): the given path, turned into a Frenet frame by `reference_frenet` (extended
   straight to 120 m; Gaussian-smoothed only if its curvature exceeds path_kappa_max, i.e. kinked
   search paths; map reference lines pass unchanged). Road coordinates: (x, y) = r(s) + d n(s),
   n = left normal.
2. Ego start state in Frenet coordinates (s, s', s'', d, d', d'') from the CAN bus
   (speed, acceleration, yaw rate) and the line's heading/curvature at the ego.
3. Lattice of end states: lateral end offset d(T) in {lane offsets, small offsets, current offset}
   (d_offsets, hold_d0), duration T (T_samples), end speed v(T) around the desired speed (velocity
   keeping, quartic in s; dv_samples), stopping (v(T) = 0, quartic; stop_T) and following the lead
   vehicle (quintic in s to s_lead(T) - (D0 + tau v_lead), Werling's "following" mode); stopping and
   following rows only end at d = 0 or the current offset. Lateral motion is a quintic d(t) to
   (d(T), 0, 0). After T: constant speed, constant d.
4. Feasibility: no backwards motion, longitudinal acceleration within
   [-b_max, a_max], curvature <= kappa_max and lateral acceleration <= a_lat_max (checked on the
   Cartesian trajectory), and no overlap with predicted agents (circle model, cplan.collision) at
   the same time stamps, and staying on UniAD's drivable mask (offroad_mode).
5. Cost (Werling): k_lat (k_j J_d + k_t T + k_d d_T^2) + k_lon (k_j J_s + k_t T + k_v (v_des - v_T)^2)
   plus soft terms for small clearance, predicted occupancy and leaving the drivable mask.
   The cheapest feasible candidate is executed (info tier "feasible"). Otherwise, in order: the
   cheapest collision-free, kinematically feasible one that leaves the road ("near_edge" /
   "off_road"); the best kinematically feasible one ranked with a collision penalty
   ("no_collision_free", nocol_rank); the cheapest of all candidates with the collision penalty
   ("no_kinematic_feasible"). On any runtime error: braking straight ahead (info["fallback"]).

Conventions: the planning frame of cplan.interface (ego at the origin, x right, y forward, metres; yaw
in rad from +x, so the ego heading is pi/2; times in s). Output: N_STEPS = 6 waypoints at DT = 0.5 s
steps, t = 0.5 ... 3 s.

Example:
    Stand-alone and as trajectory planner of a composite (`frame` is a PerceptionFrame):

    ```python
    from cplan.planners import get_planner

    out = get_planner("lattice").plan(frame)  # out.traj (6, 2), out.info["tier"]
    out = get_planner("astar+lattice", **{"traj.k_d": 0.5}).plan(frame)
    ```
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..collision import CollisionChecker, CollisionParams
from ..compose import PathResult, TrajPlanner
from ..interface import DT, N_STEPS, VEHICLE_IDS, PerceptionFrame, PlanOutput
from ..refline import Frenet, RefLineParams, _extend, reference_line
from ..vehicle import ego_vehicle
from .base import ConfigurationError, Params, Planner, frame_speed_limit

OUT_T = DT * np.arange(1, N_STEPS + 1)  # s, output waypoint times

# =============================================================================================
# Polynomials: quintic for d(t) and for s(t) when the end position is fixed,
# quartic for s(t) in velocity keeping. Coefficients c[..., 0:6] of sum c_i t^i.
# =============================================================================================


def quintic(x0, v0, a0, xT, vT, aT, T) -> np.ndarray:
    """Return the quintic from start (x0, v0, a0) at t = 0 to end (xT, vT, aT) at t = T.

    All arguments are scalars or float arrays that broadcast against each other.

    Args:
        x0: Start position.
        v0: Start velocity.
        a0: Start acceleration.
        xT: End position.
        vT: End velocity.
        aT: End acceleration.
        T: Duration, s (> 0).

    Returns:
        (..., 6) float array of coefficients; c[..., i] multiplies t^i.
    """
    x0, v0, a0, xT, vT, aT, T = np.broadcast_arrays(*[np.asarray(v, float) for v in (x0, v0, a0, xT, vT, aT, T)])
    c = np.zeros(T.shape + (6,))
    c[..., 0], c[..., 1], c[..., 2] = x0, v0, a0 / 2
    A = np.stack(
        [
            np.stack([T**3, T**4, T**5], -1),
            np.stack([3 * T**2, 4 * T**3, 5 * T**4], -1),
            np.stack([6 * T, 12 * T**2, 20 * T**3], -1),
        ],
        -2,
    )
    b = np.stack([xT - (x0 + v0 * T + a0 / 2 * T**2), vT - (v0 + a0 * T), aT - a0], -1)
    c[..., 3:] = np.linalg.solve(A, b[..., None])[..., 0]
    return c


def quartic(x0, v0, a0, vT, aT, T) -> np.ndarray:
    """Return the quartic from start (x0, v0, a0) to end velocity / acceleration (vT, aT) at t = T.

    The end position is free (velocity keeping). Arguments broadcast as in `quintic`.

    Args:
        x0: Start position.
        v0: Start velocity.
        a0: Start acceleration.
        vT: End velocity.
        aT: End acceleration.
        T: Duration, s (> 0).

    Returns:
        (..., 6) float array of coefficients (c[..., 5] = 0); c[..., i] multiplies t^i.
    """
    x0, v0, a0, vT, aT, T = np.broadcast_arrays(*[np.asarray(v, float) for v in (x0, v0, a0, vT, aT, T)])
    c = np.zeros(T.shape + (6,))
    c[..., 0], c[..., 1], c[..., 2] = x0, v0, a0 / 2
    A = np.stack([np.stack([3 * T**2, 4 * T**3], -1), np.stack([6 * T, 12 * T**2], -1)], -2)
    b = np.stack([vT - (v0 + a0 * T), aT - a0], -1)
    c[..., 3:5] = np.linalg.solve(A, b[..., None])[..., 0]
    return c


def poly_eval(c, T, t):
    """Evaluate K polynomials and their first two derivatives at sample times.

    Each polynomial is valid on [0, T]; beyond T the motion continues with the end velocity and zero
    acceleration.

    Args:
        c: (K, 6) float array of coefficients (c[:, i] multiplies t^i).
        T: (K,) durations, s.
        t: (K, n) or (1, n) float array of times, s.

    Returns:
        Tuple (position, velocity, acceleration), each a (K, n) float array.
    """
    T = np.asarray(T, float)[:, None]
    tc = np.minimum(t, T)
    p = sum(c[:, i, None] * tc**i for i in range(6))
    v = sum(i * c[:, i, None] * tc ** (i - 1) for i in range(1, 6))
    a = sum(i * (i - 1) * c[:, i, None] * tc ** (i - 2) for i in range(2, 6))
    over = t > T
    p = np.where(over, p + v * (t - T), p)  # v is already v(T) there (tc clipped)
    a = np.where(over, 0.0, a)
    return p, v, a


def jerk_integral(c, T):
    """Return the integral of the squared jerk over [0, T] (closed form, jerk = p + q t + r t^2).

    Args:
        c: (K, 6) float array of polynomial coefficients.
        T: (K,) durations, s.

    Returns:
        (K,) float array of integrals of jerk^2 dt.
    """
    p, q, r = 6 * c[:, 3], 24 * c[:, 4], 60 * c[:, 5]
    T = np.asarray(T, float)
    return p * p * T + p * q * T**2 + (q * q + 2 * p * r) * T**3 / 3 + q * r * T**4 / 2 + r * r * T**5 / 5


# =============================================================================================
# Reference path conditioning (shared with cplan/planners/dwa.py)
# =============================================================================================


@dataclass
class RefPathParams(Params):
    """How an external reference path (compose.PathResult) is turned into a Frenet frame.

    Used by `reference_frenet` (lattice and DWA trajectory planners).

    Attributes:
        path_length: Arclength the path is extended to (straight along its end), m
            (= RefLineParams.total_length).
        path_kappa_max: Curvature bound of the Frenet frame, 1/m; paths above it are smoothed. Above
            the lattice's kappa_max plus a discretisation margin, and keeps 1 - kappa d > 0 for
            |d| <= 3.5 m.
        path_ds: Resampling step before smoothing, m.
        path_sigmas: Gaussian smoothing widths tried in order, m (the first that meets path_kappa_max
            is used).
        path_cusp_deg: A turn of the path sharper than this (deg) is a cusp (reversal); the path is cut
            there.
        path_cusp_min_len: Chord length of the cusp and start-direction tests, m.
    """

    path_length: float = 120.0  # m, path extended straight to this arclength (= RefLineParams.total_length)
    # 1/m; smooth the path until its Frenet curvature is below this (kappa_max + discretisation margin;
    # keeps 1 - kappa d > 0 for |d| <= 3.5 m)
    path_kappa_max: float = 0.25
    path_ds: float = 0.5  # m, resampling step before smoothing
    # m, Gaussian widths tried in order (the smallest that works is used)
    path_sigmas: tuple = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
    path_cusp_deg: float = 120.0  # a turn sharper than this is a cusp (reversal): path cut there
    path_cusp_min_len: float = 1.0  # m, chord length for the cusp / start-direction tests


def _arclength(pl):
    """Cumulative arclength (P,) of a polyline (P, 2), starting at 0."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]


def _at(pl, sc, s):
    """Points of polyline pl with arclengths sc at arclength(s) s, clipped to the polyline."""
    s = np.clip(s, 0.0, sc[-1])
    return np.stack([np.interp(s, sc, pl[:, 0]), np.interp(s, sc, pl[:, 1])], -1)


def _forward(pl, chord):
    """Return whether the direction of the first `chord` m is within 120 deg of the ego heading (+y)."""
    sc = _arclength(pl)
    u = _at(pl, sc, min(chord, sc[-1])) - pl[0]
    return bool(u[1] >= -0.5 * np.linalg.norm(u))


def _cusps(pl, p):
    """Return the cusp vertex indices of a polyline, one per reversal.

    A cusp is a vertex where the chord directions before and after (path_cusp_min_len m each) turn by
    more than path_cusp_deg; chords instead of segments make the test robust to jitter.
    """
    sc = _arclength(pl)
    L = p.path_cusp_min_len
    u = pl - _at(pl, sc, sc - L)
    w = _at(pl, sc, sc + L) - pl
    nu, nw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
    ok = (nu > 0.25 * L) & (nw > 0.25 * L)
    cos = (u * w).sum(1) / np.maximum(nu * nw, 1e-12)
    cand = np.flatnonzero(ok & (cos < np.cos(np.deg2rad(p.path_cusp_deg))))
    keep = []
    for i in cand:
        if 0 < i < len(pl) - 1 and (not keep or sc[i] - sc[keep[-1]] > L):
            keep.append(int(i))
    return keep


def reference_frenet(path, p: RefPathParams | None = None) -> tuple[Frenet, dict]:
    """Build a Frenet frame along an external reference path; never raises.

    1. Non-finite rows and repeated points are dropped. At cusps (the chords of path_cusp_min_len
       before and after a vertex turn by more than path_cusp_deg: reversing manoeuvres of a search
       path cannot be followed forwards; chords instead of segments ignore jitter) the path is split
       and the first piece whose first chord is within 120 deg of the ego heading (+y) is kept. A path
       starting backwards, fewer than two points or < 0.5 m of path -> straight ahead from the
       ego (info path_fallback).
    2. The path is extended straight along its last segment to `path_length` (cplan.refline).
    3. If the curvature of the Frenet frame on it (cplan.refline.Frenet: 0.25 m resampling, 2 m
       box filter) stays <= path_kappa_max, it is used unchanged: map reference lines
       (cplan.refline) are clothoid fans capped at kappa_max = 0.2, so they always pass and the
       stand-alone lattice is unchanged.
    4. Otherwise (kinks of grid A* / RRT* paths, a sharp start relative to the ego heading):
       resample at path_ds, pad backwards along the ego heading (+y; the car arrives along it) and
       forwards straight, low-pass both coordinates with a Gaussian of width sigma (m), trying
       path_sigmas in order until the curvature is below path_kappa_max (else the one with the
       lowest curvature, flagged path_smooth_failed). A 90 deg grid corner needs sigma ~4 m and is
       cut by ~2.3 m (a 4 m-radius fillet would cut 1.7 m); smoothing acts on the whole path.

    Args:
        path: (P, 2) float array of (x, y) in metres, ordered forward from the ego, or None / empty.
        p: Conditioning parameters; defaults to RefPathParams().

    Returns:
        Tuple (F, info): the cplan.refline.Frenet frame and a dict with path_kappa_raw and path_sigma
        (0 if unsmoothed), plus path_kappa, path_cusps, path_fallback or path_smooth_failed when they
        apply.
    """
    p = p or RefPathParams()
    info = {}
    pl = np.asarray(path, float).reshape(-1, 2) if path is not None and np.size(path) else np.zeros((0, 2))
    pl = pl[np.isfinite(pl).all(1)]
    if len(pl) >= 2:
        pl = pl[np.concatenate([[True], np.linalg.norm(np.diff(pl, axis=0), axis=1) > 1e-6])]
    if len(pl) >= 3:
        cusp = _cusps(pl, p)
        if cusp:
            # pieces between cusps; follow the first one that starts forward (+y = ego heading)
            bounds = np.r_[0, cusp, len(pl) - 1]
            pieces = [pl[a : b + 1] for a, b in zip(bounds[:-1], bounds[1:])]
            fwd = [q for q in pieces if _forward(q, p.path_cusp_min_len)]
            pl = fwd[0] if fwd else pl[:1]
            info["path_cusps"] = len(cusp)
    if len(pl) >= 2 and not _forward(pl, p.path_cusp_min_len):
        pl = pl[:1]
    if len(pl) < 2 or np.linalg.norm(np.diff(pl, axis=0), axis=1).sum() < 0.5:
        info["path_fallback"] = "degenerate or backward path -> straight ahead"
        pl = np.array([[0.0, 0.0], [0.0, p.path_length]])
    pl = _extend(pl, p.path_length)
    F = Frenet(pl)
    k_raw = float(np.abs(F.kappa[F.s >= 0]).max())
    info.update(path_kappa_raw=round(k_raw, 3), path_sigma=0.0)
    if k_raw <= p.path_kappa_max:
        return F, info

    seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    s_raw = np.concatenate([[0.0], np.cumsum(seg)])
    su = np.arange(0.0, s_raw[-1] + 1e-9, p.path_ds)
    xy = np.stack([np.interp(su, s_raw, pl[:, 0]), np.interp(su, s_raw, pl[:, 1])], -1)
    sig_max = max(p.path_sigmas) if len(p.path_sigmas) else 1.0
    n_pad = int(np.ceil(4 * sig_max / p.path_ds))
    back = xy[0] - np.outer(np.arange(n_pad, 0, -1) * p.path_ds, [0.0, 1.0])
    d_end = xy[-1] - xy[-2]
    d_end = d_end / max(np.linalg.norm(d_end), 1e-9)
    front = xy[-1] + np.outer(np.arange(1, n_pad + 1) * p.path_ds, d_end)
    padded = np.concatenate([back, xy, front], 0)
    best = (np.inf, F, 0.0)
    for sig in p.path_sigmas:
        sm = gaussian_filter1d(padded, sig / p.path_ds, axis=0, mode="nearest")[n_pad : n_pad + len(xy)]
        Fs = Frenet(sm)
        k = float(np.abs(Fs.kappa[Fs.s >= 0]).max())
        if k < best[0]:
            best = (k, Fs, float(sig))
        if k <= p.path_kappa_max:
            break
    info.update(path_kappa=round(best[0], 3), path_sigma=best[2])
    if best[0] > p.path_kappa_max:
        info["path_smooth_failed"] = True
    return best[1], info


def frenet_dense(
    F: Frenet, c_lon, T_lon, c_lat, T_lat, horizon=8.0, dt=0.1, kappa_max=0.2, v_eps=0.05
) -> dict[str, np.ndarray]:
    """Return dense Cartesian states of one lattice candidate.

    The polynomials are continued past their durations as in `poly_eval`; s is made monotone (no
    reversing) and d is frozen while s_dot <= v_eps. Heading from the Frenet velocity (Werling et al.
    2010: theta = theta_r(s) + atan2(d_dot, s_dot (1 - kappa_r d))), held while s_dot is below v_eps
    (at standstill from the start: the ego heading pi/2); beyond the end of the Frenet frame the motion
    continues straight along its last heading. Curvature = heading change per metre (central
    differences, clipped to +-2 kappa_max), 0 where the speed is below v_eps; acceleration = time
    derivative of the speed. Used for the dense export (LatticeCoreParams.export_dense).

    Args:
        F: Frenet frame of the reference path (cplan.refline.Frenet).
        c_lon: (6,) coefficients of s(t).
        T_lon: Duration of s(t), s.
        c_lat: (6,) coefficients of d(t).
        T_lat: Duration of d(t), s.
        horizon: Last sample time, s.
        dt: Sample step, s.
        kappa_max: Curvature limit, 1/m; curvature is clipped to +-2 kappa_max.
        v_eps: Standstill speed threshold, m/s.

    Returns:
        Dict of float arrays at t = 0, dt, ..., horizon (planning frame), n samples: "t" (n,) s,
        "xy" (n, 2) m, "yaw" (n,) rad from +x (unwrapped), "v" (n,) m/s, "a" (n,) m/s^2,
        "kappa" (n,) 1/m.
    """
    t = np.arange(int(round(horizon / dt)) + 1) * dt
    s, sv, _ = poly_eval(np.asarray(c_lon, float)[None], np.atleast_1d(T_lon), t[None])
    d, dv, _ = poly_eval(np.asarray(c_lat, float)[None], np.atleast_1d(T_lat), t[None])
    s, sv, d, dv = s[0], sv[0], d[0], dv[0]
    # no reversing (v_back_tol allows s_dot down to -0.1) and no sideways creep while the candidate stands
    # (stopping rows keep their lateral motion after the stop): s monotone, d frozen where s_dot <= v_eps
    s = np.maximum.accumulate(s)
    sv = np.maximum(sv, 0.0)
    for k in range(1, len(t)):
        if sv[k] <= v_eps:
            d[k], dv[k] = d[k - 1], 0.0
    s_max = F.length
    s_c = np.minimum(s, s_max)
    xy = F.to_xy(s_c, d)
    th_end = float(F.heading(s_max))
    over = s - s_c
    xy = xy + over[:, None] * np.array([np.cos(th_end), np.sin(th_end)])
    q = np.maximum(1.0 - F.curvature(s_c) * d, 0.1)
    vx = sv * q
    v = np.hypot(vx, dv)
    yaw = np.empty_like(t)
    th_r = F.heading(s_c)
    for k in range(len(t)):
        if sv[k] > v_eps:  # standstill test on s_dot (not the total speed, which counted sideways creep)
            yaw[k] = th_r[k] + np.arctan2(dv[k], vx[k])
        else:
            yaw[k] = np.pi / 2 if k == 0 else yaw[k - 1]
    yaw = np.unwrap(yaw)
    ds = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
    kap = np.zeros_like(t)
    if len(t) >= 3:
        num = yaw[2:] - yaw[:-2]
        den = ds[1:-1] + ds[2:]
        kap[1:-1] = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
        kap[0], kap[-1] = kap[1], kap[-2]
    kap = np.where(v > v_eps, np.clip(kap, -2 * kappa_max, 2 * kappa_max), 0.0)
    a = np.gradient(v, dt)
    return dict(t=t, xy=xy, yaw=yaw, v=v, a=a, kappa=kap)


def _frenet_kappa_rate(F, s, sv, sa, d, dv, da, dt, v_min):
    """Time derivative of the Cartesian path curvature (K, n-1) of Frenet trajectories sampled every dt.

    kappa_x = ((d'' + kappa_r d' tan(dtheta)) cos^2(dtheta) / q + kappa_r) cos(dtheta) / q with
    q = 1 - kappa_r d, d' = d_dot / s_dot, d'' = (d_ddot - d' s_ddot) / s_dot^2, tan(dtheta) = d' / q
    (Werling et al. 2010, kappa_r' ~ 0). 0 where either sample is slower than v_min (the curvature of a
    crawl is not defined by the motion).
    """
    kr = F.curvature(np.clip(s, F.s[0], F.s[-1]))
    q = np.maximum(1.0 - kr * d, 0.1)
    moving = sv > v_min
    sv_s = np.where(moving, sv, 1.0)
    d1 = dv / sv_s
    d2 = (da - d1 * sa) / sv_s**2
    tn = d1 / q
    c2 = 1.0 / (1.0 + tn**2)
    kx = ((d2 + kr * d1 * tn) * c2 / q + kr) * np.sqrt(c2) / q
    kx = np.where(moving, kx, 0.0)
    rate = np.diff(kx, axis=1) / dt
    return np.where(moving[:, 1:] & moving[:, :-1], rate, 0.0)


def _frenet_yaw(F, s, sv, d, dv, v_eps=0.05):
    """Cartesian heading (K, n) of Frenet trajectories at the sample times.

    Werling et al. 2010: theta = theta_r(s) + atan2(d_dot, s_dot (1 - kappa_r d)); held from the previous
    sample (first: the ego heading pi/2) while the speed is below v_eps.
    """
    sc = np.clip(s, F.s[0], F.s[-1])
    q = np.maximum(1.0 - F.curvature(sc) * d, 0.1)
    vx = sv * q
    yaw = F.heading(sc) + np.arctan2(dv, vx)
    mv = np.hypot(vx, dv) > v_eps
    out = np.empty_like(yaw)
    last = np.full(yaw.shape[0], np.pi / 2)
    for j in range(yaw.shape[1]):
        last = np.where(mv[:, j], yaw[:, j], last)
        out[:, j] = last
    return out


def brake_straight(frame: PerceptionFrame, brake: float) -> np.ndarray:
    """Return the emergency fallback: brake straight ahead (+y) from the current speed.

    Args:
        frame: Perception frame; only `ego_speed` is used (non-finite counts as 0).
        brake: Deceleration, m/s^2 (> 0); the ego stands still once stopped.

    Returns:
        (N_STEPS, 2) float array of (x, y) waypoints in metres at t = 0.5 ... 3 s.
    """
    v = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
    t = np.minimum(OUT_T, v / max(brake, 1e-3))
    return np.stack([np.zeros_like(t), v * t - 0.5 * brake * t**2], 1)


# =============================================================================================
# Planner
# =============================================================================================


@dataclass
class LatticeCoreParams(Params):
    """Lattice sampling, desired speed, feasibility limits and cost weights of LatticeTraj.

    The defaults are the nuScenes configuration; the options marked "nuPlan" exist for closed-loop
    simulation (the nuPlan example) and are off by default.

    Attributes:
        d_offsets: Lateral end offsets d(T) of the velocity-keeping rows, m (one lane = 3.5 m).
        hold_d0: Also sample the current lateral offset (unless within 0.1 m of a listed one).
        T_samples: Manoeuvre durations, s (also the lateral durations of the stopping rows, clipped
            into their range).
        dv_samples: End-speed offsets around the desired speed, m/s (end speeds clipped to [0, v_max]).
        stop_T: Durations of the stopping rows (v(T) = 0), s.
        follow: Add following rows behind the lead vehicle (nearest vehicle ahead in the lane).
        follow_D0: Standstill gap to the lead, bumper to bumper, m.
        follow_tau: Time gap to the lead, s.
        follow_lane_half: An agent centre with |d| below this counts as in the ego's lane, m.
        v_max: Highest sampled end speed and cap of the desired speed, m/s.
        lead_len_along: nuPlan: compute the follow distance from the lead's own (unswapped) box length;
            CollisionChecker swaps boxes wider than long, which overstates the length of wide boxes.
        accel_horizon: "current" mode: v_des = v0 + a0 * accel_horizon, s.
        a_des_max: Clip of |a0| in v_des, m/s^2.
        a_lat_comfort: v_des <= sqrt(a_lat_comfort / kappa_ref) with the maximum reference curvature
            over the next max(3 v0, 10) m, m/s^2.
        v_des_mode: Desired speed. "current": v0 + a0 * accel_horizon (no speed limits known);
            "speed_limit" (nuPlan only): frame.extra["speed_limit"], end speeds then capped at the
            limit and centred on what is reachable (v_des_ramp), while the cost still pulls towards
            v_des.
        v_des_min: "current" mode: floor of the desired speed, m/s (0 = off; with 0 a stopped ego
            never pulls away on its own).
        v_des_ramp: "speed_limit" mode: centre of the end speeds is clip(v_des, v0 - v_des_ramp T,
            v0 + v_des_ramp T), m/s^2.
        a_max: Maximum longitudinal acceleration (hard), m/s^2.
        b_max: Maximum braking (hard), m/s^2.
        a_lat_max: Maximum lateral acceleration (hard), m/s^2.
        kappa_max: Maximum curvature (hard), 1/m (also the reference-line cap of LatticePlanner).
        v_back_tol: Minimum s_dot, m/s (no reversing).
        kappa_v_min: "segment" check: curvature only checked on segments faster than this, m/s.
        kappa_check: Curvature check. "segment": heading change per dt_kin segment above kappa_v_min
            (nuScenes default); "arc" (nuPlan): heading change on chords of at least kappa_ds m, at any
            speed.
        kappa_ds: Chord length of the "arc" curvature check, m.
        min_clearance: Circle-model clearance to predicted agents (hard), m.
        k_j: Weight of the squared-jerk integral.
        k_t: Weight of the manoeuvre duration.
        k_d: Weight of the squared lateral end offset.
        k_v: Weight of the squared end-speed deviation from v_des.
        k_lat: Weight of the lateral cost.
        k_lon: Weight of the longitudinal cost.
        k_prox: Weight per m^2 s of clearance below safety_margin.
        safety_margin: Clearance below which the proximity cost applies, m.
        k_occ: Weight of the fraction of check times whose footprint touches predicted occupancy.
        k_offroad: Weight of the off-road term: mean over the check times of the footprint fraction off
            the drivable mask ("fraction"), or of the worst corner's violation of offroad_margin in m
            (corners modes).
        offroad_hard: "fraction" mode: maximum footprint fraction off UniAD's drivable mask at any check
            time (> 1: soft term only).
        k_collide: Penalty per colliding check time (and per m of depth / violation) in the fallback
            tiers.
        dt_check: Time step of the collision and soft-cost checks, s.
        dt_kin: Time step of the kinematic checks, s.
        coll_score_thresh: Tracks below this score are ignored (CollisionParams.score_thresh).
        coll_modes: Forecast modes checked, "top" or "all" (CollisionParams.modes).
        coll_min_mode_prob: CollisionParams.min_mode_prob.
        fallback_brake: Deceleration of the brake-straight fallback, m/s^2.
        k_kappa_rate: nuPlan: weight of the mean over the 3 s of (dkappa/dt / kappa_rate_comf)^2, with
            kappa from the Frenet polynomials where the speed is above kappa_rate_v_min (0 = off).
        kappa_rate_comf: Normalising curvature rate, 1/(m s).
        kappa_rate_max: Hard curvature-rate limit (x 1.1 tolerance) in the kinematic check, 1/(m s)
            (0 = none).
        kappa_rate_v_min: Curvature rate counts only above this speed, m/s.
        check_yaw: Ego heading at the check times. "chord": direction from the previous check point;
            "frenet" (nuPlan): the candidate's own heading from the Frenet polynomials.
        offroad_mode: Road-limit check. "fraction": offroad_hard bounds the fraction of footprint
            points off the mask; "corners" (nuPlan): every footprint corner at least offroad_margin
            inside the drivable mask (signed distance) unless the ego already violates it (then no
            worse than now + 5 cm); "corners_soft" (nuPlan): hard limit offroad_min (or no deeper than
            now - 5 cm), the margin only in the soft term.
        offroad_margin: Corner margin of the corners modes, m.
        offroad_tier2: "corners" mode: if no candidate keeps the margin, try tier "near_edge" (cheapest
            collision-free candidate with every corner at least offroad_min inside) before "off_road".
        offroad_min: Minimum corner distance inside the road for "near_edge" / "corners_soft", m.
        offroad_abs: "corners" mode: the feasible tier needs the margin itself (5 cm tolerance); the
            near_edge tier then also accepts no deeper than now - 5 cm.
        col_stopped_ok: nuPlan: collisions, proximity and occupancy at check times where the candidate
            is slower than col_stop_speed do not count.
        col_stop_speed: Standing-still threshold of col_stopped_ok, m/s.
        check_horizon: Collision and cost checks run up to max(3 s, check_horizon), s (polynomials
            continued as in poly_eval; 0 = the 3 s plan only).
        nocol_rank: Ranking in tier "no_collision_free". "steps": cost + k_collide x (colliding steps +
            depth); "speed": colliding steps weighted by the candidate's speed there (m/s) + depth;
            "severity": latest first collision, then lowest speed at it, then cost.
        export_dense: Put the chosen candidate sampled every dense_dt s up to dense_horizon into
            info["dense"] (see frenet_dense); the 6 waypoints are unchanged. Used by the nuPlan adapter.
        dense_dt: Sample step of the dense export, s.
        dense_horizon: Horizon of the dense export, s.
    """

    # --- lattice
    d_offsets: tuple = (-3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.5)  # m, lateral end offsets (one lane = 3.5 m)
    hold_d0: bool = True  # also keep the current lateral offset
    T_samples: tuple = (2.0, 3.0, 4.0, 5.0)  # s, manoeuvre durations
    dv_samples: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)  # m/s around the desired speed
    stop_T: tuple = (1.0, 2.0, 3.0, 4.0, 6.0)  # s, stopping durations (v(T) = 0)
    follow: bool = True  # following candidates behind the lead vehicle
    follow_D0: float = 2.0  # m, standstill gap to the lead (bumper to bumper)
    follow_tau: float = 1.5  # s, time gap
    follow_lane_half: float = 1.75  # m, |d| of an agent centre that counts as in our lane
    # --- desired speed (velocity keeping)
    v_max: float = 20.0  # m/s, no speed limits in UniAD's outputs
    # nuPlan: follow distance from the lead's own (unswapped) length. CollisionChecker swaps boxes wider
    # than long, so e.g. a 1 x 2.5 m red-light box would count as 2.5 m long and the ego would stop 0.75 m
    # too early.
    lead_len_along: bool = False
    accel_horizon: float = 1.0  # s, v_des = v0 + a0 * this (driver's current intent)
    a_des_max: float = 2.0  # m/s^2, |a0| clip for v_des (comfort)
    a_lat_comfort: float = 2.0  # m/s^2, v_des <= sqrt(a_lat / kappa_ref) ahead
    # "current": v_des = v0 + a0 * accel_horizon (nuScenes, no speed limits known);
    # "speed_limit" (nuPlan only): frame.extra["speed_limit"]; the sampled end speeds are then centred on
    # what is reachable (v_des_ramp), the cost still pulls towards v_des
    v_des_mode: str = "current"
    # m/s, "current" mode: floor of the desired speed (0 = off). With 0 a stopped ego never pulls away
    # (v_des = v0 + a0 tau = 0) when the queue ahead moves; refline+st / speed use 5 m/s. Leads and
    # predicted agents still cap the plan through the follow / stop candidates and the collision check.
    v_des_min: float = 0.0
    # m/s^2, speed_limit mode: the centre of the end-speed samples is
    # clip(v_des, v0 - v_des_ramp T, v0 + v_des_ramp T); end speeds are capped at the speed limit
    v_des_ramp: float = 1.5
    # --- hard limits (feasibility)
    a_max: float = 3.0  # m/s^2 acceleration
    b_max: float = 8.0  # m/s^2 emergency braking
    a_lat_max: float = 4.0  # m/s^2
    kappa_max: float = 0.2  # 1/m (turning radius ~5 m)
    v_back_tol: float = 0.1  # m/s, no reversing
    kappa_v_min: float = 0.5  # m/s, curvature only checked above this speed ("segment" check)
    # "segment": heading change per dt_kin segment above kappa_v_min (nuScenes);
    # "arc" (nuPlan): on chords of >= kappa_ds m, at any speed (see LatticeTraj._plan_frenet)
    kappa_check: str = "segment"
    kappa_ds: float = 0.5  # m, chord length of the "arc" curvature check
    min_clearance: float = 0.0  # m, circle-model clearance to predicted agents (hard)
    # --- cost weights (Werling et al. 2010 / common reference implementation)
    k_j: float = 0.1  # squared-jerk integral
    k_t: float = 0.1  # manoeuvre duration
    k_d: float = 1.0  # squared lateral end offset
    k_v: float = 1.0  # squared end-speed deviation from v_des
    k_lat: float = 1.0  # weight of the lateral cost
    k_lon: float = 1.0  # weight of the longitudinal cost
    k_prox: float = 20.0  # per m^2 s of clearance below safety_margin
    safety_margin: float = 1.0  # m
    k_occ: float = 10.0  # x fraction of steps touching predicted occupancy
    k_offroad: float = 10.0  # x mean fraction of the footprint off drivable
    offroad_hard: float = 0.5  # max footprint fraction off UniAD's drivable mask at any check time (> 1: soft only)
    k_collide: float = 1000.0  # tier-2 penalty per step in collision (no feasible candidate)
    # --- evaluation
    dt_check: float = 0.25  # s, collision/cost time stamps
    dt_kin: float = 0.1  # s, kinematic checks
    coll_score_thresh: float = 0.3  # ignore tracks below this score (CollisionParams.score_thresh)
    coll_modes: str = "top"  # forecast modes checked (CollisionParams.modes)
    coll_min_mode_prob: float = 0.1  # CollisionParams.min_mode_prob
    fallback_brake: float = 4.0  # m/s^2, emergency fallback (brake straight ahead)
    # --- curvature rate (steering rate) of the candidates (nuPlan trackability; 0 = off, nuScenes default)
    # cost k * mean over the 3 s of (dkappa/dt / kappa_rate_comf)^2 (kappa from the Frenet polynomials,
    # Werling et al. 2010 transform, where the speed is above kappa_rate_v_min)
    k_kappa_rate: float = 0.0
    kappa_rate_comf: float = 0.1  # 1/(m s) (steering rate ~ wheel base x this, 0.31 rad/s for the Pacifica)
    kappa_rate_max: float = 0.0  # 1/(m s), hard limit (x 1.1) in the kinematic check; 0 = none
    kappa_rate_v_min: float = 1.0  # m/s, curvature undefined / irrelevant below
    # --- checks against nuPlan closed-loop failure modes (all off = nuScenes behaviour)
    # footprint / circle headings at the check times: "chord" = direction from the previous 0.25 s check
    # point (lags by half a chord: ~5 deg at kappa 0.15, 5 m/s, front corners 0.3 m off); "frenet" = the
    # candidate's own heading (Werling transform of the polynomials, held at standstill)
    check_yaw: str = "chord"
    # "fraction": offroad_hard = max fraction of 15 footprint points off the mask (one whole corner may be
    # off at 0.07);
    # "corners": every footprint corner at least offroad_margin inside the drivable mask at every check time
    # (signed distance field), unless the ego already violates it now (then: no worse than now + 5 cm); soft
    # term k_offroad x mean corner violation (m); the off_road tier picks the least violation;
    # "corners_soft": hard = every corner >= offroad_min inside (or no deeper than now - 5 cm), margin only
    # in the soft term k_offroad x mean corner violation (m): a hard margin made standing still the only
    # feasible plan in narrow roads
    offroad_mode: str = "fraction"
    offroad_margin: float = 0.3  # m, corners modes
    # corners mode: if no candidate keeps the margin, tier "near_edge" = cheapest collision-free candidate
    # with every corner >= offroad_min inside (before the least-violation off_road tier, which picks
    # standing still near an edge)
    offroad_tier2: bool = False
    offroad_min: float = 0.0  # m
    # corners mode: the feasible tier needs the margin itself (default: no worse than now + 5 cm when the
    # ego is already within it, which near an edge in a narrow road left only standing still feasible);
    # the near_edge tier then also accepts "no deeper than now - 5 cm" for an ego closer than offroad_min
    offroad_abs: bool = False
    # collisions / proximity / occupancy at check times where the candidate stands (speed < col_stop_speed)
    # do not count: a standing ego cannot avoid an agent that drives into it, and constant-velocity
    # forecasts run crossing / oncoming agents through a waiting ego, so stopping looked as bad as driving on
    col_stopped_ok: bool = False
    col_stop_speed: float = 0.1  # m/s
    # s, collision / cost check times up to max(3 s plan, this) (polynomials continued as in poly_eval;
    # constant-velocity forecasts reach 6 s); 0 = the 3 s plan only
    check_horizon: float = 0.0
    # ranking in tier no_collision_free: "steps" = cost + k_collide x (colliding steps + depth) (default;
    # favours driving through an agent quickly over braking) | "speed": colliding steps weighted by the
    # candidate's speed there (m/s) + depth | "severity": latest first collision, then lowest speed at it,
    # then cost (the circle model's phantom overlaps when passing close count as early collisions)
    nocol_rank: str = "steps"
    # --- dense export (nuPlan adapter option native_dense; the 6 waypoints are unchanged)
    # also put the chosen candidate itself, every dense_dt s up to dense_horizon (polynomials continued as
    # in poly_eval), into info["dense"] (see frenet_dense)
    export_dense: bool = False
    dense_dt: float = 0.1  # s
    dense_horizon: float = 8.0  # s


@dataclass
class LatticeTrajParams(RefPathParams, LatticeCoreParams):
    """Parameters of LatticeTraj: the fields of LatticeCoreParams, then those of RefPathParams.

    The fields are documented in [`LatticeCoreParams`][cplan.planners.lattice.LatticeCoreParams] (lattice, limits,
    costs) and [`RefPathParams`][cplan.planners.lattice.RefPathParams] (reference-path conditioning); this class adds
    none.
    """


@dataclass
class LatticeParams(LatticeTrajParams):
    """Parameters of the stand-alone lattice: LatticeTraj's fields plus the map reference line.

    The ref_* fields map to the cplan.refline.RefLineParams fields of the same name without the prefix
    (kappa_max is shared with the lattice); all other RefLineParams fields keep their defaults.

    Attributes:
        ref_lookahead: Path length scored on the masks, m.
        ref_turn_deg: Heading change that makes a candidate a left / right turn, deg (only used by the
            "heading" command rule; the default rule is "lateral3s").
        ref_straight_max_deg: Heading change still compatible with "go straight", deg (as ref_turn_deg).
        ref_min_cmd_score: Minimum score of the best candidate matching the command.
        ref_min_score: Below this mask score the reference line falls back.
        ref_follow_road: Road-following shift of the line: "off", "near_edge" or "centre".
        ref_max_shift: Clip of the road-following shift, m.
    """

    ref_lookahead: float = 40.0  # see cplan.refline.RefLineParams
    ref_turn_deg: float = 20.0
    ref_straight_max_deg: float = 45.0
    ref_min_cmd_score: float = 0.6
    ref_min_score: float = 0.35
    ref_follow_road: str = "off"
    ref_max_shift: float = 2.0


class LatticeTraj(TrajPlanner):
    """Trajectory planner "lattice": Frenet lattice around an external reference path (compose.PathResult).

    The Frenet frame is built on ref.path (reference_frenet: cusps cut, extended straight, smoothed
    only if its curvature is above path_kappa_max); end offsets d(T) are relative to it, the desired
    speed is capped by its curvature ahead, the lead vehicle is searched along it. A grid of
    end states (lateral offsets d_offsets x durations T_samples x end speeds dv_samples, plus stopping
    and following rows) is connected to the ego state by quintic / quartic polynomials, checked for
    kinematic limits (a_max, b_max, kappa_max, a_lat_max), collisions with predicted agents
    (min_clearance, circle model) and the drivable mask (offroad_mode), and ranked by the Werling cost
    (k_j, k_t, k_d, k_v) plus proximity, occupancy and off-road terms; tiered fallbacks and info keys
    are described in the module docstring. ref.ok=False (source fallback path) is followed all the
    same and recorded as info["ref_ok"].

    An optional attribute `select_hook` set on an instance (unset by default) receives the ranked
    candidates as a dict and may return another candidate index (None keeps the choice).
    """

    name = "lattice"
    Params = LatticeTrajParams

    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Plan the lattice trajectory around `ref.path`.

        Args:
            frame: Perception frame (agents, occupancy, drivable mask, ego CAN-bus state).
            ref: Path from the path source; `ref.path` is a (P, 2) float array of (x, y) in metres,
                ordered forward from the ego.

        Returns:
            PlanOutput with `traj` (N_STEPS, 2) float array of (x, y) in metres at t = 0.5 ... 3 s
            and `info` (tier, kind, d_T, T, v_T, cost, min_clearance, candidate counts, path
            conditioning keys). On a runtime error or non-finite plan: braking straight ahead at
            fallback_brake with info["fallback"].

        Raises:
            ConfigurationError: For an unknown string option or the "speed_limit" mode without a speed
                limit in the frame.
        """
        info = {}
        try:
            F, cinfo = reference_frenet(ref.path, self.p)
            traj, info = self._plan_frenet(frame, F)
            info.update(cinfo)
            if not getattr(ref, "ok", True):
                info["ref_ok"] = False
            if traj.shape == (N_STEPS, 2) and np.all(np.isfinite(traj)):
                return PlanOutput(traj, info)
            info["fallback"] = "non-finite plan"
        except ConfigurationError:
            raise
        except Exception as e:  # noqa: BLE001  (never crash)
            info = dict(info, fallback=f"error: {type(e).__name__}: {e}")
        return PlanOutput(brake_straight(frame, self.p.fallback_brake), info)

    # ---------------------------------------------------------------------------------------
    def _plan_frenet(self, frame, F):
        """Run steps 2-5 of the module docstring in the Frenet frame F; return (traj (N_STEPS, 2), info)."""
        p = self.p
        info = {}

        # ---- start state in Frenet coordinates
        v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
        a0 = float(frame.ego_accel) if np.isfinite(frame.ego_accel) else 0.0
        w0 = float(frame.ego_yaw_rate) if np.isfinite(frame.ego_yaw_rate) else 0.0
        (s0,), (d0,) = F.to_sd(np.zeros((1, 2)))
        th = float(F.heading(s0))
        kr = float(F.curvature(s0))
        dth = (np.pi / 2 - th + np.pi) % (2 * np.pi) - np.pi
        sd0 = v0 * np.cos(dth) / max(1 - kr * d0, 0.1)
        dd0 = v0 * np.sin(dth)
        sdd0 = float(np.clip(a0 * np.cos(dth), -p.b_max, p.a_max))
        ddd0 = float(np.clip(a0 * np.sin(dth) + v0 * np.cos(dth) * (w0 - kr * sd0), -p.a_lat_max, p.a_lat_max))

        # ---- desired speed: current speed + intent (or the lane speed limit), capped by the curvature ahead
        v_top = p.v_max  # highest sampled end speed
        if p.v_des_mode == "current":
            v_des = v0 + float(np.clip(a0, -p.a_des_max, p.a_des_max)) * p.accel_horizon
            if p.v_des_min > 0:  # off by default: keeps a negative v_des (braking) bit-identical
                v_des = max(v_des, p.v_des_min)
        elif p.v_des_mode == "speed_limit":
            v_des = frame_speed_limit(frame)
            v_top = min(p.v_max, v_des)  # never plan above the speed limit
        else:
            raise ConfigurationError(f"lattice: unknown v_des_mode {p.v_des_mode!r}")
        s_ahead = np.linspace(s0, s0 + max(v0 * N_STEPS * DT, 10.0), 40)
        k_ahead = float(np.abs(F.curvature(s_ahead)).max())
        v_curve = np.sqrt(p.a_lat_comfort / max(k_ahead, 1e-6))
        v_des = float(np.clip(min(v_des, v_curve), 0.0, p.v_max))
        info.update(v_des=v_des, v0=v0, d0=float(d0))

        checker = CollisionChecker(
            frame,
            CollisionParams(score_thresh=p.coll_score_thresh, modes=p.coll_modes, min_mode_prob=p.coll_min_mode_prob),
        )

        # ---- lattice of end states
        d_set = [float(x) for x in p.d_offsets]
        if p.hold_d0 and not any(abs(d0 - x) < 0.1 for x in d_set):
            d_set.append(float(d0))
        d_near = sorted({0.0, round(float(d0), 3)})
        rows = []  # (kind, d_T, T_lat, lon_type, sT, vT, T_lon)
        for T in p.T_samples:
            v_c = (
                v_des
                if p.v_des_mode == "current"
                else float(np.clip(v_des, v0 - p.v_des_ramp * T, v0 + p.v_des_ramp * T))
            )
            for dT in d_set:
                for vT in sorted({float(np.clip(v_c + dv, 0.0, v_top)) for dv in p.dv_samples}):
                    rows.append((0, dT, T, 0, np.nan, vT, T))
        Tl_lo, Tl_hi = min(p.T_samples), max(p.T_samples)
        for T in p.stop_T:
            for dT in d_near:
                rows.append((1, dT, float(np.clip(T, Tl_lo, Tl_hi)), 0, np.nan, 0.0, T))
        lead = self._lead(F, checker, s0) if p.follow else None
        if lead is not None:
            info["lead"] = dict(s=round(lead[0], 2), d=round(lead[1], 2))
            for T in p.T_samples:
                pos, _ = checker.agent_state([T, T + 0.1])
                st, _ = F.to_sd(pos[lead[2], lead[4]])
                v_l = max((st[1] - st[0]) / 0.1, 0.0)
                veh = ego_vehicle()
                L_lead = lead[3]
                # unswapped length (wide boxes: red-light rows, barriers)
                if p.lead_len_along and checker.raw_size is not None:
                    L_lead = float(checker.raw_size[lead[2], 0])
                s_tgt = st[0] - L_lead / 2 - (veh.length / 2 + veh.centre_offset) - (p.follow_D0 + p.follow_tau * v_l)
                if s_tgt <= s0 + 0.1:
                    continue
                for dT in d_near:
                    rows.append((2, dT, T, 1, s_tgt, v_l, T))
        R = np.array(rows, float)
        kind, dT, Tlat, ltype, sT, vT, Tlon = R.T
        K = len(R)

        # ---- polynomials
        c_lat = quintic(d0, dd0, ddd0, dT, 0.0, 0.0, Tlat)
        c_lon = quartic(s0, sd0, sdd0, vT, 0.0, Tlon)
        q = ltype == 1
        if q.any():
            c_lon[q] = quintic(s0, sd0, sdd0, sT[q], vT[q], 0.0, Tlon[q])

        # ---- kinematic feasibility on a dense grid
        H = N_STEPS * DT
        tk = np.arange(0.0, H + 1e-9, p.dt_kin)[None].repeat(K, 0)
        s_k, sv_k, sa_k = poly_eval(c_lon, Tlon, tk)
        d_k, dv_k, da_k = poly_eval(c_lat, Tlat, tk)
        xy_k = F.to_xy(s_k, d_k)  # (K, n, 2)
        seg = np.diff(xy_k, axis=1)
        ln = np.linalg.norm(seg, axis=-1)
        spd = ln / p.dt_kin
        acc = np.diff(spd, axis=1) / p.dt_kin
        hd = np.arctan2(seg[..., 1], seg[..., 0])
        hd = np.concatenate([np.full((K, 1), np.pi / 2), hd], 1)  # ego heading first
        moving = np.concatenate([np.ones((K, 1), bool), spd > p.kappa_v_min], 1)
        # hold the heading through (near) standstill, then curvature between consecutive moving segments
        hd_h = hd.copy()
        for j in range(1, hd.shape[1]):
            hd_h[:, j] = np.where(moving[:, j], hd[:, j], hd_h[:, j - 1])
        dpsi = (np.diff(hd_h, axis=1) + np.pi) % (2 * np.pi) - np.pi
        if p.kappa_check == "arc":
            # discrete curvature on chords of >= kappa_ds metres: heading change between consecutive chords over
            # their mean length (first chord against the ego heading: 2 dpsi / length). The segment rule divides a
            # vertex kink of the piecewise-linear Frenet frame (vertices every 0.25 m) by a ~5-10 cm segment at a
            # crawl (apparent curvature 0.4-0.9 1/m on a 0.15 1/m bend): no candidate could start from standstill
            # on a curved reference. Speed-independent, so the kappa_v_min exemption is not needed.
            kap = np.zeros_like(ln)
            a_xy, a_hd = xy_k[:, 0], np.full(K, np.pi / 2)
            prev, run_l = np.zeros(K), np.zeros(K)
            for j in range(ln.shape[1]):
                run_l = run_l + ln[:, j]
                ready = run_l >= p.kappa_ds
                ch = xy_k[:, j + 1] - a_xy
                h = np.arctan2(ch[:, 1], ch[:, 0])
                dp = np.abs((h - a_hd + np.pi) % (2 * np.pi) - np.pi)
                kap[:, j] = np.where(ready, dp / np.maximum(0.5 * (run_l + prev), 1e-6), 0.0)
                a_xy = np.where(ready[:, None], xy_k[:, j + 1], a_xy)
                a_hd = np.where(ready, h, a_hd)
                prev = np.where(ready, run_l, prev)
                run_l = np.where(ready, 0.0, run_l)
        elif p.kappa_check == "segment":
            kap = np.where(moving[:, 1:], np.abs(dpsi) / np.maximum(ln, 1e-6), 0.0)
        else:
            raise ConfigurationError(f"lattice: unknown kappa_check {p.kappa_check!r}")
        a_lat = kap * spd**2
        ok_kin = (
            (sv_k >= -p.v_back_tol).all(1)
            & (sa_k <= p.a_max + 1e-6).all(1)
            & (sa_k >= -p.b_max - 1e-6).all(1)
            & (acc <= p.a_max * 1.1 + 0.2).all(1)
            & (acc >= -p.b_max * 1.1 - 0.2).all(1)
            & (kap <= p.kappa_max * 1.1).all(1)
            & (a_lat <= p.a_lat_max * 1.1).all(1)
        )
        c_kr = 0.0
        if p.k_kappa_rate > 0 or p.kappa_rate_max > 0:
            kdot = _frenet_kappa_rate(F, s_k, sv_k, sa_k, d_k, dv_k, da_k, p.dt_kin, p.kappa_rate_v_min)
            c_kr = p.k_kappa_rate * ((kdot / p.kappa_rate_comf) ** 2).mean(1)
            if p.kappa_rate_max > 0:
                ok_kin &= (np.abs(kdot) <= p.kappa_rate_max * 1.1).all(1)
            info["kappa_rate_check"] = True

        # ---- collision and soft costs at the check time stamps
        tc = np.arange(p.dt_check, max(H, p.check_horizon) + 1e-9, p.dt_check)
        s_c, sv_c, _ = poly_eval(c_lon, Tlon, tc[None].repeat(K, 0))
        d_c, dv_c, _ = poly_eval(c_lat, Tlat, tc[None].repeat(K, 0))
        xy_c = F.to_xy(s_c, d_c)
        if p.check_yaw == "chord":
            yaw_c = None
        elif p.check_yaw == "frenet":
            yaw_c = _frenet_yaw(F, s_c, sv_c, d_c, dv_c)
        else:
            raise ConfigurationError(f"lattice: unknown check_yaw {p.check_yaw!r}")
        clr = checker.clearance(xy_c, tc, yaw_c)  # (K, nc)
        spd_c = np.hypot(sv_c * np.maximum(1.0 - F.curvature(np.clip(s_c, F.s[0], F.s[-1])) * d_c, 0.1), dv_c)
        stopped = None
        if p.col_stopped_ok:
            stopped = spd_c < p.col_stop_speed
            clr = np.where(stopped, np.inf, clr)
        collide = (clr < p.min_clearance).any(1)
        prox = (np.maximum(0.0, p.safety_margin - clr) ** 2).sum(1) * p.dt_check
        occ_hits = checker.occupancy_hits(xy_c, tc, yaw_c)
        if stopped is not None:
            occ_hits = occ_hits & ~stopped
        occ = occ_hits.mean(1)
        if p.offroad_mode == "fraction":
            offr = checker.off_drivable(xy_c, yaw_c).mean(1)
        elif p.offroad_mode in ("corners", "corners_soft"):
            dist0 = float(checker.drivable_distance(np.zeros((1, 2)), np.array([np.pi / 2]))[0])
            dist_c = checker.drivable_distance(xy_c, yaw_c)  # (K, nc) m, min over the corners
            viol = np.maximum(0.0, p.offroad_margin - dist_c)
            viol_ok = max(0.0, p.offroad_margin - dist0) + 0.05
            # near_edge tier: corners at least offroad_min inside; offroad_abs: or no deeper than now (- 5 cm)
            # when the ego is already closer to / beyond the edge (otherwise an ego outside could only pick
            # the least violation)
            edge_min = min(p.offroad_min, dist0 - 0.05) if p.offroad_abs else p.offroad_min
            offr = viol.mean(1)
            info["drv_dist0"] = round(dist0, 2)
        else:
            raise ConfigurationError(f"lattice: unknown offroad_mode {p.offroad_mode!r}")

        # ---- Werling cost
        c_d = p.k_j * jerk_integral(c_lat, Tlat) + p.k_t * Tlat + p.k_d * dT**2
        c_s = p.k_j * jerk_integral(c_lon, Tlon) + p.k_t * Tlon + p.k_v * (v_des - vT) ** 2
        cost = p.k_lat * c_d + p.k_lon * c_s + p.k_prox * prox + p.k_occ * occ + p.k_offroad * offr
        if p.k_kappa_rate > 0:
            cost = cost + c_kr

        # leaving the drivable area is a (tiered) hard constraint: a soft cost of at most k_offroad
        # lost against the stop / follow rows' speed term and made the lattice swerve off the road
        if p.offroad_mode == "corners_soft":
            # hard: corners stay inside the road by offroad_min (or no deeper than now - 5 cm); the margin is
            # only the soft term
            dmin = min(p.offroad_min, dist0 - 0.05)
            viol_hard = np.maximum(0.0, dmin - dist_c)  # m beyond the hard limit
            onroad = (viol_hard <= 0.0).all(1)
        elif p.offroad_mode == "corners":
            # offroad_abs: the margin itself (5 cm tolerance); egos already within it are the near_edge tier's job
            if p.offroad_abs:
                viol_ok = 0.05
            onroad = (viol <= viol_ok).all(1)
        else:
            onroad = (checker.off_drivable(xy_c, yaw_c) <= p.offroad_hard).all(1)
        feas = ok_kin & ~collide & onroad
        if feas.any():
            tier, sel = "feasible", np.where(feas, cost, np.inf)
        elif (
            p.offroad_mode == "corners"
            and p.offroad_tier2
            and (ok_kin & ~collide & (viol <= p.offroad_margin - edge_min).all(1)).any()
        ):
            # no candidate keeps the margin (narrow road, tight turn, start near the edge): the cheapest one
            # whose corners stay at least offroad_min inside (otherwise standing still, the least violation,
            # always won)
            tier, sel = (
                "near_edge",
                np.where(ok_kin & ~collide & (viol <= p.offroad_margin - edge_min).all(1), cost, np.inf),
            )
        elif (ok_kin & ~collide).any():
            tier, sel = "off_road", np.where(ok_kin & ~collide, cost, np.inf)
            if p.offroad_mode == "corners":  # least corner violation first (k_collide per metre), then cost
                sel = sel + p.k_collide * viol.max(1)
            elif p.offroad_mode == "corners_soft":
                sel = sel + p.k_collide * viol_hard.max(1)
        elif ok_kin.any():
            if p.nocol_rank == "steps":
                pen = p.k_collide * (clr < p.min_clearance).sum(1) + p.k_collide * np.maximum(0, -clr.min(1))
                tier, sel = "no_collision_free", np.where(ok_kin, cost + pen, np.inf)
            elif p.nocol_rank == "speed":
                # colliding steps weighted by the ego speed there (m/s): a standing ego cannot be at fault, a
                # slow one hits softly; + depth term as "steps"
                hit = clr < p.min_clearance
                pen = p.k_collide * (hit * spd_c).sum(1) + p.k_collide * np.maximum(0, -clr.min(1))
                tier, sel = "no_collision_free", np.where(ok_kin, cost + pen, np.inf)
            elif p.nocol_rank == "severity":
                hit = clr < p.min_clearance
                first = np.where(hit.any(1), np.argmax(hit, 1), hit.shape[1])
                v_hit = np.where(first < hit.shape[1], spd_c[np.arange(K), np.minimum(first, hit.shape[1] - 1)], 0.0)
                order = np.lexsort((cost, np.round(v_hit, 1), -first))  # latest first collision, slowest, cheapest
                rank = np.empty(K)
                rank[order] = np.arange(K)
                tier, sel = "no_collision_free", np.where(ok_kin, rank, np.inf)
            else:
                raise ConfigurationError(f"lattice: unknown nocol_rank {p.nocol_rank!r}")
        else:
            pen = p.k_collide * (clr < p.min_clearance).sum(1)
            tier, sel = "no_kinematic_feasible", cost + pen
        b = int(np.argmin(sel))
        hook = getattr(self, "select_hook", None)
        if hook is not None:
            # optional external re-selection (e.g. a tracking-aware check in a NAVSIM agent): an attribute
            # `select_hook` set on the instance receives the ranked candidates and returns an index (None = keep
            # b). Unset by default.
            hb = hook(
                dict(
                    b=b,
                    sel=sel,
                    tier=tier,
                    c_lon=c_lon,
                    Tlon=Tlon,
                    c_lat=c_lat,
                    Tlat=Tlat,
                    F=F,
                    checker=checker,
                    p=p,
                    kind=kind,
                    dT=dT,
                    vT=vT,
                    cost=cost,
                    ok_kin=ok_kin,
                    collide=collide,
                    frame=frame,
                )
            )
            if hb is not None and hb != b:
                info["hook_from"] = b
                b = int(hb)
        s_o, _, _ = poly_eval(c_lon[b : b + 1], Tlon[b : b + 1], OUT_T[None])
        d_o, _, _ = poly_eval(c_lat[b : b + 1], Tlat[b : b + 1], OUT_T[None])
        traj = F.to_xy(s_o[0], d_o[0])
        if p.export_dense:
            info["dense"] = frenet_dense(
                F, c_lon[b], Tlon[b], c_lat[b], Tlat[b], p.dense_horizon, p.dense_dt, p.kappa_max
            )
        info.update(
            tier=tier,
            n_cand=K,
            n_kin_ok=int(ok_kin.sum()),
            n_feasible=int(feas.sum()),
            kind=["keep", "stop", "follow"][int(kind[b])],
            d_T=float(dT[b]),
            T=float(Tlon[b]),
            v_T=float(vT[b]),
            cost=float(cost[b]),
            min_clearance=float(clr[b].min()),
        )
        return traj, info

    def _lead(self, F, checker, s0):
        """Return the nearest vehicle ahead in the lane within 80 m: (s, d, checker index, length, mode) or None."""
        if len(checker.xy0) == 0:
            return None
        veh = np.isin(checker.labels, VEHICLE_IDS)
        if not veh.any():
            return None
        s, d = F.to_sd(checker.xy0)
        ahead = veh & (s > s0) & (np.abs(d) < self.p.follow_lane_half) & (s < s0 + 80.0)
        if not ahead.any():
            return None
        i = int(np.flatnonzero(ahead)[np.argmin(s[ahead])])
        mode = 0
        if checker.paths.shape[1] > 1:  # all modes kept: follow the most likely one
            a = checker.frame.agents
            orig = np.flatnonzero(a.scores >= checker.p.score_thresh)[i]
            mode = int(np.argmax(a.mode_probs[orig]))
        return float(s[i]), float(d[i]), i, float(checker.size[i, 0]), mode


class LatticePlanner(Planner):
    """Stand-alone planner "lattice": map reference line (cplan.refline, ref_* params) + LatticeTraj.

    Same as the composite "refline+lattice" except that the line here is extracted with the ref_*
    params and the lattice's kappa_max. See LatticeTraj for the algorithm and LatticeParams for the
    parameters.

    Example:
        `frame` is a PerceptionFrame:

        ```python
        from cplan.planners import get_planner

        planner = get_planner("lattice", v_des_min=5.0)
        out = planner.plan(frame)  # out.traj (6, 2); out.info["tier"], out.info["ref"]
        ```
    """

    name = "lattice"
    Params = LatticeParams

    def _traj(self):
        """Return the LatticeTraj with this planner's lattice and reference-path fields."""
        return LatticeTraj(**{f.name: getattr(self.p, f.name) for f in fields(LatticeTrajParams)})

    def _reference(self, frame):
        """Return the map reference line (cplan.refline) with the ref_* params as (line (P, 2), info)."""
        p = self.p
        rp = RefLineParams(
            lookahead=p.ref_lookahead,
            turn_deg=p.ref_turn_deg,
            straight_max_deg=p.ref_straight_max_deg,
            min_cmd_score=p.ref_min_cmd_score,
            min_score=p.ref_min_score,
            follow_road=p.ref_follow_road,
            max_shift=p.ref_max_shift,
            kappa_max=p.kappa_max,
        )
        return reference_line(frame, frame.command, rp)

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan one frame: map reference line, then the lattice around it.

        Args:
            frame: Perception frame (uses the command and the BEV masks for the reference line).

        Returns:
            PlanOutput with `traj` (N_STEPS, 2) float array of (x, y) in metres at t = 0.5 ... 3 s;
            `info` holds LatticeTraj's keys plus "ref" (reference-line method) and "ref_info". On a
            runtime error: braking straight ahead at fallback_brake with info["fallback"].

        Raises:
            ConfigurationError: As LatticeTraj.plan_traj.
        """
        try:
            line, rinfo = self._reference(frame)
            out = self._traj().plan_traj(frame, PathResult(np.asarray(line, float), True, rinfo))
            out.info = dict(ref=rinfo.get("method"), ref_info=rinfo, **out.info)
            return out
        except ConfigurationError:
            raise
        except Exception as e:  # noqa: BLE001  (never crash)
            return PlanOutput(
                brake_straight(frame, self.p.fallback_brake), dict(fallback=f"error: {type(e).__name__}: {e}")
            )
