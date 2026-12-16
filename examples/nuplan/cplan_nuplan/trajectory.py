"""Planner output (6 waypoints at 0.5 ... 3 s, cplan frame) -> dense, consistent states for nuPlan.

Benchmark: nuPlan closed loop (through [`cplan_nuplan.adapter`][cplan_nuplan.adapter]). Dependencies:
numpy and scipy (core). No environment variables. All arrays are in the cplan frame of the plan's start state (origin
on the rear axle, x right, y forward, metres; yaw in radians from +x, so straight ahead = pi/2); the adapter
transforms them to nuPlan's global frame.

The waypoints are rear-axle positions (the adapter puts the planned point on the rear axle), so no
reference-point conversion is needed; this module only densifies and extends them:

- progress s(t): monotone cubic Hermite through (t_k, s_k) (PCHIP slopes; slope at t = 0 = current speed, capped
  at 3x the first secant so the curve stays monotone; Fritsch-Carlson), i.e. never backwards, speed and
  acceleration continuous inside the plan;
- geometry: cubic spline x(s), y(s) through the waypoints (chord-length parameter), start tangent = ego heading
  (+y); heading = tangent direction, curvature from the spline;
- t > 3 s: constant final speed along the final heading, zero acceleration and curvature, up to `horizon`
  (nuPlan's LQR tracker looks 1 s ahead; 8 s also covers open-loop metrics).

Waypoints are reproduced exactly at t_k. A plan that does not move (< 5 cm) gives a standing trajectory.
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator

PLAN_DT = 0.5


def _forward_waypoints(P, d_min=0.1, max_turn=1.0):
    """Compute robust progress for dense_states(robust=True).

    Waypoints (incl. the origin) that lie behind the direction of travel (turn > max_turn rad from the previous
    kept direction, start direction +y) or within d_min m of the last kept point are left out of the geometry;
    their progress is the projection onto the previous direction of travel. Without this, a waypoint a few cm
    behind the previous one (a stopping / creeping plan, or a plan starting behind the ego) became a cusp: the
    spline reversed, the heading flipped by ~180 deg and nuPlan's LQR (which reads only the poses) steered to
    full lock.

    Args:
        P: (T + 1, 2) origin followed by the waypoints.
        d_min: Minimum step (m) for a waypoint to be kept.
        max_turn: Maximum direction change (rad) for a waypoint to be kept.

    Returns:
        `(sk, kept)`: non-decreasing progress (T + 1,) and the indices of the kept points.
    """
    keep, sk = [0], [0.0]
    d_prev = np.array([0.0, 1.0])
    c_min = np.cos(max_turn)
    for i in range(1, len(P)):
        d = P[i] - P[keep[-1]]
        L = float(np.linalg.norm(d))
        s_kept = sk[keep[-1]]
        if d_min > L or float(np.dot(d / max(L, 1e-12), d_prev)) < c_min:
            # left out of the geometry, but keeps its timing: progress = projection onto the previous direction of
            # travel (zero progress here made a stop-and-go staircase, |a| up to 5 m/s^2 at a start)
            sk.append(max(sk[-1], s_kept + max(float(np.dot(d, d_prev)), 0.0)))
            continue
        keep.append(i)
        sk.append(max(sk[-1], s_kept + L))
        d_prev = d / L
    return np.asarray(sk), np.asarray(keep)


def dense_states(plan, v0, horizon=8.0, dt=0.1, plan_dt=PLAN_DT, eps_move=0.05, robust=False):
    """Densify waypoints into consistent states (see the module docstring for the method).

    Args:
        plan: (T, 2) rear-axle waypoints at t = plan_dt ... T plan_dt in the cplan frame (ego at the origin
            heading +y).
        v0: Current speed (m/s); initial slope of the progress curve (capped for monotonicity).
        horizon: Output length (s); beyond the plan the final speed and heading are held.
        dt: Output spacing (s).
        plan_dt: Waypoint spacing (s).
        eps_move: Plans moving less than this (m) give a standing trajectory.
        robust: Progress and geometry from `_forward_waypoints` (adapter option `dense_robust`; no cusps
            from backward or tiny waypoint steps). False keeps the original behaviour.

    Returns:
        Dict of arrays at t = 0, dt, ..., horizon (n = horizon / dt + 1 samples): `t` (n,), `xy` (n, 2),
        `yaw` (n,, unwrapped, from +x), `v` (n,, m/s, >= 0), `a` (n,, m/s^2), `kappa` (n,, 1/m).
    """
    plan = np.asarray(plan, float)
    T = len(plan)
    tk = np.arange(T + 1) * plan_dt
    P = np.vstack([np.zeros((1, 2)), plan])
    n = int(round(horizon / dt)) + 1
    t = np.arange(n) * dt
    out = dict(t=t, xy=np.zeros((n, 2)), yaw=np.full(n, np.pi / 2), v=np.zeros(n), a=np.zeros(n), kappa=np.zeros(n))
    if robust:
        sk, kept = _forward_waypoints(P)
    else:
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        sk = np.r_[0.0, np.cumsum(seg)]
    if sk[-1] < eps_move:
        return out

    # progress s(t): monotone Hermite, initial slope = current speed (capped for monotonicity)
    m = PchipInterpolator(tk, sk).derivative()(tk)
    sec0 = (sk[1] - sk[0]) / plan_dt
    m[0] = min(max(float(v0), 0.0), 3.0 * sec0)
    S = CubicHermiteSpline(tk, sk, m)
    t_in = np.minimum(t, tk[-1])
    s_t = np.clip(S(t_in), 0.0, sk[-1])
    v_t = np.maximum(S.derivative()(t_in), 0.0)
    a_t = S.derivative(2)(t_in)

    # geometry x(s), y(s) through the distinct waypoints, start tangent = ego heading
    if robust:
        sn, Pn = sk[kept], P[kept]
    else:
        keep = np.r_[True, seg > 1e-3]
        sn, Pn = sk[keep], P[keep]
    if len(sn) >= 3:  # noqa: SIM108
        G = CubicSpline(sn, Pn, axis=0, bc_type=((1, np.array([0.0, 1.0])), "not-a-knot"))
    else:
        G = None
    if G is not None:
        xy = G(s_t)
        d1, d2 = G(s_t, 1), G(s_t, 2)
    else:  # one segment: straight line
        u = (Pn[-1] - Pn[0]) / max(sn[-1] - sn[0], 1e-9)
        xy = Pn[0] + (s_t - sn[0])[:, None] * u
        d1, d2 = np.broadcast_to(u, xy.shape), np.zeros_like(xy)
    yaw = np.arctan2(d1[:, 1], d1[:, 0])
    nrm = np.maximum(np.linalg.norm(d1, axis=1), 1e-9)
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / nrm**3

    # extension past the plan: constant final speed along the final heading
    ext = t > tk[-1] + 1e-9
    if ext.any():
        i_end = int(np.flatnonzero(~ext)[-1])
        v_end, yaw_end = v_t[i_end], yaw[i_end]
        dtt = t[ext] - tk[-1]
        xy[ext] = xy[i_end] + (v_end * dtt)[:, None] * np.array([np.cos(yaw_end), np.sin(yaw_end)])
        yaw[ext] = yaw_end
        v_t[ext] = v_end
        a_t[ext] = 0.0
        kappa[ext] = 0.0
    yaw = np.unwrap(yaw)
    out.update(xy=xy, yaw=yaw, v=v_t, a=a_t, kappa=kappa)
    return out


def dense_from_native(native, horizon=8.0, dt=0.1, eps_move=0.05):
    """Resample a planner's own dense trajectory into the dense-states format, without re-fitting.

    The output has the format of [`dense_states`][cplan_nuplan.trajectory.dense_states].

    Used with the adapter option `native_dense` (lattice / optim `export_dense`): states come from the
    planner's motion model (lattice: Frenet polynomials, optim: its integrated NLP solution), resampled
    linearly onto t = 0, dt, ... and extended past their end like dense_states (constant final speed along
    the final heading).

    Args:
        native: Dict with `t` (n,) from 0 (s), `xy` (n, 2) in the cplan frame (xy[0] = origin), `yaw`
            (from +x), `v`, `a`, `kappa`, all (n,).
        horizon: Output length (s).
        dt: Output spacing (s).
        eps_move: Trajectories moving less than this (m), or with fewer than 2 samples, give a standing
            trajectory.

    Returns:
        Same dict as [`dense_states`][cplan_nuplan.trajectory.dense_states].
    """
    t_n = np.asarray(native["t"], float)
    n = int(round(horizon / dt)) + 1
    t = np.arange(n) * dt
    out = dict(t=t, xy=np.zeros((n, 2)), yaw=np.full(n, np.pi / 2), v=np.zeros(n), a=np.zeros(n), kappa=np.zeros(n))
    xy_n = np.asarray(native["xy"], float).reshape(-1, 2)
    if len(t_n) < 2 or np.linalg.norm(np.diff(xy_n, axis=0), axis=1).sum() < eps_move:
        return out
    yaw_n = np.unwrap(np.asarray(native["yaw"], float))
    inside = t <= t_n[-1] + 1e-9
    ti = t[inside]
    xy, yaw, v, a, kap = np.zeros((n, 2)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    xy[inside, 0] = np.interp(ti, t_n, xy_n[:, 0])
    xy[inside, 1] = np.interp(ti, t_n, xy_n[:, 1])
    yaw[inside] = np.interp(ti, t_n, yaw_n)
    v[inside] = np.maximum(np.interp(ti, t_n, np.asarray(native["v"], float)), 0.0)
    a[inside] = np.interp(ti, t_n, np.asarray(native["a"], float))
    kap[inside] = np.interp(ti, t_n, np.asarray(native["kappa"], float))
    ext = ~inside
    if ext.any():
        i_end = int(np.flatnonzero(inside)[-1])
        v_end, yaw_end = v[i_end], yaw[i_end]
        dtt = t[ext] - t[i_end]
        xy[ext] = xy[i_end] + (v_end * dtt)[:, None] * np.array([np.cos(yaw_end), np.sin(yaw_end)])
        yaw[ext], v[ext], a[ext], kap[ext] = yaw_end, v_end, 0.0, 0.0
    out.update(xy=xy, yaw=yaw, v=v, a=a, kappa=kap)
    return out


def standing_states(horizon=8.0, dt=0.1):
    """Return the dense states of a standing ego (all zeros, yaw pi/2) up to `horizon` s.

    Same dict as [`dense_states`][cplan_nuplan.trajectory.dense_states].
    """
    return dense_states(np.zeros((6, 2)), 0.0, horizon, dt)


def brake_straight(v0, brake=4.0, n_steps=6, plan_dt=PLAN_DT):
    """Return a fallback plan that brakes straight ahead to a stop.

    Args:
        v0: Current speed (m/s); negative values count as 0.
        brake: Constant deceleration (m/s^2).
        n_steps: Number of waypoints.
        plan_dt: Waypoint spacing (s).

    Returns:
        (n_steps, 2) waypoints in the cplan frame (x = 0).
    """
    t = plan_dt * np.arange(1, n_steps + 1)
    v0 = max(float(v0), 0.0)
    tt = np.minimum(t, v0 / brake)
    return np.stack([np.zeros_like(t), v0 * tt - 0.5 * brake * tt**2], 1)
