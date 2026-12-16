"""Trajectory planner "st": speed profile s(t) along a fixed path, searched in the s-t diagram.

Role: second stage (cplan.compose.TrajPlanner) of composites such as "astar+st" or "refline+st". It is
modelled on the DP + QP speed optimizer of Apollo's EM planner (Fan et al., 2018). The geometric path
`ref.path` stays fixed; only s(t) is chosen. Steps:

1. Path: resampled at `ds_grid`; extended straight along its last heading up to the 4 s reach;
   curvature from heading differences smoothed over `kappa_window`, curve limit
   v <= sqrt(a_lat_max / kappa).
2. s-t obstacles: the ego footprint (5 circles, heading along the path) at every path sample s
   against every predicted agent (CollisionChecker circles: barriers along their long side,
   forecasts linearly interpolated) at every time t of a fine grid (`dt_field`, horizon `t_plan` =
   4 s > 3 s so the plan does not drive into something just after 3 s). A cell (t, s) is blocked if
   the clearance is below `margin`. Dropped: tracks below `score_thresh`, agents fully behind the
   ego's rear in its lane (|x| < `rear_halfwidth`; rear-end safety is the follower's job). Agents
   closer than `margin` at t = 0 (incl. circle-cover overlaps) keep their own margin d0 -
   `close_slack`: the start is never blocked and the ego cannot close the gap further. Optional:
   predicted occupancy (vehicles, t <= 2 s) also blocks cells.
3. DP over (t, s, v): stages every `dt_dp` s, constant-acceleration actions from -b_emergency to
   a_max in steps of `da`, states binned on (s, v) with the exact continuous (s, v, a) kept per bin
   (hybrid DP). Transitions are checked against the blocked field at every `dt_field` sub-step
   (hard constraint) and pay for acceleration, jerk (comfort guide |a| < a_comf = 2 m/s^2,
   |j| < j_comf = 2 m/s^3; beyond it costs extra), braking beyond b_max, deviation from the desired
   speed v_ref = min(cruise, curve limit), speed above the curve limit, and s-t proximity: the free
   s-gap to the next blocked cell ahead (below d_stop + t_headway * min(v, v_obs), and the
   deceleration needed to reach the edge speed v_obs there above b_follow), and the gap to the
   blocked cell behind (after going first) below `d_lead`. Because the search is over whole s(t)
   profiles, it can pass below a blocked region (yield / follow), above it (go first) or stop before
   it; stopping is exact (v clipped at 0, a separate v bin for standing still). Terminal cost: be
   able to reach v_obs at b_max before the next blocked cell at t_plan. If the hybrid DP finds no
   state at t_plan, it is retried once with half-size bins (dead-end representatives).
4. Smoothing (QP-like): piecewise-constant jerk on the `dt_field` grid, least squares on
   (s - s_dp)^2 + (v - v_dp)^2 + jerk^2 + accel^2 with the corridor the DP chose (the free s-interval around the
   DP profile at every field time), v >= 0 and acceleration bounds as constraints (active-set
   penalty iterations). If the result still violates anything, the raw DP profile is used.
5. Fallbacks: no collision-free profile -> candidates: the same DP with blocked cells as a cost
   ((0.1 + depth)^2 x time: least / shallowest overlap) and constant-acceleration profiles
   (emergency stop, b_max stop, hold speed, full acceleration). The soft DP is used if it only cuts
   into the margin (clearance >= 0), else the candidate with the largest minimum clearance, and if
   every candidate overlaps an agent the emergency stop (least impact speed). Any exception ->
   brake along the path at b_max. Mode and reason in info.

info: mode (dp / dp_fine / fallback_* / exception_brake), smoothed, decisions {frame agent index:
follow / yield / go_first / mixed / overlap}, stop, min_clearance(_3s), max_abs_a_3s, max_abs_j_3s,
max_a_lat_3s, v3, s3, counts of ignored agents, ms (planning time).

Conventions: the planning frame of cplan.interface (ego at the origin, x right, y forward, metres; yaw
in rad from +x, so straight ahead is pi/2; times in s); s is arclength along the path from the ego, in
m. Output: N_STEPS = 6 waypoints at DT = 0.5 s steps, t = 0.5 ... 3 s.
"""

import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from .collision import CollisionChecker, CollisionParams, circles, ego_circles, footprint_points
from .compose import PathResult, TrajPlanner
from .interface import DT, N_STEPS, OCC_GRID, PerceptionFrame, PlanOutput
from .planners.base import ConfigurationError, Params, frame_speed_limit
from .speed import extend_path, resample
from .vehicle import ego_vehicle

_INF = 1e18


@dataclass
class STParams(Params):
    """Parameters of the s-t planner (see the module docstring for the method).

    Attributes:
        v_max: Cap of the desired (cruise) speed, m/s. Soft: enters only through v_ref.
        cruise: Desired-speed rule. "current": max(v0, v_des_min) capped at v_max; "v_max": v_max;
            "speed_limit" (nuPlan only): min(frame.extra["speed_limit"], v_max), raises
            ConfigurationError if the frame has no speed limit.
        v_des_min: Floor of the desired speed in "current" mode, m/s (so a stopped ego pulls away).
        a_lat_max: Lateral acceleration of the curve limit v <= sqrt(a_lat_max / kappa), m/s^2.
        kappa_window: Path curvature = heading difference over +-kappa_window of arclength, m.
        a_max: Maximum acceleration, m/s^2 (hard).
        b_max: Comfortable braking, m/s^2; braking harder than this pays w_emerg.
        b_emergency: Maximum braking, m/s^2 (hard; lowest DP action).
        a_comf: Comfort bound on |a|, m/s^2; beyond it costs w_ax. Also the ramp rate of vref_ramp.
        j_comf: Comfort bound on |j|, m/s^3; beyond it costs w_jx.
        score_thresh: Tracks with a lower score are ignored.
        modes: Forecast modes checked: "top" (most likely mode) or "all" (modes with probability
            >= min_mode_prob).
        min_mode_prob: Minimum mode probability for modes="all".
        n_circles: Circles per box in the circle model (ego and agents).
        margin: Clearance below which an (s, t) cell is blocked, m.
        close_slack: Agents closer than `margin` at t = 0 get the margin d0 - close_slack instead, m.
        rear_halfwidth: Agents entirely behind the ego's rear bumper with |x| below this are ignored, m.
        use_occupancy: Also block cells where the ego footprint hits predicted vehicle occupancy
            (up to occ_t_max; disabled for the frame if the ego already hits it at t = 0).
        occ_t_max: Last occupancy time used, s.
        t_plan: Horizon of the s-t search, s (longer than the 3 s output so the plan stays consistent).
        dt_field: Time resolution of the s-t field and of the collision checks, s.
        dt_dp: DP stage length, s (rounded to a multiple of dt_field).
        ds_grid: Path resolution of the s-t field, m.
        da: Step of the DP acceleration actions, m/s^2 (0 is always included).
        ds_bin: DP state bin in s, m.
        dv_bin: DP state bin in v, m/s.
        w_v: Weight of (v - v_ref)^2 per second, v_ref = min(cruise, curve limit).
        vref_ramp: If True, v_ref(t, s) = min(cruise, curve limit(s), v0 + a_comf t); if False
            (default), v_ref(s) only.
        w_over: Weight of (v - curve limit)^2 above the curve limit.
        w_a: Weight of a^2.
        w_ax: Weight of (|a| - a_comf)^2 beyond the comfort bound.
        w_j: Weight of j^2.
        w_jx: Weight of (|j| - j_comf)^2 beyond the comfort bound.
        w_emerg: Weight of (b - b_max)^2 for braking b harder than b_max.
        d_stop: Standstill gap to the blocked region ahead, m.
        t_headway: Time gap to a moving lead, s.
        w_follow: Weight of (d_min - free gap ahead)^2, d_min = d_stop + t_headway min(v, v_obs), where
            v_obs is the speed of the blocked edge ahead along s.
        b_follow: Deceleration needed to reach v_obs at d_min above which w_decel applies, m/s^2.
        w_decel: Weight of (a_req - b_follow)^2, a_req = (v^2 - v_obs^2) / (2 (gap - d_min)).
        d_lead: Gap wanted to a blocked region behind (after going first), m.
        w_lead: Weight of (d_lead - free gap behind)^2.
        w_term: Terminal weight of (d_stop + (v^2 - v_obs^2) / (2 b_max) - free gap ahead)^2 at t_plan.
        w_block: Fallback (soft) DP only: cost per second in a blocked cell, times (0.1 + depth in m)^2.
        smooth: Smooth the DP profile (step 4 of the module docstring).
        w_s_track: Smoothing weight of (s - s_dp)^2 per field step.
        w_v_track: Smoothing weight of (v - v_dp)^2 per field step.
        w_j_smooth: Smoothing weight of j^2 dt.
        w_a_smooth: Smoothing weight of a^2 dt.
        export_xy4: Also export the planned positions at t = 0.5 ... 4 s as info["xy_out8"] ((8, 2),
            planning frame) from the same profile, for consumers with a 4 s horizon (the nuPlan
            example's `native_xy8`, for NAVSIM-style scoring).
    """

    # desired speed / limits (as SpeedParams)
    v_max: float = 15.0  # m/s, cap of the desired speed (soft: enters only via v_ref)
    # "current": desired = max(v0, v_des_min) capped at v_max; "v_max"; "speed_limit" (nuPlan only):
    # min(lane speed limit frame.extra["speed_limit"], v_max)
    cruise: str = "current"
    v_des_min: float = 5.0  # m/s, floor of the desired speed (a stopped ego pulls away)
    a_lat_max: float = 2.0  # m/s^2, curve limit v <= sqrt(a_lat_max / kappa)
    kappa_window: float = 2.0  # m, smoothing window of the path curvature
    a_max: float = 2.0  # m/s^2, max acceleration (hard)
    b_max: float = 4.0  # m/s^2, comfortable braking; harder braking pays w_emerg
    b_emergency: float = 8.0  # m/s^2, max braking (hard)
    a_comf: float = 2.0  # m/s^2, comfort guide |a| < 2
    j_comf: float = 2.0  # m/s^3, comfort guide |j| < 2
    # obstacles in the s-t plane
    score_thresh: float = 0.3  # ignore tracks below this score
    modes: str = "top"  # "top": most likely forecast mode; "all": modes with prob >= min_mode_prob
    min_mode_prob: float = 0.1  # modes "all": minimum mode probability
    n_circles: int = 5  # circles per box (ego and agents)
    margin: float = 0.3  # m, clearance below which an (s, t) cell is blocked
    close_slack: float = 0.1  # m; agents within `margin` at t = 0 get margin d0 - close_slack
    rear_halfwidth: float = 2.0  # m, agents fully behind the ego rear with |x| < this are ignored
    use_occupancy: bool = False  # also block cells hit by predicted occupancy (t <= occ_t_max)
    occ_t_max: float = 2.0  # s, occupancy is predicted up to 2 s
    # grids
    t_plan: float = 4.0  # s, s-t horizon (> 3 s output so the plan stays consistent)
    dt_field: float = 0.125  # s, time resolution of the s-t field and the collision checks
    dt_dp: float = 0.25  # s, DP stage length (multiple of dt_field)
    ds_grid: float = 0.25  # m, path resolution of the s-t field
    da: float = 0.5  # m/s^2, DP acceleration step
    ds_bin: float = 0.5  # m, DP state bin in s
    dv_bin: float = 0.5  # m/s, DP state bin in v
    # DP costs (per second)
    w_v: float = 1.0  # (v - v_ref)^2, v_ref = min(cruise, curve limit)
    # v_ref(t, s) = min(cruise, curve limit(s), v0 + a_comf t). Default False: v_ref(s) only, which
    # rewards dawdling where the curve limit rises along the path (at a crawl on a path that starts
    # curved, e.g. A* from standstill, every metre gained raises v_ref faster than the speed can
    # follow, so staying put is the cheapest profile)
    vref_ramp: bool = False
    w_over: float = 10.0  # (v - curve limit)^2 above the curve limit
    w_a: float = 0.5  # a^2
    w_ax: float = 5.0  # (|a| - a_comf)^2 beyond the comfort guide
    w_j: float = 0.05  # j^2
    w_jx: float = 0.5  # (|j| - j_comf)^2 beyond the comfort guide
    w_emerg: float = 20.0  # (b - b_max)^2 for braking harder than b_max
    d_stop: float = 2.0  # m, standstill gap to the blocked region ahead
    t_headway: float = 1.0  # s, time gap to a moving lead
    # (d_min - free gap ahead)^2, d_min = d_stop + t_headway * min(v, v_obs), v_obs = speed of the
    # blocked edge ahead along s (lead car speed)
    w_follow: float = 2.0
    b_follow: float = 2.0  # m/s^2, comfortable braking to reach v_obs at d_min (= comfort guide)
    w_decel: float = 5.0  # (a_req - b_follow)^2, a_req = (v^2 - v_obs^2) / 2 (gap - d_min)
    d_lead: float = 2.0  # m, gap wanted to a blocked region behind (after going first)
    w_lead: float = 2.0  # (d_lead - free gap behind)^2
    w_term: float = 5.0  # terminal: (d_stop + (v^2 - v_obs^2) / 2 b_max - free gap ahead)^2 at t_plan
    w_block: float = 1e4  # fallback only: per second in a blocked cell, x (0.1 + depth in m)^2
    # smoothing
    smooth: bool = True  # QP-like smoothing of the DP profile (step 4)
    w_s_track: float = 1.0  # (s - s_dp)^2 per field step
    w_v_track: float = 0.5  # (v - v_dp)^2 per field step
    w_j_smooth: float = 1.0  # j^2 dt
    w_a_smooth: float = 0.05  # a^2 dt
    # output (4 s consumers, e.g. NAVSIM-style scoring): also export the planned positions at 0.5 ... 4 s
    # (info["xy_out8"], planning frame) from the same s-t profile, so a 4 s consumer does not have to extrapolate
    # the 3 s waypoints
    export_xy4: bool = False


# ----------------------------------------------------------------------------- numba kernels


@njit(cache=False)
def _st_field(ego_c, ego_r, ego_bc, ego_R, ag_c, ag_r, ag_bc, ag_R, mode_ok, active, margin_a, cap):
    """Compute the s-t obstacle field of the ego circles along the path against all agents.

    Returns the blocked-depth field pen[t, s] = max over agents of (margin_a - clearance) (at least
    -cap), the clearance field clr[t, s] (min over agents, at most cap), and per agent and time the
    lowest / highest blocked s index (-1: none).
    """
    S = ego_c.shape[0]
    A, M, T = ag_c.shape[0], ag_c.shape[1], ag_c.shape[2]
    n = ego_c.shape[1]
    na = ag_c.shape[3]
    pen = np.full((T, S), -cap)
    clr = np.full((T, S), cap)
    lo = np.full((A, T), -1, np.int64)
    hi = np.full((A, T), -1, np.int64)
    for a in range(A):
        if not active[a]:
            continue
        for t in range(T):
            for i in range(S):
                best = cap
                for m in range(M):
                    if not mode_ok[a, m]:
                        continue
                    dx = ego_bc[i, 0] - ag_bc[a, m, t, 0]
                    dy = ego_bc[i, 1] - ag_bc[a, m, t, 1]
                    if np.sqrt(dx * dx + dy * dy) - ego_R - ag_R[a] > best:
                        continue
                    r = ego_r + ag_r[a, m, t]
                    for p in range(n):
                        for q in range(na):
                            dx = ego_c[i, p, 0] - ag_c[a, m, t, q, 0]
                            dy = ego_c[i, p, 1] - ag_c[a, m, t, q, 1]
                            d = np.sqrt(dx * dx + dy * dy) - r
                            if d < best:
                                best = d
                if best < clr[t, i]:
                    clr[t, i] = best
                pv = margin_a[a] - best
                if pv > pen[t, i]:
                    pen[t, i] = pv
                if pv > 0:
                    if lo[a, t] < 0:
                        lo[a, t] = i
                    hi[a, t] = i
    return pen, clr, lo, hi


@njit(cache=False)
def _gaps(blocked, ds, dt, n_win):
    """Compute the free gaps ahead / behind and the speed of the blocked edge ahead.

    Returns the free s-distance to the next blocked cell ahead / behind at each (t, s) (1e3 if none),
    and the speed of the blocked edge ahead along s (difference over n_win time steps, only where the
    gap grows, else 0; 0 where the edge appears / disappears).
    """
    T, S = blocked.shape
    ga = np.full((T, S), 1e3)
    gb = np.full((T, S), 1e3)
    for t in range(T):
        nxt = -1
        for i in range(S - 1, -1, -1):
            if blocked[t, i]:
                nxt = i
            if nxt >= 0:
                ga[t, i] = (nxt - i) * ds
        prv = -1
        for i in range(S):
            if blocked[t, i]:
                prv = i
            if prv >= 0:
                gb[t, i] = (i - prv) * ds
    vo = np.zeros((T, S))
    for t in range(T):
        t1 = min(t + n_win, T - 1)
        t0 = t1 - n_win if t1 - n_win >= 0 else 0
        if t1 == t0:
            continue
        for i in range(S):
            g0, g1 = ga[t0, i], ga[t1, i]
            if g0 < 999.0 and g1 < 999.0 and g1 > g0:
                vo[t, i] = (g1 - g0) / ((t1 - t0) * dt)
    return ga, gb, vo


@njit(cache=False)
def _step(s, v, a, h):
    """Advance (s, v) with constant acceleration a over h, stopping (not reversing) at v = 0."""
    if a < 0 and v + a * h < 0:
        return s + 0.5 * v * v / (-a), 0.0
    return s + v * h + 0.5 * a * h * h, v + a * h


@njit(cache=False)
def _dp(pen, ga, gb, vo, vref, vlim, ds_g, v0, a0, accels, dt, n_sub, K, ds_bin, dv, NSB, NVB, W, hard, ramp):
    """Run the hybrid DP over (stage, s bin, v bin).

    W = [w_v, w_over, w_a, w_ax, a_comf, w_j, w_jx, j_comf, w_emerg, b_max, w_follow, d_stop, t_headway,
    w_lead, d_lead, w_block, w_term, b_follow, w_decel]. hard: blocked cells are forbidden (else they
    cost w_block). ramp > 0: the speed-tracking target at time t is min(vref(s), v0 + ramp t)
    (vref_ramp); <= 0: vref(s). Returns the best action indices per stage (all -1 if no final state)
    and the total cost.
    """
    w_v, w_over, w_a, w_ax, a_comf, w_j, w_jx, j_comf, w_emerg, b_max = (
        W[0],
        W[1],
        W[2],
        W[3],
        W[4],
        W[5],
        W[6],
        W[7],
        W[8],
        W[9],
    )
    w_follow, d_stop, t_head, w_lead, d_lead, w_block, w_term = W[10], W[11], W[12], W[13], W[14], W[15], W[16]
    b_follow, w_decel = W[17], W[18]
    S = pen.shape[1]
    NA = accels.shape[0]
    cost = np.full((K + 1, NSB, NVB), _INF)
    Ss = np.zeros((K + 1, NSB, NVB))
    Vs = np.zeros((K + 1, NSB, NVB))
    As = np.zeros((K + 1, NSB, NVB))
    par = np.full((K + 1, NSB, NVB), -1, np.int64)
    act = np.full((K + 1, NSB, NVB), -1, np.int64)
    # v bin 0 is reserved for standing still (v == 0): a creeping state must never replace the
    # stopped one in its bin (it may be a dead end where waiting is safe)
    jv0 = 0 if v0 <= 0.0 else min(1 + int(v0 / dv), NVB - 1)
    cost[0, 0, jv0] = 0.0
    Vs[0, 0, jv0] = v0
    As[0, 0, jv0] = a0
    h = dt / n_sub
    for k in range(K):
        for ib in range(NSB):
            for jv in range(NVB):
                c0 = cost[k, ib, jv]
                if c0 >= _INF:
                    continue
                s, v, ap = Ss[k, ib, jv], Vs[k, ib, jv], As[k, ib, jv]
                for ia in range(NA):
                    a = accels[ia]
                    if v <= 0.0 and a < 0.0:
                        continue  # at rest: braking = holding (a = 0)
                    c = 0.0
                    ok = True
                    ss, vv = s, v
                    stopped = False
                    for q in range(n_sub):
                        ss, vv = _step(ss, vv, a, h)
                        if vv <= 0.0 and a < 0.0:
                            stopped = True
                        ti = k * n_sub + q + 1
                        si = int(ss / ds_g + 0.5)
                        if si >= S:
                            si = S - 1
                        p = pen[ti, si]
                        if p > 0.0:
                            if hard:
                                ok = False
                                break
                            c += w_block * (0.1 + p) ** 2 * h
                        if ramp > 0.0:  # noqa: SIM108 - explicit branches in the numba kernel
                            dvr = vv - min(vref[si], v0 + ramp * ti * h)
                        else:
                            dvr = vv - vref[si]
                        c += h * w_v * dvr * dvr
                        if vv > vlim[si]:
                            c += h * w_over * (vv - vlim[si]) ** 2
                        g = ga[ti, si]
                        vob = vo[ti, si]
                        dmin = d_stop + t_head * min(vv, vob)
                        if g < dmin:
                            c += h * w_follow * (dmin - g) ** 2
                        if vv > vob and g < 999.0:
                            areq = min((vv * vv - vob * vob) / (2 * max(g - dmin, 0.1)), 20.0)
                            if areq > b_follow:
                                c += h * w_decel * (areq - b_follow) ** 2
                        g = gb[ti, si]
                        if g < d_lead:
                            c += h * w_lead * (d_lead - g) ** 2
                    if not ok:
                        continue
                    aa = abs(a)
                    c += dt * w_a * a * a
                    if aa > a_comf:
                        c += dt * w_ax * (aa - a_comf) ** 2
                    if -a > b_max:
                        c += dt * w_emerg * (-a - b_max) ** 2
                    j = (a - ap) / dt
                    aj = abs(j)
                    c += dt * w_j * j * j
                    if aj > j_comf:
                        c += dt * w_jx * (aj - j_comf) ** 2
                    a_end = 0.0 if stopped else a
                    nb = min(int(ss / ds_bin), NSB - 1)
                    nv = 0 if vv <= 0.0 else min(1 + int(vv / dv), NVB - 1)
                    tot = c0 + c
                    if tot < cost[k + 1, nb, nv]:
                        cost[k + 1, nb, nv] = tot
                        Ss[k + 1, nb, nv] = ss
                        Vs[k + 1, nb, nv] = vv
                        As[k + 1, nb, nv] = a_end
                        par[k + 1, nb, nv] = ib * NVB + jv
                        act[k + 1, nb, nv] = ia
    # terminal cost and best final state
    best, bi, bj = _INF, -1, -1
    tl = K * n_sub
    for ib in range(NSB):
        for jv in range(NVB):
            c0 = cost[K, ib, jv]
            if c0 >= _INF:
                continue
            ss, vv = Ss[K, ib, jv], Vs[K, ib, jv]
            si = min(int(ss / ds_g + 0.5), S - 1)
            vob = min(vo[tl, si], vv)
            need = (vv * vv - vob * vob) / (2 * b_max) + d_stop - ga[tl, si]
            if need > 0:
                c0 += w_term * need * need
            if c0 < best:
                best, bi, bj = c0, ib, jv
    acts = np.full(K, -1, np.int64)
    if bi < 0:
        return acts, best
    for k in range(K, 0, -1):
        acts[k - 1] = act[k, bi, bj]
        pidx = par[k, bi, bj]
        bi, bj = pidx // NVB, pidx % NVB
    return acts, best


def _warmup():
    """Call each numba kernel once on tiny inputs so JIT compilation happens at construction."""
    S, T, A, M, n = 8, 5, 1, 1, 5
    ego_c = np.zeros((S, n, 2))
    ego_bc = np.zeros((S, 2))
    ag_c = np.ones((A, M, T, n, 2))
    ag_r = np.ones((A, M, T))
    ag_bc = np.ones((A, M, T, 2))
    pen, clr, lo, hi = _st_field(
        ego_c,
        1.0,
        ego_bc,
        3.0,
        ag_c,
        ag_r,
        ag_bc,
        np.ones(A),
        np.ones((A, M), np.bool_),
        np.ones(A, np.bool_),
        np.full(A, 0.3),
        5.0,
    )
    ga, gb, vo = _gaps(pen > 0, 0.25, 0.125, 2)
    W = np.ones(19)
    _dp(
        pen,
        ga,
        gb,
        vo,
        np.ones(S),
        np.ones(S),
        0.25,
        1.0,
        0.0,
        np.array([-1.0, 0.0, 1.0]),
        0.25,
        2,
        2,
        2.0,
        0.5,
        4,
        4,
        W,
        True,
        -1.0,
    )
    _dp(
        pen,
        ga,
        gb,
        vo,
        np.ones(S),
        np.ones(S),
        0.25,
        1.0,
        0.0,
        np.array([-1.0, 0.0, 1.0]),
        0.25,
        2,
        2,
        2.0,
        0.5,
        4,
        4,
        W,
        True,
        2.0,
    )


# ----------------------------------------------------------------------------- smoothing


def _jerk_matrices(N, h):
    """Return s, v, a at steps 1..N as linear maps (N, N) of N piecewise-constant jerks (zero initial state)."""
    Ms, Mv, Ma = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):  # unit jerk on interval i
        s = v = a = 0.0
        for k in range(i, N):
            jj = 1.0 if k == i else 0.0
            s, v, a = s + v * h + 0.5 * a * h * h + jj * h**3 / 6, v + a * h + 0.5 * jj * h * h, a + jj * h
            Ms[k, i], Mv[k, i], Ma[k, i] = s, v, a
    return Ms, Mv, Ma


# ----------------------------------------------------------------------------- planner


class STPlanner(TrajPlanner):
    """Trajectory planner "st": speed profile s(t) along the fixed path by DP + smoothing.

    The path of the PathResult is kept as it is (extended straight to the reach of the horizon); the
    planner builds the s-t obstacle field of the predicted agents along it (blocked where the
    circle-model clearance is below `margin`), searches the cheapest collision-free speed profile with a
    hybrid DP over (t, s, v) (costs: speed tracking of min(cruise, curve limit), acceleration, jerk,
    hard braking, following gaps, see STParams), and smooths it with a jerk least-squares fit inside the
    chosen corridor. Without a collision-free profile it picks among fallback profiles (soft DP,
    constant-acceleration stops / hold / full acceleration) by clearance; on an unexpected error it
    brakes along the path at b_max. The path is never left, so road limits are the path source's job.
    Details in the module docstring.

    Example:
        Use it as the second stage of a composite (`frame` is a PerceptionFrame):

        ```python
        from cplan.planners import get_planner

        planner = get_planner("astar+st", **{"traj.margin": 0.5})
        out = planner.plan(frame)  # out.traj (6, 2); out.info["traj_info"]["mode"]
        ```
    """

    name = "st"
    Params = STParams

    def __init__(self, **overrides):
        """Resolve the params, precompute the time grids, action set and smoothing matrices, compile the kernels.

        Args:
            **overrides: STParams field overrides.

        Raises:
            ValueError: If an override is not an STParams field.
        """
        super().__init__(**overrides)
        p = self.p
        self.n_sub = max(1, int(round(p.dt_dp / p.dt_field)))
        self.dt_f = p.dt_dp / self.n_sub
        self.K = int(round(p.t_plan / p.dt_dp))
        self.Tf = self.K * self.n_sub + 1
        self.t_f = np.arange(self.Tf) * self.dt_f
        self.accels = np.arange(-p.b_emergency, p.a_max + 1e-9, p.da)
        if not np.any(np.isclose(self.accels, 0.0)):
            self.accels = np.sort(np.r_[self.accels, 0.0])
        self.Ms, self.Mv, self.Ma = _jerk_matrices(self.Tf - 1, self.dt_f)
        self.W = np.array(
            [
                p.w_v,
                p.w_over,
                p.w_a,
                p.w_ax,
                p.a_comf,
                p.w_j,
                p.w_jx,
                p.j_comf,
                p.w_emerg,
                p.b_max,
                p.w_follow,
                p.d_stop,
                p.t_headway,
                p.w_lead,
                p.d_lead,
                p.w_block,
                p.w_term,
                p.b_follow,
                p.w_decel,
            ]
        )
        _warmup()

    # ------------------------------------------------------------------ path
    def _prepare_path(self, path, v0, cruise):
        """Resampled, extended path: points (S, 2), arclength (S,), heading (S,), |curvature| (S,)."""
        p = self.p
        path = np.asarray(path, float)
        if path.ndim != 2 or len(path) < 2 or not np.all(np.isfinite(path)):
            path = np.array([[0.0, 0.0], [0.0, 1.0]])
        T = p.t_plan
        reach = max(v0, cruise) * T + 0.5 * p.a_max * T**2 + ego_vehicle().length + 5.0
        path = extend_path(path, reach)  # drops duplicates; extends along the last ~2 m
        if len(path) < 2:
            path = np.array([[0.0, 0.0], [0.0, 1.0]])
            path = extend_path(path, reach)
        pts, s = resample(path, p.ds_grid)
        pts, s = pts[s <= reach + 1e-9], s[s <= reach + 1e-9]
        d = np.gradient(pts, axis=0)
        yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        w = max(1, int(round(p.kappa_window / p.ds_grid)))
        if len(s) > 2 * w + 1:
            dyaw = (yaw[2 * w :] - yaw[: -2 * w]) / (s[2 * w :] - s[: -2 * w])
            kappa = np.abs(np.r_[np.full(w, dyaw[0]), dyaw, np.full(w, dyaw[-1])])
        else:
            kappa = np.abs(np.gradient(yaw, s)) if len(s) > 2 else np.zeros(len(s))
        return pts, s, yaw, kappa

    # ------------------------------------------------------------------ obstacles
    def _field(self, frame, pts, yaw):
        """Build the s-t obstacle field on the path (module docstring step 2).

        Returns blocked depth, clearance, per-agent blocked s range (lo, hi), the frame indices of the
        checked agents and an info dict.
        """
        p = self.p
        a = frame.agents
        S = len(pts)
        info = {}
        n_agents = len(a)
        if n_agents:
            ego_rear = ego_vehicle().centre_offset - ego_vehicle().length / 2
            ext_y = 0.5 * (a.size[:, 0] * np.abs(np.sin(a.yaw)) + a.size[:, 1] * np.abs(np.cos(a.yaw)))
            behind = (a.xy[:, 1] + ext_y < ego_rear) & (np.abs(a.xy[:, 0]) < p.rear_halfwidth)
            keep_mask = ~behind
        else:
            behind = np.zeros(0, bool)
            keep_mask = np.ones(0, bool)
        cc = CollisionChecker(
            frame,
            CollisionParams(
                score_thresh=p.score_thresh, modes=p.modes, min_mode_prob=p.min_mode_prob, n_circles=p.n_circles
            ),
            keep=keep_mask,
        )
        idx = np.flatnonzero((a.scores >= p.score_thresh) & keep_mask) if n_agents else np.zeros(0, int)
        info["n_behind_ignored"] = int(behind.sum())
        ec, er = ego_circles(pts, yaw, p.n_circles)  # (S, n, 2), scalar
        er = float(np.asarray(er).reshape(-1)[0])
        dvec = np.stack([np.cos(yaw), np.sin(yaw)], -1)
        veh = ego_vehicle()
        ebc = pts + veh.centre_offset * dvec
        n_c = p.n_circles
        # bounding radius of the circle cover around the box centre (used to skip far modes):
        # farthest circle centre + its radius = (1/2 - 1/(2n)) l + r (larger than half the diagonal)
        eR = (0.5 - 0.5 / n_c) * veh.length + er
        A = len(cc.xy0)
        cap = 10.0
        if A:
            pos, ayaw = cc.agent_state(self.t_f)  # (A, M, Tf, 2)
            ac, ar = circles(pos, ayaw, cc.size[:, 0, None, None], cc.size[:, 1, None, None], p.n_circles)
            ar = np.broadcast_to(ar, pos.shape[:3]).astype(float).copy()
            aR = (0.5 - 0.5 / n_c) * cc.size[:, 0] + np.sqrt(
                (cc.size[:, 0] / (2 * n_c)) ** 2 + (cc.size[:, 1] / 2) ** 2
            )
            mode_ok = np.ascontiguousarray(cc.mode_mask)
            # clearance to each agent now, at s = 0 (all modes share the t = 0 position)
            d0 = (
                np.linalg.norm(ec[0][None, :, None, :] - ac[:, 0, 0][:, None, :, :], axis=-1).min((1, 2))
                - er
                - ar[:, 0, 0]
            )
            # Agents already within the margin (or overlapping the circle cover, which reaches ~0.6 m
            # past each box end) at t = 0 are kept with their own margin d0 - close_slack: the ego may
            # hold its current gap but not close it further (dropping them instead would let the plan drive
            # through a car that is already very close).
            close = d0 < p.margin
            active = np.ones(A, bool)
            margin_a = np.where(close, d0 - p.close_slack, p.margin)
            info["n_overlap_start"] = int((d0 < 0).sum())
            info["n_close_start"] = int(close.sum())
            pen, clr, lo, hi = _st_field(
                np.ascontiguousarray(ec),
                er,
                np.ascontiguousarray(ebc),
                eR,
                np.ascontiguousarray(ac),
                ar,
                np.ascontiguousarray(pos),
                aR,
                mode_ok,
                active,
                margin_a,
                cap,
            )
        else:
            pen = np.full((self.Tf, S), -cap)
            clr = np.full((self.Tf, S), cap)
            lo = hi = np.zeros((0, self.Tf), np.int64)
        info["n_agents_checked"] = int(A)
        if p.use_occupancy:
            fp = footprint_points(pts, yaw)  # (S, P, 2)
            occ = frame.occupancy
            hits = np.stack([OCC_GRID.lookup(occ[k], fp).any(-1) for k in range(occ.shape[0])])  # (5, S)
            if hits[0, 0]:
                info["occupancy"] = "disabled: hits the ego at t=0"
            else:
                for ti, t in enumerate(self.t_f):
                    if t > p.occ_t_max + 1e-9:
                        break
                    k = min(int(round(t / DT)), occ.shape[0] - 1)
                    pen[ti] = np.where(hits[k], np.maximum(pen[ti], 1e-3), pen[ti])
                info["occupancy"] = "on"
        return pen, clr, lo, hi, idx, info

    # ------------------------------------------------------------------ profiles
    def _rollout(self, acts, v0):
        """s, v, a at the field times for DP action indices `acts` (one per stage) from speed v0."""
        s, v = 0.0, v0
        S, V, A = [0.0], [v0], []
        h = self.dt_f
        for ia in acts:
            a = self.accels[ia]
            for _ in range(self.n_sub):
                aa = 0.0 if v <= 0 and a < 0 else a  # at rest: braking = holding
                if aa < 0 and v + aa * h < 0:
                    s, v = s + 0.5 * v * v / (-aa), 0.0
                    A.append(aa)
                else:
                    s, v = s + v * h + 0.5 * aa * h * h, v + aa * h
                    A.append(aa)
                S.append(s)
                V.append(v)
        return np.array(S), np.array(V), np.array(A)

    def _corridor(self, s_prof, pen):
        """Return the free s-interval (lo, hi) around the profile s_prof at every field time.

        +-inf if unbounded; both infinite where the profile itself is in a blocked cell.
        """
        p = self.p
        S = pen.shape[1]
        lo = np.zeros(len(s_prof))
        hi = np.zeros(len(s_prof))
        for t, s in enumerate(s_prof):
            i = min(int(s / p.ds_grid + 0.5), S - 1)
            row = pen[t] > 0
            if row[i]:
                lo[t], hi[t] = -np.inf, np.inf  # fallback profile: no corridor
                continue
            j = i
            while j > 0 and not row[j - 1]:
                j -= 1
            m = i
            while m < S - 1 and not row[m + 1]:
                m += 1
            lo[t] = -np.inf if j == 0 else j * p.ds_grid
            hi[t] = np.inf if m == S - 1 else m * p.ds_grid
        return lo, hi

    def _smooth(self, s_dp, v0, a0, lo, hi, a_lo):
        """Smooth the DP profile by least squares over piecewise-constant jerks.

        Active-set penalties enforce the corridor, v >= 0 and the acceleration bounds. Returns s, v, a at
        field times 1..N (the caller validates the result).
        """
        p = self.p
        h = self.dt_f
        N = len(s_dp) - 1
        t = np.arange(1, N + 1) * h
        s_free, v_free, a_free = v0 * t + 0.5 * a0 * t**2, v0 + a0 * t, np.full(N, a0)
        Ms, Mv, Ma = self.Ms, self.Mv, self.Ma
        v_dp = np.diff(s_dp) / h  # mean speed per interval, at its midpoint
        Mv_mid = 0.5 * (Mv + np.vstack([np.zeros((1, N)), Mv[:-1]]))
        v_free_mid = 0.5 * (v_free + np.r_[v0, v_free[:-1]])
        rows = [
            np.sqrt(p.w_s_track) * Ms,
            np.sqrt(p.w_v_track) * Mv_mid,
            np.sqrt(p.w_j_smooth * h) * np.eye(N),
            np.sqrt(p.w_a_smooth * h) * Ma,
        ]
        rhs = [
            np.sqrt(p.w_s_track) * (s_dp[1:] - s_free),
            np.sqrt(p.w_v_track) * (v_dp - v_free_mid),
            np.zeros(N),
            -np.sqrt(p.w_a_smooth * h) * a_free,
        ]
        Hb = sum(r.T @ r for r in rows)
        gb = sum(r.T @ b for r, b in zip(rows, rhs))
        tol = 1e-3
        act_rows = {}
        wc = 1e4
        for _ in range(15):
            H, g = Hb.copy(), gb.copy()
            for _key, (row, b) in act_rows.items():
                H += wc * np.outer(row, row)
                g += wc * row * b
            j = np.linalg.solve(H, g)
            s = s_free + Ms @ j
            v = v_free + Mv @ j
            a = a_free + Ma @ j
            new = False
            for k in range(N):
                for key, val, bound, row, b in (
                    (("slo", k), s[k], lo[k + 1], Ms[k], lo[k + 1] - s_free[k] + 0.05),
                    (("shi", k), -s[k], -hi[k + 1], Ms[k], hi[k + 1] - s_free[k] - 0.05),
                    (("v", k), v[k], 0.0, Mv[k], -v_free[k]),
                    (("alo", k), a[k], a_lo, Ma[k], a_lo - a_free[k]),
                    (("ahi", k), -a[k], -p.a_max, Ma[k], p.a_max - a_free[k]),
                ):
                    if np.isfinite(bound) and val < bound - tol and key not in act_rows:
                        act_rows[key] = (row, b)
                        new = True
            if not new:
                break
        return s, v, a

    def _check(self, s, pen):
        """Blocked depth pen at the profile s (one value per field time); > 0 = inside a blocked cell."""
        idx = np.minimum((s / self.p.ds_grid + 0.5).astype(int), pen.shape[1] - 1)
        return pen[np.arange(len(s)), idx]

    # ------------------------------------------------------------------ main
    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Plan the speed profile along `ref.path` and sample it at the output times.

        Args:
            frame: Perception frame (agents, occupancy, ego speed and acceleration from the CAN bus).
            ref: Path from the path source; `ref.path` is a (P, 2) float array of (x, y) in metres,
                starting at the ego. A non-finite or degenerate path is replaced by straight ahead (+y).

        Returns:
            PlanOutput with `traj` (N_STEPS, 2) float array of (x, y) in metres at t = 0.5 ... 3 s along
            the path (straight ahead if even the braking fallback cannot use it), and `info` as listed in
            the module docstring.

        Raises:
            ConfigurationError: If `cruise` is unknown, or "speed_limit" without a speed limit in the
                frame. Any other error gives a b_max braking profile (info mode "exception_brake").
        """
        t_start = time.perf_counter()
        p = self.p
        v0 = float(frame.ego_speed) if np.isfinite(frame.ego_speed) else 0.0
        v0 = max(v0, 0.0)
        a0 = float(frame.ego_accel) if np.isfinite(frame.ego_accel) else 0.0
        a0 = float(np.clip(a0, -p.b_max, p.a_max))
        pts = None
        info = {}
        try:
            if p.cruise == "speed_limit":
                cruise = max(min(frame_speed_limit(frame), p.v_max), 0.0)
            elif p.cruise in ("current", "v_max"):
                cruise = p.v_max if p.cruise == "v_max" else min(p.v_max, max(v0, p.v_des_min))
            else:
                raise ConfigurationError(f"st: unknown cruise {p.cruise!r}")
            pts, s_grid, yaw, kappa = self._prepare_path(ref.path, v0, cruise)
            v_curve = np.sqrt(p.a_lat_max / np.maximum(kappa, 1e-6))
            vlim = v_curve  # hard-ish curve limit (w_over); v_max only via vref
            vref = np.minimum(cruise, v_curve)
            pen, clr, alo, ahi, idx, finfo = self._field(frame, pts, yaw)
            info.update(finfo)
            blocked = pen > 0
            ga, gb, vo = _gaps(blocked, p.ds_grid, self.dt_f, max(1, int(round(0.25 / self.dt_f))))
            S = len(s_grid)
            v_top = max(v0, cruise) + p.a_max * p.t_plan
            NSB = int(s_grid[-1] / p.ds_bin) + 2
            NVB = int(v_top / p.dv_bin) + 3
            args = (
                pen,
                ga,
                gb,
                vo,
                vref,
                vlim,
                p.ds_grid,
                v0,
                a0,
                self.accels,
                p.dt_dp,
                self.n_sub,
                self.K,
                p.ds_bin,
                p.dv_bin,
                NSB,
                NVB,
                self.W,
            )
            ramp = p.a_comf if p.vref_ramp else -1.0
            acts, cost = _dp(*args, True, ramp)
            mode = "dp"
            if acts[0] < 0:
                # hybrid DP keeps one continuous state per bin, which can be a dead end while another
                # state of the same bin is not: retry once with bins of half the size
                args_f = args[:13] + (p.ds_bin / 2, p.dv_bin / 2, 2 * NSB, 2 * NVB, self.W)
                acts, cost = _dp(*args_f, True, ramp)
                mode = "dp_fine"
            if acts[0] < 0:
                # no collision-free profile: candidates = DP with blocked cells as a cost (least /
                # shallowest overlap) and constant-acceleration profiles (emergency stop, comfortable
                # stop, hold speed, full throttle). The soft DP is kept if it only cuts into the margin
                # (clearance >= 0); otherwise the candidate with the largest minimum clearance; if all
                # overlap an agent, the emergency stop (least impact speed)
                info["reason"] = "no collision-free s(t) in the s-t graph"
                cands = {}
                acts_soft, cost = _dp(*args, False, ramp)
                if acts_soft[0] >= 0:
                    cands["fallback_min_overlap"] = acts_soft
                for nm, acc in (
                    ("fallback_emergency_stop", -p.b_emergency),
                    ("fallback_comfort_stop", -p.b_max),
                    ("fallback_hold_speed", 0.0),
                    ("fallback_full_accel", p.a_max),
                ):
                    cands[nm] = np.full(self.K, int(np.argmin(np.abs(self.accels - acc))))
                best = None
                for nm, ac in cands.items():
                    s_c = self._rollout(ac, v0)[0]
                    ci = np.minimum((s_c / p.ds_grid + 0.5).astype(int), len(s_grid) - 1)
                    mc = float(clr[np.arange(self.Tf), ci].min())
                    info[f"clr_{nm[9:]}"] = round(mc, 3)
                    if best is None or mc > best[0] + 0.05 or (nm == "fallback_min_overlap" and mc >= 0):
                        best = (mc, nm, ac)
                    if best[1] == "fallback_min_overlap" and best[0] >= 0:
                        break
                if best[0] < 0:  # every candidate overlaps an agent: brake hardest (least impact speed)
                    best = (None, "fallback_emergency_stop", cands["fallback_emergency_stop"])
                _, mode, acts = best
            s_dp, v_dp, a_dp = self._rollout(acts, v0)
            s_out, v_out, a_out = s_dp, v_dp, np.r_[a0, a_dp]
            smoothed = False
            if p.smooth and mode in ("dp", "dp_fine"):
                lo, hi = self._corridor(s_dp, pen)
                a_lo = min(-p.b_max, float(a_dp.min()))
                s1, v1, a1 = self._smooth(s_dp, v0, a0, lo, hi, a_lo)
                s1 = np.maximum.accumulate(np.maximum(np.r_[0.0, s1], 0.0))
                ok = (
                    np.all(v1 > -0.05)
                    and np.all(a1 <= p.a_max + 0.05)
                    and np.all(a1 >= a_lo - 0.05)
                    and np.all(np.abs(s1 - s_dp) < 2.0)
                )
                if ok:
                    ok = bool(np.all(self._check(s1, pen) <= 0))
                if ok:
                    s_out, v_out, a_out = s1, np.r_[v0, np.maximum(v1, 0)], np.r_[a0, a1]
                    smoothed = True
            # waypoints at t = .5 ... 3 s
            tq = np.arange(1, N_STEPS + 1) * DT
            sq = np.interp(tq, self.t_f, s_out)
            traj = np.stack([np.interp(sq, s_grid, pts[:, 0]), np.interp(sq, s_grid, pts[:, 1])], -1)
            if p.export_xy4:
                tq8 = np.arange(1, 9) * DT
                sq8 = np.interp(tq8, self.t_f, s_out)
                beyond = tq8 > self.t_f[-1]  # t_plan < 4 s: constant final speed
                sq8[beyond] = s_out[-1] + float(v_out[-1]) * (tq8[beyond] - self.t_f[-1])
                info["xy_out8"] = np.stack([np.interp(sq8, s_grid, pts[:, 0]), np.interp(sq8, s_grid, pts[:, 1])], -1)
            # diagnostics
            n3 = int(round(3.0 / self.dt_f)) + 1
            si = np.minimum((s_out / p.ds_grid + 0.5).astype(int), S - 1)
            clr_prof = clr[np.arange(self.Tf), si]
            jerk = np.diff(a_out) / self.dt_f
            dec = {}
            for k, fi in enumerate(idx):
                ts = np.flatnonzero(alo[k] >= 0)
                if len(ts) == 0:
                    continue
                below = si[ts] < alo[k, ts]
                above = si[ts] > ahi[k, ts]
                if below.all():
                    d = "follow" if ts[0] == 0 or alo[k, 0] >= 0 else "yield"
                elif above.all():
                    d = "go_first"
                else:
                    d = "overlap" if mode.startswith("fallback") else "mixed"
                dec[int(fi)] = d
            stopped = bool(v_out[-1] < 0.1) or bool(np.any(v_out[1:n3] < 0.1) and v0 > 0.1)
            info.update(
                mode=mode,
                smoothed=smoothed,
                cost=float(cost),
                decisions=dec,
                stop=stopped,
                v0=v0,
                a0=a0,
                cruise=cruise,
                v3=float(v_out[n3 - 1]),
                s3=float(s_out[n3 - 1]),
                min_clearance_3s=float(clr_prof[:n3].min()),
                min_clearance=float(clr_prof.min()),
                max_abs_a_3s=float(np.abs(a_out[1:n3]).max()),
                max_abs_j_3s=float(np.abs(jerk[: n3 - 1]).max()),
                max_a_lat_3s=float((v_out[:n3] ** 2 * kappa[si[:n3]]).max()),
                n_blocked_cells=int(blocked.sum()),
            )
        except ConfigurationError:  # misconfiguration (speed_limit cruise without a speed limit): fail loudly
            raise
        except Exception as e:  # never crash: brake along the path at b_max
            info.update(mode="exception_brake", reason=f"{type(e).__name__}: {e}")
            tq = np.arange(1, N_STEPS + 1) * DT
            tst = v0 / p.b_max
            tt = np.minimum(tq, tst)
            sq = v0 * tt - 0.5 * p.b_max * tt**2
            try:
                if pts is None:
                    pts, s_grid = resample(np.asarray(ref.path, float), 0.25)
                    if len(s_grid) < 2 or s_grid[-1] < sq.max():
                        raise ValueError("short path")
                traj = np.stack([np.interp(sq, s_grid, pts[:, 0]), np.interp(sq, s_grid, pts[:, 1])], -1)
                if not np.all(np.isfinite(traj)):
                    raise ValueError("non-finite")
            except Exception:
                traj = np.stack([np.zeros_like(sq), sq], -1)
        info["ms"] = 1000 * (time.perf_counter() - t_start)
        return PlanOutput(traj, info)
