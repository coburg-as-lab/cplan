"""Dynamic Window Approach (DWA; Fox, Burgard & Thrun 1997): stand-alone planner and trajectory planner.

Provides the stand-alone planner `"dwa"` ([`DWAPlanner`][cplan.planners.dwa.DWAPlanner], own goal from the command and
the drivable mask) and the trajectory planner `"dwa"` of the composites ([`DWATraj`][cplan.planners.dwa.DWATraj],
follows the reference path of a path source, e.g. `"astar+dwa"`). Both share the window, rollouts, admissibility test
and output stage (`_DWACore`).

Search in velocity space (v, omega):

1. Dynamic window V_d: targets reachable within one control cycle (`window_time`, default 0.5 s, the
   replanning period) from the current CAN-bus speed and yaw rate under the acceleration limits,
   intersected with the vehicle limits V_s (0 <= v <= v_max, |omega| <= kappa_max * v,
   |v * omega| <= a_lat_max).
2. Each candidate is simulated as a unicycle for `sim_horizon` s (>= the 3 s output): speed and yaw
   rate ramp from the current state to the target at the limit rates (so the target is reached within
   the cycle), then are held, i.e. the classic constant-(v, omega) arc.
3. Admissible velocities V_a: the car must be able to stop before the first predicted conflict on its
   arc, v <= sqrt(2 * dist(v, omega) * b_max). A conflict is circle clearance to UniAD's tracked agents
   (all classes incl. pedestrians, barriers, cones; top forecast mode; cplan.collision) below
   `min_clearance`, or a footprint hit on predicted vehicle occupancy (t <= 2 s).
4. Objective, every term in [0, 1]:

    ```text
    G = w_heading * heading + w_dist * dist + w_velocity * velocity + w_road * road
    heading  = 1 - |angle(final yaw, direction from the final position to the goal)| / pi
    dist     = 0.5 * min(d_free, d_cap) / d_cap + 0.5 * min(clearance, clear_cap) / clear_cap
               (Fox et al.'s distance to the first obstacle on the arc, plus the closest approach)
    velocity = v / v_max
    road     = share of the ego footprint on UniAD's drivable mask (not part of the original DWA)
    ```

    Weights 2 : 0.2 : 0.2 for heading : dist : velocity are Fox et al.'s. DWATraj adds
    `+ w_path * path`, `path = 1 - min(mean |d|, path_cap) / path_cap` with d the lateral offset of the
    candidate's positions (check times, 0 ... sim_horizon) from the reference path. Defaults
    w_path = 0.5 (a quarter of w_heading: the whole term is worth at most 45 deg of final-heading error, a
    0.5 m mean offset ~6 deg), path_cap = 3.5 m (one lane): the heading term alone aims at a single point
    and cuts corners of a winding path; this term keeps the arc near the path in between. Not tuned
    (w_path = 0 gives the pure goal-point DWA). Candidates off the road are filtered by `offroad_mode`.
    The admissible candidate with the largest G is executed.

Output: the chosen candidate at 0.5 ... 3 s. If its arc has a predicted conflict (it is admissible, so it
can still stop), the output slows down along that arc as a DWA re-run every cycle would: lower cruise
speeds first, then stopping points before the conflict (s-t style, b_max planned, b_emergency allowed).
If no candidate is admissible: the same slow-down stage on the arc closest to the current motion
(emergency braking allowed; `info["fallback"] = "no_admissible"`). Any runtime exception or non-finite
plan: brake straight ahead at b_max (`info["out_mode"] = "fallback_brake"`). `info["out_mode"]` is
"arc", "cap", "stop", "no_safe_profile" or "fallback_brake". ConfigurationError (invalid options, or the
nuPlan-only speed-limit mode on a frame without a speed limit) is raised.

Goals:

- DWATraj: the point of the external reference path (compose.PathResult; Frenet frame via
  lattice.reference_frenet: extended straight, kinks smoothed) at arclength s_ego + L,
  L = clip(v0 * t_look, L_min, L_max) along the path (optionally further, see `goal_beyond` and
  `goal_mode`). This is DWA in its usual role of a local planner following a global path.
- DWAPlanner (no global path available, only the command and the drivable mask): rays are cast from
  the ego over a fan of bearings (+ = left = -x). A bearing is usable if the ray is on the drivable mask
  from `ray_r0` to the lookahead L = clip(v0 * t_look, L_min, L_max) (share >= `ray_drivable_min`) and
  its end point is drivable. The goal is the end point of the usable bearing closest to the command's
  preferred bearing (straight 0, left +turn_bearing, right -turn_bearing); none usable at L -> retry at
  L / 2 -> straight ahead.

Vehicle (cplan.vehicle.ego_vehicle()): footprint circles / points, the reach margin (ego length), the
rear-bumper test and the box-centre bounding circle use the active vehicle; kappa_max defaults to 1 / the
vehicle's turn_radius (nuPlan Pacifica 6.05 m) and to 0.19 1/m (Renault Zoe ~5.3 m) if the vehicle gives
none (nuScenes). v_des_mode="speed_limit" (nuPlan only): v_max of the window and of the velocity term =
min(lane speed limit frame.extra["speed_limit"], v_max) (default "v_max": the fixed v_max, nuScenes).

Obstacle preprocessing: tracks below `score_thresh`; tracks that cannot come within reach of the ego
during the horizon (speed-up only); tracks directly behind the ego (following traffic, their job to stop);
boxes already overlapping the ego at t = 0 (spurious; `drop_overlapping`) are dropped. Boxes with
width > length (barriers) are re-expressed with the long side as length (same rectangle) so the circle
model covers them along their long axis.

Conventions: the planning frame of cplan.interface (ego at the origin, x right, y forward, yaw in rad from
+x, so the ego heading is pi/2); metres, seconds. Output: N_STEPS = 6 waypoints at t = DT ... N_STEPS * DT
(0.5 ... 3 s).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from ..collision import CollisionChecker, CollisionParams, circles, ego_circles, footprint_points
from ..compose import PathResult, TrajPlanner
from ..interface import DT, HORIZON, MAP_GRID, N_STEPS, Agents, PerceptionFrame, PlanOutput
from ..vehicle import ego_vehicle
from .base import ConfigurationError, Params, Planner, frame_speed_limit
from .lattice import RefPathParams, reference_frenet

YAW0 = np.pi / 2  # straight ahead in the dump frame (x right, y forward)
# 1/m, min turning radius ~5.3 m (Renault Zoe) when neither params nor vehicle give one
KAPPA_MAX_NOMINAL = 0.19


@dataclass
class DWACoreParams(Params):
    """Parameters shared by both DWA entry points: window, rollouts, objective, obstacles, output stage.

    The defaults are the nuScenes configuration; options marked "nuPlan" are off by default.

    Attributes:
        window_time: Length of the dynamic window in s (one control cycle).
        v_max: Speed limit of the window and normaliser of the velocity term, m/s (default 50 km/h).
        v_des_mode: "v_max" (fixed v_max, nuScenes) or "speed_limit" (nuPlan only: min(lane speed limit
            frame.extra["speed_limit"], v_max) per frame; raises ConfigurationError without a speed limit).
        a_max: Comfortable acceleration, m/s^2.
        b_max: Comfortable braking, m/s^2 (window, admissibility, planned stops, brake fallback).
        b_emergency: Braking allowed when slowing down for a predicted conflict, m/s^2.
        yaw_acc_max: Yaw acceleration limit, rad/s^2.
        lat_jerk_max: Comfort limit, m/s^3; the yaw acceleration is also <= lat_jerk_max / v.
        a_lat_max: Lateral acceleration limit, m/s^2 (|v * omega| <= a_lat_max).
        kappa_max: Curvature limit, 1/m (|omega| <= kappa_max * v). None: 1 / the active vehicle's
            turn_radius, else KAPPA_MAX_NOMINAL (0.19 1/m).
        n_v: Number of speed samples in the window (the current speed is added).
        n_omega: Number of yaw-rate samples in the window (the current yaw rate is added).
        sim_horizon: Rollout horizon in s (the rollouts cover at least the 3 s output horizon).
        sim_dt: Rollout integration step, s.
        check_every: Collision checks every `check_every` rollout steps (and at the last step).
        w_heading: Weight of the heading-to-goal term.
        w_dist: Weight of the distance term (free arc length and closest approach).
        w_velocity: Weight of the velocity term.
        w_road: Weight of the drivable-footprint term (also scales the "stuck" penalty of `offroad_stuck_v`).
        velocity_norm: "v_max" (velocity term v / v_max, nuScenes) or "window" (v / the window's highest
            speed, so the term spans [0, 1] over the candidate set as in Fox et al.).
        d_cap: Arc distance to the first conflict is normalised by this, m (free arc -> 1).
        clear_cap: Minimum clearance is normalised by this, m.
        off_road_hard: "fraction" mode: drop candidates whose off-drivable footprint share exceeds this at any
            check time (if any admissible candidate remains).
        offroad_mode: "fraction" (nuScenes; `off_road_hard`) or "corners" (nuPlan): all 4 footprint
            corners at least `offroad_margin` inside the road (or no deeper outside it than now + 5 cm),
            else corners at least inside the road (tier 2), else see `offroad_fallback`.
        offroad_margin: "corners" mode: required margin of the footprint corners inside the road, m.
        offroad_stuck_v: "corners" mode, m/s; 0 = off. > 0: the tier-2 set is also used when every
            margin-keeping candidate is slower than this but a tier-2 candidate is not; its objective is
            then lowered by w_road x the margin shortfall / offroad_margin.
        offroad_check_t: "corners" mode, s; 0 = test every check time. > 0: the corner test only at check
            times <= this.
        offroad_check_stop: With offroad_check_t > 0: test each candidate up to max(offroad_check_t,
            v / b_max), its stopping time.
        offroad_fallback: "corners" mode when no candidate keeps the corners inside the road: "any" (every
            admissible candidate ranked by G) or "least" (least corner violation in 5 cm bins first, then G).
        min_clearance: Circle clearance below this counts as a conflict, m.
        use_occupancy: Also count footprint hits on predicted vehicle occupancy (t <= 2 s) as conflicts.
        drop_overlapping: Drop agents whose circle cover overlaps the ego's at t = 0 (True, nuScenes:
            spurious tracks); False keeps them (nuPlan, where real overlaps are removed by the adapter).
        score_thresh: Track score threshold.
        n_circles: Circles per box in the collision model.
        rear_halfwidth: Agents fully behind the ego's rear bumper with |x| below this (m) are ignored.
        stop_margin: Output stage: stop this far before a conflict, m.
        n_caps: Output stage: number of lower cruise speeds tried.
        stopped_ok: Output stage: if True, conflicts at output times where the profile stands (< 0.1 m/s)
            do not count; False counts every conflict.
        n_stops: Output stage: number of stopping points tried.
        export_xy4: Also export the positions at 0.5 ... 4 s of the chosen output as info["xy_out8"]
            ((8, 2) array, planning frame; for 4 s consumers such as NAVSIM-style scoring).
        export_extend: With export_xy4 and sim_horizon < 4 s: roll the chosen arc out to 4 s for the export
            only (selection and the 3 s waypoints unchanged).
        t_look: Goal look-ahead time, s: L = clip(v0 * t_look, L_min, L_max).
        L_min: Minimum goal look-ahead, m.
        L_max: Maximum goal look-ahead, m (keeps the goal inside the BEV map).
        goal_beyond: DWATraj only, m; 0 = off. > 0: L is at least the fastest candidate's reach (window top
            speed x horizon) + goal_beyond, not capped by L_max.
    """

    # dynamic window / vehicle limits (V_d, V_s)
    window_time: float = 0.5  # s, one control cycle (the dumps are replanned at 2 Hz)
    v_max: float = 13.9  # m/s, urban limit 50 km/h (no speed limits in UniAD's outputs)
    # "v_max": fixed v_max (nuScenes); "speed_limit" (nuPlan only): min(lane speed limit
    # frame.extra["speed_limit"], v_max) per frame
    v_des_mode: str = "v_max"
    a_max: float = 2.0  # m/s^2, comfortable acceleration
    b_max: float = 4.0  # m/s^2, comfortable braking (window and admissibility)
    b_emergency: float = 8.0  # m/s^2, only when slowing down for a predicted conflict
    yaw_acc_max: float = 1.0  # rad/s^2, yaw acceleration limit
    lat_jerk_max: float = 2.0  # m/s^3, comfort: yaw acceleration also <= lat_jerk_max / v
    a_lat_max: float = 2.0  # m/s^2, |v * omega| <= a_lat_max
    # 1/m; None: 1 / the active vehicle's turn_radius, else KAPPA_MAX_NOMINAL (Renault Zoe ~5.3 m)
    kappa_max: float | None = None
    n_v: int = 7  # samples of v in the window (plus the current speed)
    n_omega: int = 21  # samples of omega in the window (plus the current yaw rate)
    # simulation
    sim_horizon: float = 3.0  # s, >= output horizon
    sim_dt: float = 0.1  # s, integration step
    check_every: int = 2  # collision checks every check_every * sim_dt
    # objective G (Fox et al. 1997 weights for the three classic terms)
    w_heading: float = 2.0  # heading to the goal
    w_dist: float = 0.2  # distance to the first conflict / closest approach
    w_velocity: float = 0.2  # forward speed
    w_road: float = 1.0  # footprint on drivable area
    # velocity term v / v_max ("v_max", nuScenes) or v / the window's highest speed ("window": each term in
    # [0, 1] over the candidate set, as Fox et al. normalise; from standstill the window holds
    # v <= a_max * window_time, so v / v_max is worth <= 0.014 and any turn ahead keeps a car-like DWA
    # standing still)
    velocity_norm: str = "v_max"
    d_cap: float = 20.0  # m, arc distance to a conflict normalised by this (free arc -> 1)
    clear_cap: float = 2.0  # m, min clearance normalised by this
    off_road_hard: float = 0.5  # drop candidates with a larger off-drivable footprint share (if any remain)
    # "fraction" (nuScenes): off_road_hard above; "corners" (nuPlan, as the lattice's "corners"): all 4
    # footprint corners >= offroad_margin inside the road (or no deeper than now + 5 cm), else corners at
    # least inside the road, else any admissible candidate (see offroad_fallback)
    offroad_mode: str = "fraction"
    offroad_margin: float = 0.3  # m, corners mode (nuPlan's drivable_area_compliance fails at 0.3 m outside)
    # m/s, corners mode; 0 = off. > 0: the tier-2 set (corners inside the road) is also used when every
    # margin-keeping candidate is slower than this but a tier-2 candidate is not. Standing / creeping arcs
    # always keep the margin, so the plain tier-2 rule (no candidate keeps it) never fires and the ego can
    # crawl along an edge it is close to. The tier-2 objective is lowered by w_road x the margin shortfall
    # / offroad_margin (the deepest corner, m)
    offroad_stuck_v: float = 0.0
    # s, corners mode; 0 = every check time up to sim_horizon. > 0: the corner test (all tiers) only at
    # check times <= this. A constant (v, omega) arc held for 3 s leaves a curving road the sooner the
    # faster it is, so the 3 s test keeps only slow arcs in turns; the arc is re-chosen every cycle anyway
    offroad_check_t: float = 0.0
    # with offroad_check_t > 0: per candidate up to max(offroad_check_t, v / b_max), its stopping time (the
    # road edge treated like V_a's obstacles: no departure before the car could stop); a fixed short
    # horizon lets a fast ego leave the road
    offroad_check_stop: bool = False
    # corners mode, no candidate keeps the corners inside the road: "any" = every admissible candidate
    # ranked by G alone (an ego starting close to the edge may steer off the road); "least" = the least
    # corner violation first (5 cm bins), then G
    offroad_fallback: str = "any"
    # obstacles
    min_clearance: float = 0.3  # m, circle clearance below this is a conflict (speed.py uses the same)
    use_occupancy: bool = True  # predicted vehicle occupancy (0-2 s) also counts as conflict
    # True (nuScenes): drop agents whose circle cover overlaps the ego's at t = 0 (spurious tracks).
    # False (nuPlan): keep them. The 5-circle covers reach ~0.74 m beyond the bumpers, so queued /
    # adjacent vehicles 0-1.5 m away were dropped and the ego crept into them; real overlaps are removed
    # by the nuPlan adapter (ignore_collided)
    drop_overlapping: bool = True
    score_thresh: float = 0.3  # track score threshold (CollisionParams default)
    n_circles: int = 5  # circles per box (3 over-covers the ego by 0.22 m, 5 by 0.09 m)
    rear_halfwidth: float = 2.0  # m, ignore agents directly behind the ego (|x| < this, behind its rear)
    stop_margin: float = 1.0  # m, stop this far before a conflict
    n_caps: int = 6  # output stage: lower cruise speeds tried
    # output stage: False = every conflict of a profile counts; True = conflicts at output times where the
    # profile stands (< 0.1 m/s) do not count (an agent driving into a standing ego is not the ego's fault;
    # nuPlan does not count it). With constant-velocity forecasts crossing pedestrians / vehicles walk
    # through a waiting ego, so every stop profile "collides" and no_safe_profile (largest min clearance)
    # may keep full speed
    stopped_ok: bool = False
    n_stops: int = 8  # output stage: stopping points tried
    # 4 s consumers (NAVSIM-style scoring): also export the positions at 0.5 ... 4 s of the chosen output (arc or
    # slowed profile, same selection) as info["xy_out8"] (cplan frame)
    export_xy4: bool = False
    # with export_xy4 and sim_horizon < 4 s: the chosen arc's own rollout (same ramp-then-hold unicycle) is
    # simulated to 4 s for the export only (selection and the 3 s waypoints unchanged); without it an arc
    # has no export and a slowed profile is cut off at the 3 s arc length
    export_extend: bool = False
    # goal look-ahead
    t_look: float = 4.0  # s, lookahead L = clip(v0 * t_look, L_min, L_max), beyond the 3 s horizon
    L_min: float = 10.0  # m
    L_max: float = 40.0  # m, stays inside the +-51.2 m map
    # m, DWATraj only; 0 = off. > 0: L >= the fastest candidate's reach (window top speed x sim_horizon) +
    # goal_beyond, not capped by L_max. With t_look 4 s vs the 3 s rollouts the end points of accelerating
    # candidates come within ~1 m of (or past) the goal, where the heading term (bearing from the end
    # point) collapses, and at high speed the L_max goal lies behind them: both penalise speeding up
    goal_beyond: float = 0.0


@dataclass
class DWAParams(DWACoreParams):
    """Parameters of the stand-alone DWA: DWACoreParams plus its ray-cast goal.

    Attributes:
        turn_bearing_deg: Preferred goal bearing for the left / right commands, deg (straight: 0).
        bearing_max_deg: Goal bearings are searched in +-this, deg.
        bearing_step_deg: Bearing spacing of the fan, deg.
        ray_r0: Rays are checked from this distance on, m (the ego's own cells may be off the mask).
        ray_step: Sample spacing along a ray, m.
        ray_drivable_min: Minimum drivable share of a usable ray (0 ... 1).
    """

    turn_bearing_deg: float = 45.0  # preferred goal bearing for left / right (chord of a 90 deg turn)
    bearing_max_deg: float = 90.0  # fan of goal bearings +-this
    bearing_step_deg: float = 3.0  # bearing spacing of the fan
    ray_r0: float = 3.0  # m, rays are checked from here (the ego's own cells may be off-mask)
    ray_step: float = 0.5  # m
    ray_drivable_min: float = 0.9  # drivable share of a usable ray


@dataclass
class DWATrajParams(RefPathParams, DWACoreParams):
    """Parameters of DWATraj: DWACoreParams, reference-path conditioning and the path-following term.

    The reference-path fields (`path_length`, `path_kappa_max`, `path_ds`, `path_sigmas`,
    `path_cusp_deg`, `path_cusp_min_len`) are those of cplan.planners.lattice.RefPathParams.

    Attributes:
        w_path: Weight of the path term (mean lateral offset from the reference); 0 gives the pure
            goal-point DWA.
        path_cap: Mean |d| is normalised by this, m (one lane).
        v_curve: If True, the window / velocity-term v_max is also capped by the curve speed of the
            reference ahead, min over s <= curve_ahead of sqrt(a_lat_max / |kappa(s)| + 2 curve_b s).
        curve_b: Braking envelope of `v_curve`, m/s^2.
        curve_ahead: Look-ahead of `v_curve` along the reference, m.
        goal_mode: Goal of the heading term: "ego" (the path point at s_ego + L, one goal for all
            candidates) or "end" (per candidate, the path point max(goal_end_ahead, goal_end_t x v0) m
            beyond the projection of its end point).
        goal_end_ahead: goal_mode "end": minimum goal distance beyond the end point's projection, m.
        goal_end_t: goal_mode "end": goal distance beyond the end point's projection per m/s of the
            current speed, s.
        path_eval: Where the path term samples the rollouts: "time" (at the check times) or "arclength"
            (at common arc lengths up to the farthest candidate's reach, each rollout continued along its
            final heading and curvature).
    """

    w_path: float = 0.5  # weight of the path term (mean lateral offset from the reference)
    path_cap: float = 3.5  # m, mean |d| normalised by this (one lane)
    # False = off. True: window / velocity-term v_max also <= the speed that keeps |v omega| <= a_lat_max
    # on the reference ahead, with a curve_b braking envelope: min over s of
    # sqrt(a_lat_max / |kappa(s)| + 2 curve_b s), s <= curve_ahead m. Without it the DWA aims at the speed
    # limit into curves that its a_lat_max-limited arcs cannot follow at that speed and drifts off the route
    v_curve: bool = False
    curve_b: float = 1.0  # m/s^2, v_curve braking envelope
    curve_ahead: float = 80.0  # m, v_curve look-ahead along the reference
    # heading-term goal: "ego" = the path point at s_ego + L (one goal for all candidates); "end" = per
    # candidate, the path point max(goal_end_ahead, goal_end_t x v0) m beyond the projection of its end
    # point (the "ego" goal is ~1 s beyond a constant-speed end point, but accelerating candidates end at /
    # past it: see goal_beyond)
    goal_mode: str = "ego"
    goal_end_ahead: float = 5.0  # m, goal_mode "end"
    goal_end_t: float = 1.0  # s, goal_mode "end"
    # path term sampled on the rollouts at the check times ("time") or at common arc lengths up to the
    # farthest candidate's reach, each rollout continued along its final heading and curvature
    # ("arclength"). Time sampling measures slow candidates over a shorter piece of the path: a constant
    # arc leaves a curving path more the farther it goes, so in curves slower candidates score better
    path_eval: str = "time"


def _wrap(a):
    """Angle(s) wrapped to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _dist_to_polyline(line, tree, xy):
    """Return the unsigned distance of points (..., 2) to a densely sampled polyline (P, 2).

    Nearest vertex (KD-tree), then the two segments next to it (Frenet.to_sd is all-pairs, ~20x slower here).
    """
    q = np.asarray(xy, float).reshape(-1, 2)
    _, i = tree.query(q)
    best = np.full(len(q), np.inf)
    for j0 in (i - 1, i):
        j0 = np.clip(j0, 0, len(line) - 2)
        a, ab = line[j0], line[j0 + 1] - line[j0]
        t = np.clip(((q - a) * ab).sum(-1) / np.maximum((ab**2).sum(-1), 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(q - (a + t[:, None] * ab), axis=-1))
    return best.reshape(np.shape(xy)[:-1])


def _subset(a: Agents, keep) -> Agents:
    """Agents selected by a bool mask / index array `keep`."""
    return Agents(
        a.xy[keep],
        a.size[keep],
        a.yaw[keep],
        a.vel[keep],
        a.labels[keep],
        a.scores[keep],
        a.forecasts[keep],
        a.mode_probs[keep],
    )


class _DWACore:
    """Dynamic window search shared by DWAPlanner and DWATraj (self.p: a DWACoreParams subclass).

    _run(frame, goal_fn, path_fn=None): goal_fn(frame, v0) -> (goal xy (2,), info dict);
    path_fn(xy (K, C, 2)) -> (K,) extra objective term in [0, 1] (weighted by p.w_path) or None.
    """

    def _safe_run(self, frame, goal_fn, path_fn=None, v_cap=None, goal_end_fn=None):
        """Validate options, apply the per-frame limits (speed limit, v_cap, kappa_max) and run _run.

        Any runtime error or non-finite plan -> brake straight ahead (_fallback); ConfigurationError for
        invalid options or a missing speed limit is raised.
        """
        p = self.p
        if p.v_des_mode not in ("v_max", "speed_limit"):
            raise ConfigurationError(f"dwa: unknown v_des_mode {p.v_des_mode!r}")
        if p.offroad_mode not in ("fraction", "corners"):
            raise ConfigurationError(f"dwa: unknown offroad_mode {p.offroad_mode!r}")
        if p.velocity_norm not in ("v_max", "window"):
            raise ConfigurationError(f"dwa: unknown velocity_norm {p.velocity_norm!r}")
        if p.offroad_fallback not in ("any", "least") or (
            p.offroad_fallback == "least" and p.offroad_mode != "corners"
        ):
            raise ConfigurationError(
                f'dwa: offroad_fallback {p.offroad_fallback!r} ("least" needs offroad_mode corners)'
            )
        if getattr(p, "goal_mode", "ego") not in ("ego", "end"):
            raise ConfigurationError(f"dwa: unknown goal_mode {p.goal_mode!r}")
        if getattr(p, "path_eval", "time") not in ("time", "arclength"):
            raise ConfigurationError(f"dwa: unknown path_eval {p.path_eval!r}")
        # per-frame effective limits (the core reads self.p; restored below)
        # frame_speed_limit raises ConfigurationError on frames without a speed limit (nuScenes)
        v_max = max(min(frame_speed_limit(frame), p.v_max), 0.1) if p.v_des_mode == "speed_limit" else p.v_max
        if v_cap is not None:  # DWATraj v_curve
            v_max = max(min(v_max, float(v_cap)), 0.1)
        r_turn = ego_vehicle().turn_radius
        kappa = (
            float(p.kappa_max)
            if p.kappa_max is not None
            else (1.0 / r_turn if r_turn is not None else KAPPA_MAX_NOMINAL)
        )
        self.p = replace(p, v_max=v_max, kappa_max=kappa)
        try:
            out = self._run(frame, goal_fn, path_fn, goal_end_fn)
            if out.traj.shape == (N_STEPS, 2) and np.all(np.isfinite(out.traj)):
                return out
            return self._fallback(frame, "non_finite")
        except Exception as e:  # never crash: brake straight ahead
            return self._fallback(frame, f"{type(e).__name__}: {e}")
        finally:
            self.p = p

    def _fallback(self, frame, reason):
        """Brake straight ahead at b_max."""
        b = self.p.b_max
        v0 = max(float(np.nan_to_num(frame.ego_speed)), 0.0)
        t = DT * np.arange(1, N_STEPS + 1)
        ts = np.minimum(t, v0 / b)
        y = v0 * ts - 0.5 * b * ts**2
        return PlanOutput(np.stack([np.zeros_like(y), y], 1), dict(fallback=reason, out_mode="fallback_brake"))

    def _run(self, frame, goal_fn, path_fn=None, goal_end_fn=None):
        """One DWA search (module docstring steps 1-4 and the output stage); returns a PlanOutput."""
        p = self.p
        v0 = float(np.clip(np.nan_to_num(frame.ego_speed), 0.0, 40.0))
        w0 = float(np.nan_to_num(frame.ego_yaw_rate))
        lim0 = float(self._omega_lim(max(v0, 0.5)))
        w0 = float(np.clip(w0, -lim0, lim0))
        info = dict(v0=v0, w0=w0, command=int(frame.command))

        obs, n_overlap = self._obstacles(frame, v0)
        cc = CollisionChecker(obs, CollisionParams(score_thresh=p.score_thresh, modes="top", n_circles=p.n_circles))
        info.update(n_obstacles=len(obs.agents), n_overlap_ignored=n_overlap)

        goal, ginfo = goal_fn(frame, v0)
        info.update(ginfo, goal=np.round(goal, 2).tolist())

        vc, wc = self._window(v0, w0)
        t, xy, yaw, v, s = self._simulate(v0, w0, vc, wc)
        K = len(vc)

        # dist(v, omega): arc length to the first conflict (inf if none) and the closest approach
        ci = np.arange(p.check_every - 1, len(t), p.check_every)
        if ci[-1] != len(t) - 1:
            ci = np.r_[ci, len(t) - 1]
        clr, bad = self._conflicts(self._near(obs, cc, xy[:, ci], yaw[:, ci], t[ci]), xy[:, ci], yaw[:, ci], t[ci])
        first = np.where(bad.any(1), bad.argmax(1), -1)
        s_prev = np.concatenate([np.zeros((K, 1)), s[:, ci]], 1)  # arc length at the last clear check
        d_free = np.where(first >= 0, s_prev[np.arange(K), np.maximum(first, 0)], np.inf)
        admissible = vc <= np.sqrt(2.0 * p.b_max * d_free) + 1e-9  # V_a

        pts = footprint_points(xy[:, ci], yaw[:, ci])
        off = 1.0 - MAP_GRID.lookup(frame.drivable, pts, outside=False).mean(-1)  # (K, C)
        g_pen = None
        if p.offroad_mode == "fraction":
            valid = admissible & (off.max(1) <= p.off_road_hard)
        elif p.offroad_mode == "corners":
            dist0 = float(cc.drivable_distance(np.zeros((1, 2)), np.array([np.pi / 2]))[0])
            dist_c = cc.drivable_distance(xy[:, ci], yaw[:, ci])  # (K, C) m, min over the 4 corners
            if p.offroad_check_t > 0 and p.offroad_check_stop:
                t_k = np.maximum(p.offroad_check_t, vc / max(p.b_max, 1e-6))  # (K,) stopping time
                dist_c = np.where(t[ci][None, :] <= t_k[:, None] + 1e-9, dist_c, 1e3)
            elif p.offroad_check_t > 0:
                dist_c = dist_c[:, t[ci] <= p.offroad_check_t + 1e-9]
            viol_ok = max(0.0, p.offroad_margin - dist0) + 0.05
            valid = admissible & (np.maximum(0.0, p.offroad_margin - dist_c) <= viol_ok).all(1)
            tier2 = admissible & (dist_c >= min(0.0, dist0 - 0.05)).all(1)
            if admissible.any() and not valid.any():  # tier 2: corners inside the road
                valid = tier2
                info["road_tier2"] = bool(valid.any())
            elif (
                p.offroad_stuck_v > 0
                and valid.any()
                and vc[valid].max() < p.offroad_stuck_v - 1e-9
                and (tier2 & (vc >= p.offroad_stuck_v - 1e-9)).any()
            ):
                # only standing / creeping arcs keep the margin: tier 2, with the margin shortfall as a
                # penalty in G
                valid = tier2
                g_pen = (
                    p.w_road
                    * np.maximum(0.0, (p.offroad_margin - viol_ok) - dist_c).max(1)
                    / max(p.offroad_margin, 1e-6)
                )
                info["road_tier2"] = "stuck"
            info["drv_dist0"] = round(dist0, 2)
        else:
            raise ConfigurationError(f"dwa: unknown offroad_mode {p.offroad_mode!r}")  # checked in _safe_run
        if admissible.any() and not valid.any():
            valid = admissible.copy()
            info["road_filter_dropped"] = True
            if p.offroad_mode == "corners" and p.offroad_fallback == "least":
                dmin = np.round(dist_c.min(1) / 0.05)  # 5 cm bins
                valid = admissible & (dmin >= dmin[admissible].max())
        info.update(n_candidates=K, n_admissible=int(admissible.sum()), n_valid=int(valid.sum()))

        if not valid.any():
            # nothing can stop in time: slow down as hard as allowed on the arc closest to the current motion
            k = int(np.argmin(np.abs(vc - v0) + 10.0 * np.abs(wc - w0)))
            traj, oinfo = self._slow_along(
                cc, xy[k], yaw[k], s[k], v0, vc[k], 0.0, self._export_arc(t, v0, w0, vc[k], wc[k])
            )
            info.update(oinfo, fallback="no_admissible", v_c=float(vc[k]), w_c=float(wc[k]))
            return PlanOutput(traj, info)

        # objective G, terms in [0, 1]
        goals = goal[None] if goal_end_fn is None else goal_end_fn(xy[:, -1], v0)  # (1 | K, 2)
        dg = goals - xy[:, -1]
        to_goal = np.where(
            np.linalg.norm(dg, axis=1) < 1.0, np.arctan2(goals[:, 1], goals[:, 0]), np.arctan2(dg[:, 1], dg[:, 0])
        )
        heading = 1.0 - np.abs(_wrap(to_goal - yaw[:, -1])) / np.pi
        dist = (
            0.5 * np.minimum(d_free, p.d_cap) / p.d_cap
            + 0.5 * np.clip(np.nan_to_num(clr.min(1), posinf=p.clear_cap), 0.0, p.clear_cap) / p.clear_cap
        )
        velocity = vc / max(float(vc.max()), 1e-6) if p.velocity_norm == "window" else vc / p.v_max
        road = 1.0 - off.mean(1)
        G = p.w_heading * heading + p.w_dist * dist + p.w_velocity * velocity + p.w_road * road
        if path_fn is not None:
            path_eval = getattr(p, "path_eval", "time")
            if path_eval == "time":  # noqa: SIM108 - if/else keeps the "arclength" branch readable
                path = path_fn(xy[:, ci])
            else:  # "arclength"
                path = path_fn(self._at_arclength(xy, yaw, s, len(ci)))
            G = G + p.w_path * path
        if g_pen is not None:
            G = G - g_pen
        G = np.where(valid, G, -np.inf)
        k = int(np.argmax(G))
        info.update(
            v_c=float(vc[k]),
            w_c=float(wc[k]),
            G=float(G[k]),
            heading=float(heading[k]),
            dist=float(dist[k]),
            road=float(road[k]),
            d_free=float(min(d_free[k], 1e9)),
        )
        if path_fn is not None:
            info["path"] = float(path[k])

        if np.isfinite(d_free[k]):
            traj, oinfo = self._slow_along(
                cc, xy[k], yaw[k], s[k], v0, vc[k], d_free[k], self._export_arc(t, v0, w0, vc[k], wc[k])
            )
            info.update(oinfo)
        else:
            tq = DT * np.arange(1, N_STEPS + 1)
            traj = np.stack([np.interp(tq, np.r_[0.0, t], np.r_[0.0, xy[k, :, j]]) for j in range(2)], 1)
            info["out_mode"] = "arc"
            if p.export_xy4 and t[-1] >= 4.0 - 1e-6:
                tq8 = DT * np.arange(1, 9)
                info["xy_out8"] = np.stack(
                    [np.interp(tq8, np.r_[0.0, t], np.r_[0.0, xy[k, :, j]]) for j in range(2)], 1
                )
            else:
                ext = self._export_arc(t, v0, w0, vc[k], wc[k])
                if ext is not None:
                    info["xy_out8"] = np.vstack(
                        [traj, [[np.interp(tt, ext[0], ext[1][:, j]) for j in range(2)] for tt in (3.5, 4.0)]]
                    )
        return PlanOutput(traj, info)

    def _export_arc(self, t, v0, w0, vc, wc):
        """Roll candidate (vc, wc) out to 4 s for export_extend: (t, xy, s) with the start prepended.

        None if the option is off or the rollouts already reach 4 s.
        """
        p = self.p
        if not (p.export_xy4 and p.export_extend) or t[-1] >= 4.0 - 1e-6:
            return None
        t4, xy4, _, _, s4 = self._simulate(v0, w0, np.array([vc]), np.array([wc]), horizon=4.0)
        return np.r_[0.0, t4], np.vstack([np.zeros((1, 2)), xy4[0]]), np.r_[0.0, s4[0]]

    # ------------------------------------------------------------------ obstacles
    def _obstacles(self, frame, v0=None):
        """Frame whose agents are the obstacles DWA plans against (see module docstring)."""
        p, a = self.p, frame.agents
        if len(a) == 0:
            return frame, 0
        v0 = p.v_max if v0 is None else v0
        # same rectangle with the long side as `length`, so the circles run along it
        sw = a.size[:, 1] > a.size[:, 0]
        a = replace(a, size=np.where(sw[:, None], a.size[:, ::-1], a.size), yaw=np.where(sw, a.yaw + np.pi / 2, a.yaw))
        keep = a.scores >= p.score_thresh
        # only agents that can come within reach of the ego during the horizon (speed-up)
        T = max(p.sim_horizon, HORIZON)
        veh = ego_vehicle()
        reach = (v0 + p.a_max * p.window_time) * T + 0.5 * a.size.max(1) + veh.length + 5.0
        fc = a.forecasts[:, :, : int(np.ceil(T / DT))]
        path = np.concatenate([np.broadcast_to(a.xy[:, None, None], (len(a), fc.shape[1], 1, 2)), fc], 2)
        keep &= np.linalg.norm(path, axis=-1).min(axis=(1, 2)) < reach
        # following traffic directly behind the ego
        ego_rear = veh.centre_offset - veh.length / 2
        extent_y = 0.5 * (a.size[:, 0] * np.abs(np.sin(a.yaw)) + a.size[:, 1] * np.abs(np.cos(a.yaw)))
        keep &= ~((a.xy[:, 1] + extent_y < ego_rear) & (np.abs(a.xy[:, 0]) < p.rear_halfwidth))
        # boxes already overlapping the ego now
        ec, er = ego_circles(np.zeros((1, 2)), np.array([YAW0]), p.n_circles)  # (1, n, 2)
        ac, ar = circles(a.xy, a.yaw, a.size[:, 0], a.size[:, 1], p.n_circles)  # (N, n, 2), (N,)
        gap = np.linalg.norm(ac[:, :, None] - ec[0][None, None], axis=-1).min((1, 2)) - ar - er[0]
        overlap = keep & (gap < 0) if p.drop_overlapping else np.zeros(len(a), bool)
        return replace(frame, agents=_subset(a, keep & ~overlap)), int(overlap.sum())

    def _near(self, obs, cc, xy, yaw, t):
        """Restrict the checker to agents that come near any candidate (speed-up only).

        Keeps agents whose bounding circle comes within clear_cap of some candidate's bounding circle at the
        same time (exact for the capped clearance).
        """
        A = len(cc.xy0)
        if A == 0:
            return cc
        pos, _ = cc.agent_state(t)  # (A, M, T, 2)
        veh = ego_vehicle()
        ec = xy + veh.centre_offset * np.stack([np.cos(yaw), np.sin(yaw)], -1)  # ego box centres (K, T, 2)
        r_ego = 0.5 * np.hypot(veh.length, veh.width)
        r_ag = 0.5 * np.hypot(cc.size[:, 0], cc.size[:, 1])  # (A,)
        d = np.linalg.norm(ec[:, None, None] - pos[None], axis=-1).min(axis=(0, 2, 3))  # (A,)
        near = d - r_ego - r_ag < max(self.p.clear_cap, self.p.min_clearance) + 0.5
        if near.all():
            return cc
        a = obs.agents
        idx = np.flatnonzero(a.scores >= self.p.score_thresh)[near]
        sub = replace(obs, agents=_subset(a, np.isin(np.arange(len(a)), idx)))
        return CollisionChecker(sub, cc.p)

    # ------------------------------------------------------------------ window and rollouts
    def _yaw_acc(self, v):
        """Yaw acceleration limit (rad/s^2) at speed v."""
        return np.minimum(self.p.yaw_acc_max, self.p.lat_jerk_max / np.maximum(v, 1e-3))

    def _omega_lim(self, v):
        """Yaw rate limit (rad/s) at speed v: curvature and lateral acceleration limits."""
        v = np.asarray(v, float)
        return np.minimum(self.p.kappa_max * v, self.p.a_lat_max / np.maximum(v, 1e-3))

    def _window(self, v0, w0):
        """(v, omega) samples of V_d intersected with V_s; the current yaw rate (clipped) is always kept."""
        p = self.p
        tw = p.window_time
        v_lo, v_hi = max(0.0, v0 - p.b_max * tw), min(p.v_max, v0 + p.a_max * tw)
        v_hi = max(v_hi, v_lo)
        vs = np.unique(np.r_[np.linspace(v_lo, v_hi, p.n_v), np.clip(v0, v_lo, v_hi)])
        dw = float(self._yaw_acc(v0)) * tw
        ws = np.unique(np.r_[np.linspace(w0 - dw, w0 + dw, p.n_omega), w0])
        V, W = [a.ravel() for a in np.meshgrid(vs, ws, indexing="ij")]
        feas = np.abs(W) <= self._omega_lim(V) + 1e-9
        lim_v = self._omega_lim(vs)
        Vc = np.r_[V[feas], vs]
        Wc = np.r_[W[feas], np.clip(w0, -lim_v, lim_v)]
        cand = np.unique(np.round(np.stack([Vc, Wc], 1), 6), axis=0)
        return cand[:, 0], cand[:, 1]

    def _simulate(self, v0, w0, vc, wc, horizon=0.0):
        """Simulate ramp-then-hold unicycle rollouts from (0, 0) heading +y.

        Returns times (S,), xy (K, S, 2), yaw (K, S), v (K, S), arc length s (K, S).
        """
        p = self.p
        S = int(np.ceil(max(p.sim_horizon, HORIZON, horizon) / p.sim_dt - 1e-9))
        t = p.sim_dt * np.arange(1, S + 1)
        tm = t - 0.5 * p.sim_dt  # midpoints
        v = v0 + np.clip((vc - v0)[:, None], -p.b_max * tm, p.a_max * tm)  # (K, S)
        # same yaw-acceleration limit as the window (at v0), so every target is reached within window_time
        rate = np.broadcast_to(np.asarray(self._yaw_acc(v0), float), np.shape(vc))[:, None]
        w = w0 + np.clip((wc - w0)[:, None], -rate * tm, rate * tm)
        lim = self._omega_lim(v)
        w = np.clip(w, -lim, lim)
        yaw = YAW0 + np.cumsum(w * p.sim_dt, axis=1)
        yaw_mid = yaw - 0.5 * w * p.sim_dt
        xy = np.cumsum(v[..., None] * p.sim_dt * np.stack([np.cos(yaw_mid), np.sin(yaw_mid)], -1), axis=1)
        s = np.cumsum(v * p.sim_dt, axis=1)
        return t, xy, yaw, v, s

    @staticmethod
    def _at_arclength(xy, yaw, s, n):
        """Rollout positions (K, n, 2) at the common arc lengths L/n ... L, L = the farthest rollout's length.

        Beyond its own end a rollout continues along its final heading with its final curvature (straight
        when it ends standing).
        """
        K = len(xy)
        L = max(float(s[:, -1].max()), 1e-3)
        sj = L * np.arange(1, n + 1) / n
        out = np.empty((K, n, 2))
        ds = s[:, -1] - s[:, -2]
        kap = np.where(ds > 1e-3, (yaw[:, -1] - yaw[:, -2]) / np.maximum(ds, 1e-3), 0.0)
        for k in range(K):
            s0 = np.r_[0.0, s[k]]
            inside = sj <= s0[-1]
            if inside.any():
                # s is non-decreasing (standing steps repeat); np.interp takes the first of equal values
                out[k, inside, 0] = np.interp(sj[inside], s0, np.r_[0.0, xy[k, :, 0]])
                out[k, inside, 1] = np.interp(sj[inside], s0, np.r_[0.0, xy[k, :, 1]])
            e = sj[~inside] - s0[-1]
            if len(e):
                y0, c = yaw[k, -1], kap[k]
                if abs(c) < 1e-6:
                    dx, dy = e * np.cos(y0), e * np.sin(y0)
                else:
                    dx, dy = (np.sin(y0 + c * e) - np.sin(y0)) / c, -(np.cos(y0 + c * e) - np.cos(y0)) / c
                out[k, ~inside, 0] = xy[k, -1, 0] + dx
                out[k, ~inside, 1] = xy[k, -1, 1] + dy
        return out

    def _conflicts(self, cc, xy, yaw, t):
        """Clearance (K, T) and conflict mask (K, T) at times t."""
        clr = cc.clearance(xy, t=t, yaw=yaw)
        bad = clr < self.p.min_clearance
        if self.p.use_occupancy:
            early = t <= 2.0 + 1e-9
            if early.any():
                bad[:, early] |= cc.occupancy_hits(xy[:, early], t=t[early], yaw=yaw[:, early])
        return clr, bad

    def _slow_along(self, cc, path_xy, path_yaw, path_s, v0, v_c, d_free, ext=None):
        """Slow down along a conflicting arc: lower cruise caps, then stopping points before the conflict.

        The first conflict-free profile wins; if none, the one with the largest clearance.
        """
        p = self.p
        dt = 0.05
        n = int(round((max(HORIZON, 4.0) if p.export_xy4 else HORIZON) / dt))  # longer only for the export
        caps = np.linspace(v_c, 0.0, p.n_caps + 1)[:-1]
        stops = np.linspace(max(d_free - p.stop_margin, 0.0), 0.0, p.n_stops)
        cap = np.r_[caps, np.full(len(stops), v_c)]
        stop = np.r_[np.full(len(caps), np.inf), stops]
        v = np.full(len(cap), v0)
        s = np.zeros(len(cap))
        S = np.zeros((len(cap), n))
        V = np.zeros((len(cap), n))
        for j in range(n):
            v_cap = np.maximum(np.minimum(v + p.a_max * dt, cap), v - p.b_max * dt)
            v_stop = np.sqrt(2 * p.b_max * np.maximum(stop - s, 0.0))
            v_new = np.maximum(np.minimum(v_cap, np.maximum(v_stop, v - p.b_emergency * dt)), 0.0)
            s = s + 0.5 * (v + v_new) * dt
            v = v_new
            S[:, j] = s
            V[:, j] = v
        j_out = np.round(DT * np.arange(1, N_STEPS + 1) / dt).astype(int) - 1
        s_out = S[:, j_out]
        s0 = np.r_[0.0, path_s]
        s_q = np.minimum(s_out, s0[-1])
        trajs = np.stack(
            [np.interp(s_q, s0, np.r_[0.0, path_xy[:, 0]]), np.interp(s_q, s0, np.r_[0.0, path_xy[:, 1]])], -1
        )  # (P, 6, 2)
        yaws = np.interp(s_q, s0, np.r_[YAW0, path_yaw])
        clr, bad = self._conflicts(cc, trajs, yaws, DT * np.arange(1, N_STEPS + 1))
        if p.stopped_ok:
            standing = V[:, j_out] < 0.1
            bad = bad & ~standing
            clr = np.where(standing, np.inf, clr)
        safe = ~bad.any(1)
        if safe.any():
            i = int(np.flatnonzero(safe)[0])
            mode = "cap" if np.isinf(stop[i]) else "stop"
        else:
            # largest clearance; ties (e.g. occupancy everywhere) -> the one that travels least
            cmin = np.round(np.minimum(np.nan_to_num(clr.min(1), posinf=1e3), p.clear_cap), 1)
            i = int(np.lexsort((s_q[:, -1], -cmin))[0])
            mode = "no_safe_profile"
        oinfo = dict(
            out_mode=mode,
            out_cap=float(cap[i]),
            out_stop=float(min(stop[i], 1e9)),
            out_min_clear=float(min(clr[i].min(), 1e9)),
        )
        if p.export_xy4:
            j8 = np.round(DT * np.arange(1, 9) / dt).astype(int) - 1
            s8 = np.minimum(S[i, j8], s0[-1])
            oinfo["xy_out8"] = np.stack(
                [np.interp(s8, s0, np.r_[0.0, path_xy[:, 0]]), np.interp(s8, s0, np.r_[0.0, path_xy[:, 1]])], -1
            )
            # export_extend: positions beyond the 3 s arc length along the same arc's 4 s rollout
            if ext is not None:
                s8 = np.minimum(S[i, j8], ext[2][-1])
                oinfo["xy_out8"] = np.stack([np.interp(s8, ext[2], ext[1][:, j]) for j in range(2)], -1)
                oinfo["xy_out8"][:N_STEPS] = trajs[i]
        return trajs[i], oinfo


class DWAPlanner(_DWACore, Planner):
    """Stand-alone DWA (registry name "dwa") with its own ray-cast goal from the command and drivable mask.

    Samples (v, omega) in the dynamic window, rolls each candidate out as a unicycle, keeps the admissible
    ones (can stop before the first predicted conflict with b_max) and executes the one maximising
    w_heading * heading + w_dist * dist + w_velocity * velocity + w_road * road; conflicts ahead are handled
    by slowing down along the chosen arc (see the module docstring). Main params: DWAParams (window_time,
    v_max, a_max, b_max, n_v, n_omega, the w_* weights, min_clearance, offroad_mode, t_look, the ray fan).

    Example:
        `frame` is a PerceptionFrame:

        ```python
        from cplan.planners import get_planner

        planner = get_planner("dwa", v_max=10.0)
        out = planner.plan(frame)  # out.traj: (6, 2) waypoints at t = 0.5 ... 3 s
        ```
    """

    name = "dwa"
    Params = DWAParams

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan one frame with DWA towards the ray-cast goal.

        Args:
            frame: Perception input in the planning frame.

        Returns:
            PlanOutput with (6, 2) waypoints at t = 0.5 ... 3 s and diagnostics in `info` (goal, chosen
            (v_c, w_c), objective terms, out_mode, fallback reason if any).

        Raises:
            ConfigurationError: Invalid string options, or v_des_mode "speed_limit" on a frame without
                frame.extra["speed_limit"]. Runtime failures do not raise; they brake straight ahead.
        """
        return self._safe_run(frame, self._goal)

    def _goal(self, frame, v0):
        """Ray-cast goal (module docstring "Stand-alone goal"): (xy (2,), info)."""
        p = self.p
        L = float(np.clip(v0 * p.t_look, p.L_min, p.L_max))
        pref = {0: -1.0, 1: 1.0}.get(int(frame.command), 0.0) * np.deg2rad(p.turn_bearing_deg)
        bmax = np.deg2rad(p.bearing_max_deg)
        bear = np.arange(-bmax, bmax + 1e-9, np.deg2rad(p.bearing_step_deg))
        dirs = np.stack([-np.sin(bear), np.cos(bear)], -1)  # bearing + = left = -x
        for LL in (L, 0.5 * L):
            r = np.arange(p.ray_r0, LL + 1e-9, p.ray_step)
            pts = r[None, :, None] * dirs[:, None, :]  # (B, R, 2)
            drv = MAP_GRID.lookup(frame.drivable, pts, outside=False)
            ok = (drv.mean(1) >= p.ray_drivable_min) & drv[:, -1]
            if ok.any():
                i = np.flatnonzero(ok)[np.argmin(np.abs(bear[ok] - pref))]
                return LL * dirs[i], dict(
                    goal_bearing_deg=round(float(np.rad2deg(bear[i])), 1), goal_L=round(LL, 2), goal_mode="drivable"
                )
        return np.array([0.0, L]), dict(goal_bearing_deg=0.0, goal_L=round(L, 2), goal_mode="fallback_straight")


class DWATraj(_DWACore, TrajPlanner):
    """DWA as local planner following an external reference path (trajectory planner "dwa" of composites).

    The reference path is conditioned into a Frenet frame (lattice.reference_frenet: cusps cut, extended
    straight, kinks smoothed). Goal: the path point at arclength s_ego + L (L as in the stand-alone goal,
    measured along the path; see goal_mode / goal_beyond); objective + w_path * path term, optionally with a
    curve-speed cap (v_curve). Window, rollouts, admissibility and output stage are as in DWAPlanner (module
    docstring). A path with ref.ok=False is followed all the same (info["ref_ok"] = False). Main params:
    DWATrajParams (w_path, path_cap, goal_mode, path_eval, v_curve plus the DWACoreParams fields).
    """

    name = "dwa"
    Params = DWATrajParams

    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Plan one frame with DWA following `ref.path`.

        Args:
            frame: Perception input in the planning frame.
            ref: Reference path of the path source ((P, 2) float array of (x, y) in metres).

        Returns:
            PlanOutput with (6, 2) waypoints at t = 0.5 ... 3 s and diagnostics in `info` (as DWAPlanner
            plus the reference-conditioning info, d_ego, v_curve and ref_ok). If the Frenet frame cannot be
            built, a brake-straight-ahead fallback.

        Raises:
            ConfigurationError: Invalid string options, or v_des_mode "speed_limit" on a frame without
                frame.extra["speed_limit"].
        """
        try:
            F, cinfo = reference_frenet(ref.path, self.p)
            (s_ego,), (d_ego,) = F.to_sd(np.zeros((1, 2)))
            tree = cKDTree(F.xy)
        except Exception as e:  # never crash: brake straight ahead
            return self._fallback(frame, f"reference: {type(e).__name__}: {e}")
        p = self.p

        def goal_fn(frame, v0):
            L = float(np.clip(v0 * p.t_look, p.L_min, p.L_max))
            if p.goal_beyond > 0:  # beyond the fastest candidate's reach (self.p: per-frame v_max)
                pe = self.p
                reach = min(pe.v_max, v0 + pe.a_max * pe.window_time) * max(pe.sim_horizon, HORIZON)
                L = max(L, reach + p.goal_beyond)
            s_g = min(s_ego + L, F.length)
            return np.asarray(F.point(s_g), float).reshape(2), dict(goal_mode="path", goal_L=round(L, 2))

        def path_fn(xy):
            d = _dist_to_polyline(F.xy, tree, xy)
            return 1.0 - np.minimum(d.mean(-1), p.path_cap) / p.path_cap

        goal_end_fn = None
        if p.goal_mode == "end":

            def goal_end_fn(xy_end, v0):
                s_end, _ = F.to_sd(xy_end)
                ahead = max(p.goal_end_ahead, p.goal_end_t * v0)
                return np.asarray(F.point(np.minimum(np.asarray(s_end) + ahead, F.length)), float).reshape(-1, 2)

        v_cap = None
        if p.v_curve:
            try:
                sel = (F.s >= s_ego) & (F.s <= s_ego + p.curve_ahead)
                if sel.any():
                    ks = np.maximum(np.abs(F.kappa[sel]), 1e-6)
                    v_cap = float(np.sqrt(p.a_lat_max / ks + 2.0 * p.curve_b * (F.s[sel] - s_ego)).min())
            except Exception:  # never crash: no cap
                v_cap = None
        out = self._safe_run(frame, goal_fn, path_fn if p.w_path != 0 else None, v_cap=v_cap, goal_end_fn=goal_end_fn)
        out.info.update(cinfo, d_ego=round(float(d_ego), 3))
        if v_cap is not None:
            out.info["v_curve"] = round(v_cap, 2)
        if not getattr(ref, "ok", True):
            out.info["ref_ok"] = False
        return out
