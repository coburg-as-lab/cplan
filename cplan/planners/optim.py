"""Optimisation-based planner: describe a good trajectory as a cost, let a nonlinear solver find it.

Provides the stand-alone planner `"optim"` ([`OptimPlanner`][cplan.planners.optim.OptimPlanner], own reference path)
and the trajectory planner `"optim"` of the composites ([`OptimTraj`][cplan.planners.optim.OptimTraj], tracks the path
of a path source, e.g. `"astar+optim"`). The problem is a nonlinear program (NLP) built once per planner instance with
casadi and solved with IPOPT.

Conventions as everywhere in cplan (cplan.interface): planning frame x right, y forward, metres,
seconds, yaw in rad from +x (the ego starts at (0, 0) with yaw pi/2). Output: N_STEPS = 6 waypoints at
t = 0.5 ... 3 s (DT = 0.5 s).

Model: kinematic unicycle, states (x, y, yaw, v), controls (a, omega), discretised at `dt` (0.25 s,
finer than the 0.5 s output) over `nlp_horizon` (default 3 s = the 6-waypoint output), direct multiple
shooting (dynamics as equality constraints, as in MPC). Initial state from the CAN bus; the previous
acceleration and yaw rate (also CAN bus) enter the jerk / yaw-acceleration costs, so the plan continues
smoothly from the current motion.

Hard constraints: a in [a_min, a_max], |omega| <= omega_max, 0 <= v <= max(v_max, v0),
|omega| <= kappa_max * v (curvature), |v * omega| <= a_lat_max (lateral acceleration). Jerk is a soft
cost (a hard jerk bound together with v >= 0 can make stopping infeasible).

Cost (each term normalised by a comfort scale, summed over steps times dt):

```text
comfort   w_acc (a/a_comf)^2 + w_jerk (jerk/jerk_comf)^2 + w_yaw_acc (domega/dt / yaw_acc_comf)^2
          + w_alat (v omega / a_lat_comf)^2
progress  w_speed ((v - v_ref)/v_scale)^2, v_ref = nominal speed profile along the reference
lane      w_lat (e_lat / lat_scale)^2, e_lat = lateral offset from the reference path
drivable  w_drv * smooth-hinge^2 of leaving the drivable corridor around the reference path
          (drv_check "corners": also w_drv_corner * hinge^2 on the 4 footprint corners)
agents    w_col * smooth-hinge^2 of (col_margin - clearance) between ego circles and predicted
          agent circles at the same time (circle model, top forecast mode; agents covered along
          their longer side; up to max_agents nearest relevant agents; agents following in the
          ego lane and agents overlapping the ego at t = 0 are ignored)
```

Reference path of OptimPlanner ("stay near the lane" + "progress toward a goal"; there is no HD map):
a family of curvature profiles kappa(s) that relax the current curvature (yaw rate / speed) to 0 while a
target curvature kappa1 ramps in from s0 (clothoid-like transitions, smoothstep over `ref_ramp` m).
Each path is scored by

- drivable: hinge^2 of (drv_margin - distance to the edge of UniAD's drivable mask) along it,
- command: UniAD defines the command from the 3 s end point (x <= -2 m left, x >= 2 m right, else
  straight), so the path's lateral position after the distance driven in 3 s at the nominal speed
  should satisfy that (hinge^2),
- lane dividers crossed (fraction of points on the divider mask),
- curvature change w.r.t. the current curvature (continuity),
- curve limit: |kappa(s)| <= a_lat_max / v(s)^2 with v(s) from braking comfortably.

Heading change along a path is capped (`ref_max_heading_change`) so no path loops back. The
lowest-cost path is the reference. Its lateral error is measured with the osculating circle at the
projection of each initial-guess point, re-projected from the solution `reproject_iters` times
(e = n.d - kappa/2 |d|^2, exact on the circle), so falling behind or ahead along the path is not
penalised as lateral error. The drivable corridor is the free lateral width of the drivable mask on
both sides of each reference point.

Reference path of OptimTraj: `PathResult.path` of the path source, cleaned (finite, starts at the ego),
Gaussian-smoothed with odd reflection at both ends (removes grid / tree kinks, keeps end points), cut
where its heading leaves +-ref_max_heading_change around the ego heading, extended straight to the
reference length and resampled; curvature from the heading (moving average). Lateral error, corridor and
the curve-limited reference speed are then taken along it.

Reference speed (`vref_mode`): "path", the fastest comfortable profile along the reference, or "idm",
the Intelligent Driver Model behind the nearest object in the corridor.

Non-convexity (pass left or right?): solve from several simple initial guesses (follow the reference at
nominal speed, the reference shifted left/right by `guess_offset`, brake along the reference, constant
speed and yaw rate, warm start = previous frame's solution shifted by 0.5 s) and keep the best feasible
one: solver converged and no overlap with predicted agents (and, if enabled, predicted occupancy), then
lowest cost. Failed solves fall back to the best initial guess by the same cost, and finally to braking
straight ahead; the reason is recorded in `info["fallback"]`. Any other runtime exception also brakes
straight ahead (`"exception_brake_straight"`); ConfigurationError is raised.

Vehicle: the ego footprint (cplan.vehicle.ego_vehicle()) is baked into the NLP at construction;
construct the planner inside cplan.vehicle.use_ego_vehicle(...) for a non-default vehicle.
"""

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, uniform_filter1d

from ..collision import CollisionChecker, CollisionParams, circles
from ..compose import PathResult, TrajPlanner
from ..interface import (
    DT,
    EGO_WIDTH,
    HORIZON,
    LANE_GRID,
    MAP_GRID,
    N_STEPS,
    VEHICLE_IDS,
    PerceptionFrame,
    PlanOutput,
)
from ..speed import SpeedParams, arclength, resample, speed_profile, time_parametrize
from ..vehicle import ego_vehicle
from .base import ConfigurationError, Params, Planner, frame_speed_limit

# The ego footprint (cplan.vehicle.ego_vehicle()) is captured when the NLP is built.
N_EGO_CIRCLES = 3  # circles per box in the ego and agent circle covers
DUMMY_FAR = 1e4  # padding position for unused agent slots


@dataclass
class OptimCoreParams(Params):
    """Parameters shared by OptimPlanner and OptimTraj (NLP, guesses, selection, solver).

    The defaults are the nuScenes configuration; options marked "nuPlan" are off by default. Cost weights
    multiply squared, normalised terms (see the module docstring).

    Attributes:
        dt: Optimisation step, s (the output waypoints are the NLP nodes nearest to 0.5, 1, ... 3 s, so 0.5 s
            should be a multiple of it).
        nlp_horizon: Length of the optimised trajectory, s (default 3 s = the output). A benchmark that
            scores 4 s (NAVSIM) sets 4: NLP, selection, reference length, IDM profile and dense export then
            cover 4 s; the 6 output waypoints stay at 0.5 ... 3 s.
        v_max: Hard speed limit, m/s (raised to the current speed if that is higher).
        a_max: Hard acceleration limit, m/s^2.
        a_min: Hard deceleration limit (negative), m/s^2 (emergency braking).
        kappa_max: Hard curvature limit |omega| <= kappa_max * v, 1/m; also caps the reference curvature.
        omega_max: Hard yaw-rate limit, rad/s.
        a_lat_max: Hard lateral-acceleration limit |v * omega|, m/s^2; also the curve limit of the
            OptimPlanner reference score.
        a_comf: Acceleration comfort scale, m/s^2 (also the acceleration of the reference speed profile).
        jerk_comf: Jerk comfort scale, m/s^3.
        a_lat_comf: Lateral-acceleration comfort scale, m/s^2; also the curve speed limit of the reference
            speed.
        yaw_acc_comf: Yaw-acceleration comfort scale, rad/s^2.
        b_comf: Comfortable braking, m/s^2 (reference speed, braking guess, brake fallback).
        v_scale: Normaliser of the speed-tracking error, m/s.
        lat_scale: Normaliser of the lateral error, m.
        w_acc: Weight of the acceleration term.
        w_jerk: Weight of the jerk term.
        w_yaw_acc: Weight of the yaw-acceleration term.
        w_alat: Weight of the lateral-acceleration term.
        w_speed: Weight of the speed-tracking term.
        w_lat: Weight of the lateral-offset term.
        w_drv: Weight of the drivable-corridor hinge on the planned point.
        w_col: Weight of the agent-clearance hinge.
        v_cruise: v_des_mode "current": desired speed = max(current speed, v_cruise) (capped at
            max(v_max, current speed)), m/s.
        v_des_mode: "current" (nuScenes; see v_cruise) or "speed_limit" (nuPlan only: min(lane speed limit
            frame.extra["speed_limit"], v_max); raises ConfigurationError without a speed limit).
        col_margin: Desired clearance between the ego and agent circle covers, m.
        drv_margin: Desired distance from the planned point to the drivable edge, m.
        corridor_cap: Maximum lateral corridor width searched on each side of the reference, m.
        score_thresh: Tracks below this score are ignored.
        max_agents: Number of agent slots in the NLP (the nearest relevant agents fill them).
        agent_select_dist: An agent is relevant if its edge comes this close to any initial guess, m.
        ignore_behind: Agents this far behind the ego (y < -ignore_behind, m) ...
        ignore_behind_halfwidth: ... and within |x| < this (m) are ignored (following traffic must yield).
        ignore_behind_mode: "centre" (rule above on the agent centre) or "bumper" (nuPlan: only agents whose
            whole box is behind the active vehicle's rear bumper and within ignore_behind_halfwidth).
        drop_overlapping: Drop agents whose circle cover overlaps the ego's at t = 0 (True, nuScenes
            perception artefacts); the nuPlan adapter drops real overlaps itself and sets this False.
        ref_ds: Sample spacing of the reference path, m.
        ref_min_len: Minimum reference length, m.
        ref_max_len: Maximum reference length, m.
        ref_max_heading_change: Maximum heading change along the reference from the ego heading, rad.
        guess_offset: Lateral shift of the left / right initial guesses, m.
        guess_offset_time: Time to reach the lateral shift of these guesses, s.
        offsets_only_with_agents: Add the left / right guesses only when agents are relevant.
        warm_start: Add the previous frame's solution (shifted by 0.5 s) as an initial guess.
        select_use_occupancy: Also count predicted-occupancy hits as collisions when selecting.
        select_offroad: "none" or "corners" (nuPlan): after collision-freeness, prefer solutions whose 4
            footprint corners stay >= select_offroad_margin inside the road at every step (or no deeper than
            now + 5 cm).
        select_offroad_margin: Corner margin of select_offroad "corners", m.
        max_iter: IPOPT iteration limit per solve.
        reproject_iters: Number of re-solves with reference points re-projected from the solution.
        consistency_w: Selection hysteresis weight, 1/m^2 (0 = off): candidates are ranked within their tier
            by cost + this x mean squared distance to the previous frame's chosen plan at the same times.
        plan_period: Time between consecutive frames, s (used by the hysteresis to shift the previous plan).
        reproject_keep_ok: If a re-projection re-solve fails, keep the converged previous round (True) or
            drop the guess as failed (False).
        tol: IPOPT tol.
        acceptable_tol: IPOPT acceptable_tol.
        export_dense: Also put the chosen solution every dense_dt s into info["dense"] (dict of t, xy, yaw,
            v, a, kappa arrays); the 6 waypoints are unchanged.
        dense_dt: Sample period of the dense export, s.
        vref_mode: Reference speed: "path" (fastest comfortable profile along the reference; obstacles act
            only through the clearance term) or "idm" (Intelligent Driver Model behind the nearest object
            whose box overlaps the ego corridor, simulated along the reference).
        idm_a: IDM maximum acceleration, m/s^2.
        idm_b: IDM comfortable deceleration, m/s^2.
        idm_s0: IDM standstill gap from the front bumper to the object, m.
        idm_T: IDM time gap, s.
        idm_delta: IDM acceleration exponent.
        idm_lat_margin: IDM corridor half width = ego half width + this, m.
        idm_b_max: Clip of the IDM deceleration, m/s^2 (the NLP still allows a_min).
        idm_labels: Objects the IDM follows: "all" or "vehicles" (VEHICLE_IDS classes).
        drv_check: "point" (drivable hinge on the planned point only) or "corners" (nuPlan: also on the 4
            footprint corners, the front ones against reference points projected from the front bumper).
        drv_corner_margin: drv_check "corners": margin kept by the corners inside the corridor, m.
        w_drv_corner: drv_check "corners": weight of the corner hinge^2, 1/m^2.
    """

    # discretisation
    dt: float = 0.25  # s, optimisation step (output is sampled every 0.5 s)
    # s, length of the optimised trajectory (default 3 s = the waypoint output). A benchmark that scores
    # 4 s (NAVSIM) should set 4: then the NLP, its collision / off-road selection, the reference length,
    # the IDM profile and the dense export (export_dense) cover 4 s instead of a constant-speed straight
    # extension that nothing checks; the 6 output waypoints stay at 0.5 ... 3 s and the stand-alone
    # command check stays at 3 s (UniAD's rule).
    nlp_horizon: float = HORIZON
    # hard limits (physical / emergency)
    v_max: float = 15.0  # m/s; raised to the current speed if that is higher
    a_max: float = 3.0  # m/s^2
    a_min: float = -8.0  # m/s^2, emergency braking
    kappa_max: float = 0.2  # 1/m, ~5 m turning radius (passenger car)
    omega_max: float = 1.0  # rad/s
    a_lat_max: float = 4.0  # m/s^2
    # comfort scales (cost normalisation; nominal comfort values)
    a_comf: float = 2.0  # m/s^2
    jerk_comf: float = 2.0  # m/s^3
    a_lat_comf: float = 2.0  # m/s^2, also the curve speed limit of the reference speed
    yaw_acc_comf: float = 0.5  # rad/s^2
    b_comf: float = 4.0  # m/s^2, comfortable braking (reference speed, braking guess)
    v_scale: float = 1.0  # m/s
    lat_scale: float = 0.5  # m
    # cost weights (each multiplies a squared, normalised term; see the module docstring)
    w_acc: float = 1.0
    w_jerk: float = 1.0
    w_yaw_acc: float = 1.0
    w_alat: float = 1.0
    w_speed: float = 1.0
    w_lat: float = 1.0
    w_drv: float = 10.0
    w_col: float = 100.0
    # desired speed: max(current speed, v_cruise) (no speed limits in UniAD's outputs)
    v_cruise: float = 0.0  # m/s
    # "current": as above (nuScenes); "speed_limit" (nuPlan only): min(lane speed limit
    # frame.extra["speed_limit"], v_max), also below the current speed
    v_des_mode: str = "current"
    # safety margins
    col_margin: float = 0.5  # m, desired clearance between circle covers
    drv_margin: float = EGO_WIDTH / 2 + 0.2  # m, ego centre to drivable edge
    corridor_cap: float = 10.0  # m, max lateral corridor width searched on each side
    # agents
    score_thresh: float = 0.3  # ignore tracks below this score
    max_agents: int = 10  # agent slots in the NLP (nearest relevant ones)
    agent_select_dist: float = 10.0  # m, agent relevant if its edge comes this close to any guess
    ignore_behind: float = 2.0  # m, ignore agents behind the ego (y < -this) ...
    ignore_behind_halfwidth: float = 2.0  # ... in the ego lane (|x| < this): they must yield
    # "centre": the rule above on the agent centre in the planned-point frame (nuScenes: planned point
    # 0.5 m behind the box centre, rear bumper ~2.1 m behind it); "bumper": only agents whose whole box
    # is behind the active vehicle's rear bumper (nuPlan plans the rear axle, 1.13 m ahead of the
    # bumper, where "centre" can hide a car overlapping the ego's rear quarter)
    ignore_behind_mode: str = "centre"
    # drop agents whose circle cover overlaps the ego's at t = 0 (perception artefacts on nuScenes).
    # The covers bulge up to ~0.9 m beyond a truck's box, so with exact boxes (nuPlan) this can drop a
    # stopped vehicle just ahead; the nuPlan adapter instead drops tracks that really overlap the ego
    # box and sets this False
    drop_overlapping: bool = True
    # reference path (sampling and length; how it is obtained differs per planner)
    ref_ds: float = 0.5  # m
    ref_min_len: float = 15.0  # m
    ref_max_len: float = 60.0  # m
    ref_max_heading_change: float = 2.0  # rad (~115 deg), no U-turns / loops
    # initial guesses
    guess_offset: float = 1.5  # m, lateral shift of the left/right guesses
    guess_offset_time: float = 1.5  # s, time to reach the shift
    offsets_only_with_agents: bool = True  # without obstacles the problem has one valley
    warm_start: bool = True  # add the previous frame's solution (shifted by 0.5 s) as a guess
    # selection
    select_use_occupancy: bool = True  # also count predicted-occupancy hits as collisions when selecting
    # "none" | "corners" (nuPlan): among the solved candidates prefer (after collision-free) those whose
    # 4 footprint corners stay >= select_offroad_margin inside the road at every step (or no deeper than
    # now + 5 cm); the drivable term itself is only a soft hinge on the centre
    select_offroad: str = "none"
    select_offroad_margin: float = 0.3  # m (nuPlan's drivable_area_compliance fails at 0.3 m outside)
    # solver
    max_iter: int = 60  # IPOPT iteration limit per solve
    # re-solves with reference points re-projected from the solution (comparable costs across guesses)
    reproject_iters: int = 1
    # selection hysteresis (0 = off): candidates ranked within their tier by cost + this x mean squared
    # distance (m^2) to the previous frame's chosen plan at the same times (consecutive replans at a
    # high rate can otherwise flip between near-equal minima, e.g. swerve left / straight)
    consistency_w: float = 0.0
    plan_period: float = 0.5  # s between consecutive frames (nuScenes 0.5; nuPlan adapter replans every 0.1 s)
    # a re-projection re-solve that fails (e.g. max_iter) keeps the converged solution of the previous
    # round (its cost still from its own re-projected points); False = the guess is dropped as failed
    reproject_keep_ok: bool = False
    tol: float = 1e-4  # IPOPT tol
    acceptable_tol: float = 1e-2  # IPOPT acceptable_tol
    # dense export (nuPlan adapter option native_dense; the 6 waypoints are unchanged): also put the
    # chosen solution itself (states integrated with its piecewise-constant controls exactly as in the
    # NLP dynamics) every dense_dt s into info["dense"]
    export_dense: bool = False
    dense_dt: float = 0.1  # s
    # Reference speed. "path": fastest comfortable profile along the reference (speed and curve limits
    # only; obstacles act only through the 0.5 m soft clearance term, so a plan brakes for a stopped
    # lead only when its horizon would reach it, and swerving past a stopped lead in the lane costs
    # less than the speed lost by stopping). "idm": Intelligent Driver Model (Treiber et al. 2000, as
    # PDM-Closed's proposals) simulated along the reference behind the nearest object whose box
    # overlaps the ego corridor (forecast boxes, every 0.05 s): reference speed and nominal guess
    # follow / stop with a standstill gap and a time gap.
    vref_mode: str = "path"
    idm_a: float = 1.5  # m/s^2, IDM maximum acceleration (PDM-Closed 1.5)
    idm_b: float = 3.0  # m/s^2, IDM comfortable deceleration (PDM-Closed 3.0)
    # m, standstill gap front bumper -> object (lattice follow_D0; the circle covers + col_margin
    # already keep ~1.5 m)
    idm_s0: float = 2.0
    idm_T: float = 1.5  # s, time gap (PDM-Closed / lattice 1.5)
    idm_delta: float = 4.0  # IDM acceleration exponent
    # m, corridor half width = ego half width + this (object box edges inside it are leads)
    idm_lat_margin: float = 0.2
    idm_b_max: float = 6.0  # m/s^2, clip of the IDM deceleration (the NLP still allows a_min)
    idm_labels: str = "all"  # "all" objects (as PDM's IDM) | "vehicles"
    # "point": drivable corridor hinge on the planned point only (nuScenes: 0.5 m behind the box centre,
    # so drv_margin covers the footprint); "corners": also on the 4 footprint corners, the front ones
    # with reference points projected from the front bumper (nuPlan plans the rear axle, 4.05 m behind
    # the front bumper: without this the front corners swing out of the road unconstrained in turns)
    drv_check: str = "point"
    # m, corners kept this far inside the corridor (nuPlan fails a corner 0.3 m outside)
    drv_corner_margin: float = 0.3
    # weight of the corner hinge^2 (m^-2); the point term w_drv 10 costs 0.4 / step for 0.2 m
    w_drv_corner: float = 100.0


@dataclass
class OptimParams(OptimCoreParams):
    """Parameters of the stand-alone OptimPlanner: OptimCoreParams plus its curvature-fan reference.

    Attributes:
        ref_n_kappa: Number of target curvatures in [-kappa_max, kappa_max] (the current curvature is added).
        ref_turn_starts: Arclengths where the target curvature ramps in, m.
        ref_ramp: Length of the curvature transitions, m.
        cmd_lat: UniAD's command threshold on the 3 s lateral offset, m.
        cmd_min_dist: Minimum arclength at which the command is checked, m.
        w_ref_drv: Reference score weight of the drivable hinge.
        w_ref_cmd: Reference score weight of the command hinge.
        w_ref_div: Reference score weight of the fraction of points on lane dividers.
        w_ref_dkappa: Reference score weight of the curvature change w.r.t. the current curvature.
        w_ref_dyn: Reference score weight of curves not reachable at the current speed with comfortable
            braking.
    """

    ref_n_kappa: int = 41  # target curvatures in [-kappa_max, kappa_max]
    ref_turn_starts: tuple = (0.0, 5.0, 10.0, 20.0)  # m, where the target curvature ramps in
    ref_ramp: float = 6.0  # m, length of curvature transitions
    cmd_lat: float = 2.0  # m, UniAD's command threshold on the 3 s lateral offset
    cmd_min_dist: float = 3.0  # m, min distance at which the command is checked
    # weights of the reference-path score (see the module docstring)
    w_ref_drv: float = 1.0  # drivable hinge
    w_ref_cmd: float = 1.0  # command hinge
    w_ref_div: float = 0.5  # fraction of points on lane dividers
    w_ref_dkappa: float = 0.5  # curvature change w.r.t. the current curvature
    w_ref_dyn: float = 10.0  # curve not reachable at the current speed with comfortable braking


@dataclass
class OptimTrajParams(OptimCoreParams):
    """Parameters of OptimTraj: OptimCoreParams plus the conditioning of the external path.

    Attributes:
        path_resample_ds: The raw path is resampled at this spacing before smoothing, m.
        path_smooth_sigma: Width of the Gaussian smoothing of the path positions, m (0 = off).
        kappa_smooth: Window of the moving average of the reference curvature, m.
        end_heading_len: Length of the path end that sets the heading of the straight extension, m.
        min_path_len: Shorter (or invalid) paths are replaced by straight ahead along the ego heading, m.
    """

    path_resample_ds: float = 0.25  # m, raw path resampled at this spacing before smoothing
    path_smooth_sigma: float = 1.0  # m, Gaussian smoothing of the path positions (removes grid kinks)
    kappa_smooth: float = 2.0  # m, moving average of the reference curvature
    end_heading_len: float = 2.0  # m of the path end that set the heading of the straight extension
    min_path_len: float = 1.0  # m, shorter (or invalid) paths -> straight ahead along the ego heading


def _smoothstep(u):
    """Cubic smoothstep 3u^2 - 2u^3 of u clipped to [0, 1] (0 -> 0, 1 -> 1, zero slope at both ends)."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _hinge(z, eps=0.05):
    """Smooth max(z, 0)."""
    return 0.5 * (z + ca.sqrt(z * z + eps * eps))


class _OptimCore:
    """NLP, initial guesses, solves, selection and fallbacks shared by OptimPlanner and OptimTraj.

    Mixin before Planner / TrajPlanner (cooperative `__init__`); subclasses provide the reference
    (xy, heading, curvature at arclengths s = 0, ref_ds, ...) and call `_optimize`.
    """

    def __init__(self, **overrides):
        """Resolve the params and build the NLP once for the active ego vehicle.

        Construct inside cplan.vehicle.use_ego_vehicle(...) when planning for a non-default vehicle.

        Args:
            **overrides: Values for fields of the planner's Params dataclass.

        Raises:
            ValueError: An override names an unknown field.
            ConfigurationError: Unknown drv_check, vref_mode or select_offroad.
        """
        super().__init__(**overrides)
        self.N = int(round(self.p.nlp_horizon / self.p.dt))
        self.out_idx = np.round(np.arange(1, N_STEPS + 1) * DT / self.p.dt).astype(int)
        self.t_fine = np.arange(1, self.N + 1) * self.p.dt
        self._build()
        self.reset()

    def reset(self):
        """Forget the previous solution (warm start, consistency term) at a scene start."""
        self._prev = None  # (scene, index, X (4, N+1)) of the last chosen solution

    # ------------------------------------------------------------------ NLP (built once)
    def _build(self):
        """Symbolic NLP (decision vector w = [vec(X), vec(U)], parameter vector P) and the IPOPT solver."""
        p, N, A, dt = self.p, self.N, self.p.max_agents, self.p.dt
        X = ca.SX.sym("X", 4, N + 1)
        U = ca.SX.sym("U", 2, N)
        # parameters
        x0 = ca.SX.sym("x0", 4)
        prev_u = ca.SX.sym("prev_u", 2)  # CAN-bus acceleration, yaw rate
        ref = ca.SX.sym("ref", 7, N)  # r_x, r_y, n_x, n_y, kappa, w_left, w_right
        vref = ca.SX.sym("vref", N)
        ac = ca.SX.sym("ac", 2, N * A * N_EGO_CIRCLES)  # agent circle centres
        ar = ca.SX.sym("ar", A)  # agent circle radii
        if p.drv_check not in ("point", "corners"):
            raise ConfigurationError(f"optim: unknown drv_check {p.drv_check!r}")
        if p.vref_mode not in ("path", "idm"):
            raise ConfigurationError(f"optim: unknown vref_mode {p.vref_mode!r}")
        if p.select_offroad not in ("none", "corners"):
            raise ConfigurationError(f"optim: unknown select_offroad {p.select_offroad!r}")
        corners = p.drv_check == "corners"
        P = ca.vertcat(x0, prev_u, ca.vec(ref), vref, ca.vec(ac), ar)
        self._np = dict(x0=4, prev_u=2, ref=7 * N, vref=N, ac=2 * N * A * N_EGO_CIRCLES, ar=A)
        if corners:  # reference points of the front bumper (drv_check corners)
            refF = ca.SX.sym("refF", 7, N)
            P = ca.vertcat(P, ca.vec(refF))
            self._np["refF"] = 7 * N

        veh = self._veh = ego_vehicle()  # footprint baked into the NLP (cplan.vehicle)
        offs = (np.arange(N_EGO_CIRCLES) * 2 + 1) / (2 * N_EGO_CIRCLES) - 0.5
        er = float(np.sqrt((veh.length / (2 * N_EGO_CIRCLES)) ** 2 + (veh.width / 2) ** 2))
        J, g, lbg, ubg = 0, [], [], []
        for k in range(N):
            x, y, th, v = X[0, k], X[1, k], X[2, k], X[3, k]
            a, w = U[0, k], U[1, k]
            thm = th + 0.5 * dt * w
            xn = ca.vertcat(
                x + dt * v * ca.cos(thm) + 0.5 * dt * dt * a * ca.cos(thm),
                y + dt * v * ca.sin(thm) + 0.5 * dt * dt * a * ca.sin(thm),
                th + dt * w,
                v + dt * a,
            )
            g.append(X[:, k + 1] - xn)
            lbg += [0] * 4
            ubg += [0] * 4
            # curvature and lateral acceleration
            g.append(w - p.kappa_max * v)
            lbg.append(-ca.inf)
            ubg.append(0)
            g.append(w + p.kappa_max * v)
            lbg.append(0)
            ubg.append(ca.inf)
            g.append(v * w)
            lbg.append(-p.a_lat_max)
            ubg.append(p.a_lat_max)
            # comfort
            a_prev = prev_u[0] if k == 0 else U[0, k - 1]
            w_prev = prev_u[1] if k == 0 else U[1, k - 1]
            Jk = (
                p.w_acc * (a / p.a_comf) ** 2
                + p.w_jerk * ((a - a_prev) / dt / p.jerk_comf) ** 2
                + p.w_yaw_acc * ((w - w_prev) / dt / p.yaw_acc_comf) ** 2
                + p.w_alat * (v * w / p.a_lat_comf) ** 2
            )
            # progress
            vn = X[3, k + 1]
            Jk += p.w_speed * ((vn - vref[k]) / p.v_scale) ** 2
            # lane: lateral offset from the reference (osculating circle at the reference point)
            pos = X[:2, k + 1]
            d = pos - ref[0:2, k]
            e = ca.dot(ref[2:4, k], d) - 0.5 * ref[4, k] * ca.sumsqr(d)
            Jk += p.w_lat * (e / p.lat_scale) ** 2
            Jk += p.w_drv * (_hinge(e - (ref[5, k] - p.drv_margin)) ** 2 + _hinge(-(ref[6, k] - p.drv_margin) - e) ** 2)
            if corners:  # footprint corners inside the corridor (front corners: front-bumper reference points)
                thc = X[2, k + 1]
                hdc = ca.vertcat(ca.cos(thc), ca.sin(thc))
                lfc = ca.vertcat(-ca.sin(thc), ca.cos(thc))
                for lon, side, R in (
                    (veh.front, 1.0, refF),
                    (veh.front, -1.0, refF),
                    (-veh.rear, 1.0, ref),
                    (-veh.rear, -1.0, ref),
                ):
                    dc = pos + lon * hdc + side * (veh.width / 2) * lfc - R[0:2, k]
                    ec = ca.dot(R[2:4, k], dc) - 0.5 * R[4, k] * ca.sumsqr(dc)
                    viol = ec - (R[5, k] - p.drv_corner_margin) if side > 0 else -(R[6, k] - p.drv_corner_margin) - ec
                    Jk += p.w_drv_corner * _hinge(viol) ** 2
            # agents
            thn = X[2, k + 1]
            hd = ca.vertcat(ca.cos(thn), ca.sin(thn))
            for o in offs:
                ec = pos + (veh.centre_offset + o * veh.length) * hd
                for i in range(A):
                    for j in range(N_EGO_CIRCLES):
                        q = ac[:, (k * A + i) * N_EGO_CIRCLES + j]
                        dist = ca.sqrt(ca.sumsqr(ec - q) + 1e-4) - er - ar[i]
                        Jk += p.w_col * (_hinge(p.col_margin - dist) / p.col_margin) ** 2
            J += dt * Jk
        w = ca.vertcat(ca.vec(X), ca.vec(U))
        g = ca.vertcat(*g)
        self._lbg, self._ubg = np.array(lbg, float), np.array(ubg, float)
        self._nx = 4 * (N + 1)
        nlp = dict(x=w, p=P, f=J, g=g)
        opts = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": p.max_iter,
            "ipopt.tol": p.tol,
            "ipopt.acceptable_tol": p.acceptable_tol,
            "ipopt.acceptable_iter": 5,
        }
        self._solver = ca.nlpsol("optim_planner", "ipopt", nlp, opts)
        self._cost = ca.Function("cost", [w, P], [J])
        self._cons = ca.Function("cons", [w, P], [g])
        self._ego_r = er

    # ------------------------------------------------------------------ helpers
    def _bounds(self, v0):
        """Lower / upper bounds of the decision vector (initial state fixed to (0, 0, pi/2, v0))."""
        p, N = self.p, self.N
        vmax = max(p.v_max, v0)
        lbX = np.tile([-ca.inf, -ca.inf, -ca.inf, 0.0], (N + 1, 1))
        ubX = np.tile([ca.inf, ca.inf, ca.inf, vmax], (N + 1, 1))
        lbX[0] = ubX[0] = [0.0, 0.0, np.pi / 2, v0]
        lbU = np.tile([p.a_min, -p.omega_max], (N, 1))
        ubU = np.tile([p.a_max, p.omega_max], (N, 1))
        # vec() is column-major: X (4, N+1) -> state blocks per step
        return np.r_[lbX.ravel(), lbU.ravel()], np.r_[ubX.ravel(), ubU.ravel()]

    def _pack(self, X, U):
        """Decision vector w from states X (4, N+1) and controls U (2, N), column-major as casadi's vec()."""
        return np.r_[np.asarray(X, float).T.ravel(), np.asarray(U, float).T.ravel()]

    def _unpack(self, w):
        w = np.asarray(w, float).ravel()
        X = w[: self._nx].reshape(self.N + 1, 4).T
        U = w[self._nx :].reshape(self.N, 2).T
        return X, U

    def _states_from_positions(self, pos, v0, w0):
        """Initial guess (X, U) from positions (N+1, 2) at the fine time steps, pos[0] = (0, 0)."""
        p, dt = self.p, self.p.dt
        d = np.diff(pos, axis=0)
        seg = np.linalg.norm(d, axis=1)
        yaw = np.empty(self.N + 1)
        yaw[0] = np.pi / 2
        raw = np.arctan2(d[:, 1], d[:, 0])
        for k in range(self.N):
            yaw[k + 1] = raw[k] if seg[k] > 0.05 else yaw[k]
        yaw = np.unwrap(yaw)
        v = np.empty(self.N + 1)
        v[0] = v0
        sp = seg / dt
        v[1:-1] = 0.5 * (sp[:-1] + sp[1:])
        v[-1] = sp[-1]
        v = np.clip(v, 0, max(p.v_max, v0))
        a = np.clip(np.diff(v) / dt, p.a_min, p.a_max)
        w = np.diff(yaw) / dt
        w[0] = w0 if seg[0] < 0.05 else w[0]
        w = np.clip(w, -p.omega_max, p.omega_max)
        return np.stack([pos[:, 0], pos[:, 1], yaw, v]), np.stack([a, w])

    def _ref_length(self, v_des):
        """Reference length: distance reachable in the horizon (nlp_horizon) accelerating comfortably, plus 5 m."""
        p = self.p
        T = p.nlp_horizon
        return float(np.clip(v_des * T + 0.5 * p.a_comf * T**2 + 5.0, p.ref_min_len, p.ref_max_len))

    def _corridor(self, frame, pts, th):
        """Free lateral width of the drivable mask to the left / right of each path point."""
        p = self.p
        o = np.arange(0.0, p.corridor_cap + 1e-9, 0.25)
        n = np.stack([-np.sin(th), np.cos(th)], -1)  # left normal
        out = []
        for sign in (1.0, -1.0):
            q = pts[:, None] + sign * o[None, :, None] * n[:, None]
            ok = MAP_GRID.lookup(frame.drivable, q, outside=True)
            first_bad = np.where(ok.all(1), len(o) - 1, np.argmin(ok, 1))
            out.append(o[first_bad])
        wl, wr = out
        off = ~MAP_GRID.lookup(frame.drivable, pts, outside=True)
        wl[off] = wr[off] = p.corridor_cap  # ref point off the mask: no corridor
        return wl, wr

    # ------------------------------------------------------------------ agents
    def _agents(self, frame, guesses):
        """Circle covers of the agents at the fine steps: centres (A, N, n, 2), radii (A,), CollisionChecker.

        Drops followers in the ego lane and (drop_overlapping) agents whose cover overlaps the ego at
        t = 0. `guesses` is unused (agent selection happens in _optimize).
        """
        p, N = self.p, self.N
        chk = CollisionChecker(
            frame, CollisionParams(score_thresh=p.score_thresh, modes="top", n_circles=N_EGO_CIRCLES)
        )
        A0 = len(chk.xy0)
        if A0 == 0:
            return np.zeros((0, N, N_EGO_CIRCLES, 2)), np.zeros(0), chk
        pos, yaw = chk.agent_state(self.t_fine)  # (A, 1, N, 2)
        pos, yaw = pos[:, 0], yaw[:, 0]
        # cover along the longer box side (barriers are often wider than long; circles along a short
        # side would bulge ~0.6 m beyond the box)
        swap = chk.size[:, 1] > chk.size[:, 0]
        lng, wid = np.where(swap, chk.size[:, 1], chk.size[:, 0]), np.where(swap, chk.size[:, 0], chk.size[:, 1])
        yaw = yaw + np.where(swap, np.pi / 2, 0.0)[:, None]
        yaw0 = chk.yaw0 + np.where(swap, np.pi / 2, 0.0)
        c, r = circles(pos, yaw, lng[:, None], wid[:, None], N_EGO_CIRCLES)  # (A, N, n, 2), (A, N)
        r = r[:, 0]
        keep = np.ones(A0, bool)
        # agents following in the ego lane must yield to us
        if p.ignore_behind_mode == "centre":
            keep &= ~((chk.xy0[:, 1] < -p.ignore_behind) & (np.abs(chk.xy0[:, 0]) < p.ignore_behind_halfwidth))
        elif p.ignore_behind_mode == "bumper":  # whole box behind the active vehicle's rear bumper
            ext_y = 0.5 * (lng * np.abs(np.sin(yaw0)) + wid * np.abs(np.cos(yaw0)))
            keep &= ~((chk.xy0[:, 1] + ext_y < -self._veh.rear) & (np.abs(chk.xy0[:, 0]) < p.ignore_behind_halfwidth))
        else:
            raise ConfigurationError(f"optim: unknown ignore_behind_mode {p.ignore_behind_mode!r}")
        # agents overlapping the ego now are perception artefacts (the solver cannot escape them)
        veh = self._veh
        ec0, er0 = circles(
            np.array([0.0, veh.centre_offset]), np.array(np.pi / 2), veh.length, veh.width, N_EGO_CIRCLES
        )
        c0, r0 = circles(chk.xy0, yaw0, lng, wid, N_EGO_CIRCLES)
        d0 = np.linalg.norm(c0[:, :, None] - ec0[None, None], axis=-1) - r0[:, None, None] - er0
        if p.drop_overlapping:
            keep &= d0.min((1, 2)) > 0
        return c[keep], r[keep], chk

    def _clearance(self, X, ac, ar):
        """Min distance between ego and agent circles per fine step (N,), as in the NLP."""
        if len(ar) == 0:
            return np.full(self.N, np.inf)
        pos, th = X[:2, 1:].T, X[2, 1:]
        veh = self._veh
        ec, er = circles(
            pos + veh.centre_offset * np.stack([np.cos(th), np.sin(th)], -1), th, veh.length, veh.width, N_EGO_CIRCLES
        )  # (N, n, 2)
        d = (
            np.linalg.norm(ec[None, :, :, None] - ac[:, :, None, :], axis=-1)
            - np.reshape(er, (1, -1, 1, 1))
            - ar[:, None, None, None]
        )
        return d.min((0, 2, 3))

    # ------------------------------------------------------------------ planning
    def _safe(self, frame, fn):
        """Run fn() -> PlanOutput; on any exception brake straight ahead. Adds the runtime to info."""
        if ego_vehicle() != self._veh:
            raise ConfigurationError(
                f"optim: NLP built for {self._veh}, planning under {ego_vehicle()}; "
                "construct the planner inside cplan.vehicle.use_ego_vehicle(...)"
            )
        t_start = time.perf_counter()
        try:
            out = fn()
        except ConfigurationError:
            raise
        except Exception as e:  # never crash: brake straight ahead
            v0 = float(frame.ego_speed) if np.isfinite(frame.ego_speed) else 0.0
            traj = self._brake_straight(max(v0, 0.0))
            out = PlanOutput(traj, dict(fallback="exception_brake_straight", error=repr(e)[:300]))
            self._prev = None
        out.info["ms"] = 1000 * (time.perf_counter() - t_start)
        return out

    def _brake_straight(self, v0):
        """Waypoints (N_STEPS, 2) braking at b_comf straight ahead from speed v0 (m/s)."""
        t = DT * np.arange(1, N_STEPS + 1)
        b = self.p.b_comf
        tt = np.minimum(t, v0 / b)
        return np.stack([np.zeros_like(t), v0 * tt - 0.5 * b * tt**2], 1)

    def _ego_state(self, frame):
        """(v0, a0, w0, v_des) from the CAN bus, clipped to the hard limits."""
        p = self.p
        v0 = float(max(frame.ego_speed, 0.0)) if np.isfinite(frame.ego_speed) else 0.0
        a0 = float(np.clip(frame.ego_accel, p.a_min, p.a_max)) if np.isfinite(frame.ego_accel) else 0.0
        w0 = float(np.clip(frame.ego_yaw_rate, -p.omega_max, p.omega_max)) if np.isfinite(frame.ego_yaw_rate) else 0.0
        if p.v_des_mode == "current":
            v_des = min(max(v0, p.v_cruise), max(p.v_max, v0))
        elif p.v_des_mode == "speed_limit":
            v_des = max(min(frame_speed_limit(frame), p.v_max), 0.0)
        else:
            raise ConfigurationError(f"optim: unknown v_des_mode {p.v_des_mode!r}")
        return v0, a0, w0, v_des

    def _idm_profile(self, frame, ref_xy, ref_th, ref_k, ref_s, v0, v_des, info, sub=0.05):
        """Simulate the IDM along the reference (vref_mode "idm"): progress s(t) (m) and speed v(t) (m/s).

        Sampled at t = 0, dt, ..., nlp_horizon; forward Euler every `sub` s. Free road: desired speed =
        speed / curve limit at s with comfortable braking ahead (a_lat_comf, b_comf). Lead at each time:
        the object (forecast box, top mode, as in the clearance term) whose box overlaps the corridor
        |d| < ego half width + idm_lat_margin around the reference, ahead of the ego's front bumper minus
        1 m (objects alongside the cabin are left to the clearance term), nearest by its rear edge along
        the reference; lead speed = its speed along the reference (>= 0).
        """
        p, veh = self.p, self._veh
        lim = np.minimum(v_des, np.sqrt(p.a_lat_comf / np.maximum(np.abs(ref_k), 1e-6)))
        for i in range(len(ref_s) - 2, -1, -1):
            lim[i] = min(lim[i], np.sqrt(lim[i + 1] ** 2 + 2 * p.b_comf * (ref_s[i + 1] - ref_s[i])))
        n_sub = int(round(p.nlp_horizon / sub))
        t_sub = np.arange(n_sub + 1) * sub
        chk = CollisionChecker(
            frame, CollisionParams(score_thresh=p.score_thresh, modes="top", n_circles=N_EGO_CIRCLES)
        )
        lead = None
        if len(chk.xy0):
            if p.idm_labels == "vehicles":
                use = np.isin(chk.labels, VEHICLE_IDS)
            elif p.idm_labels == "all":
                use = np.ones(len(chk.xy0), bool)
            else:
                raise ConfigurationError(f"optim: unknown idm_labels {p.idm_labels!r}")
            if use.any():
                pos, yaw = chk.agent_state(t_sub)  # (A, 1, T, 2)
                pos, yaw = pos[use, 0], yaw[use, 0]
                L, W = chk.size[use, 0][:, None], chk.size[use, 1][:, None]
                idx = np.linalg.norm(pos[:, :, None] - ref_xy[None, None], axis=-1).argmin(-1)  # (A, T)
                th = ref_th[idx]
                rel = pos - ref_xy[idx]
                along = rel[..., 0] * np.cos(th) + rel[..., 1] * np.sin(th)
                lat = -rel[..., 0] * np.sin(th) + rel[..., 1] * np.cos(th)
                on_path = ~(((idx == len(ref_s) - 1) & (along > p.ref_ds)) | ((idx == 0) & (along < -p.ref_ds)))
                dth = yaw - th
                h_al = 0.5 * (L * np.abs(np.cos(dth)) + W * np.abs(np.sin(dth)))
                h_lat = 0.5 * (L * np.abs(np.sin(dth)) + W * np.abs(np.cos(dth)))
                s_a = ref_s[idx] + along
                lead = dict(
                    rear=s_a - h_al,
                    ok=on_path & (np.abs(lat) - h_lat < veh.width / 2 + p.idm_lat_margin),
                    v=np.maximum(np.gradient(s_a, sub, axis=1) if len(t_sub) > 1 else 0.0, 0.0),
                    label=chk.labels[use],
                )
        s, v = 0.0, max(v0, 0.0)
        S, V = np.empty(n_sub + 1), np.empty(n_sub + 1)
        S[0], V[0] = s, v
        gap0, lead0 = None, None
        sqab = 2.0 * np.sqrt(p.idm_a * p.idm_b)
        for j in range(n_sub):
            vd = float(np.interp(s, ref_s, lim))
            free = 1.0 - (v / vd) ** p.idm_delta if vd > 0.1 else -1.0
            inter = 0.0
            if lead is not None:
                m = lead["ok"][:, j] & (lead["rear"][:, j] > s + veh.front - 1.0)
                if m.any():
                    g = lead["rear"][m, j] - (s + veh.front)
                    i = int(np.argmin(g))
                    vl = float(lead["v"][m, j][i])
                    s_star = p.idm_s0 + max(0.0, v * p.idm_T + v * (v - vl) / sqab)
                    inter = (s_star / max(float(g[i]), 0.1)) ** 2
                    if j == 0:
                        gap0, lead0 = float(g[i]), int(lead["label"][m][i])
            acc = float(np.clip(p.idm_a * (free - inter), -p.idm_b_max, p.idm_a))
            v_new = max(v + acc * sub, 0.0)
            s += 0.5 * (v + v_new) * sub
            v = v_new
            S[j + 1], V[j + 1] = s, v
        k = np.round(np.r_[0.0, self.t_fine] / sub).astype(int)
        info.update(
            idm_gap0=None if gap0 is None else round(gap0, 2),
            idm_lead_label=lead0,
            idm_v1=round(float(V[min(int(round(1.0 / sub)), n_sub)]), 3),
        )
        return np.minimum(S[k], ref_s[-1]), V[k]

    def _optimize(self, frame, ref_xy, ref_th, ref_k, ref_s, info, v0, a0, w0, v_des):
        """Multi-start NLP around the reference (sampled at s = 0, ref_ds, ...); never raises on solver failure."""
        p, N = self.p, self.N
        # corridor and nominal speed along the reference
        wl, wr = self._corridor(frame, ref_xy, ref_th)
        tq = np.r_[0.0, self.t_fine]
        if p.vref_mode == "idm":
            s_nom, v_nom = self._idm_profile(frame, ref_xy, ref_th, ref_k, ref_s, v0, v_des, info)
            nominal = np.stack([np.interp(s_nom, ref_s, ref_xy[:, 0]), np.interp(s_nom, ref_s, ref_xy[:, 1])], -1)
            vref = v_nom[1:]
        else:
            sp = SpeedParams(v_max=v_des, a_lat_max=p.a_lat_comf, a_max=p.a_comf, b_max=p.b_comf)
            v_prof = speed_profile(ref_s, np.abs(ref_k), v0, sp, v_cap=v_des)
            nominal = time_parametrize(ref_xy, ref_s, v_prof, tq)  # (N+1, 2)
            s_nom = np.interp(np.r_[0, np.cumsum(np.linalg.norm(np.diff(nominal, axis=0), axis=1))], ref_s, ref_s)
            vref = np.interp(s_nom[1:], ref_s, v_prof)

        # initial guesses (positions at the fine steps, incl. t = 0)
        n_ref = np.stack([-np.sin(ref_th), np.cos(ref_th)], -1)

        def along(s_t):
            s_t = np.clip(s_t, 0, ref_s[-1])
            idx = np.clip(np.round(s_t / p.ref_ds).astype(int), 0, len(ref_s) - 1)
            return np.stack([np.interp(s_t, ref_s, ref_xy[:, 0]), np.interp(s_t, ref_s, ref_xy[:, 1])], -1), idx

        guesses = {"reference": nominal}
        nom_idx = along(s_nom)[1]
        ramp = _smoothstep(tq / p.guess_offset_time)[:, None]
        left = nominal + p.guess_offset * ramp * n_ref[nom_idx]
        right = nominal - p.guess_offset * ramp * n_ref[nom_idx]
        tb = np.minimum(tq, v0 / p.b_comf)
        guesses["brake"] = along(v0 * tb - 0.5 * p.b_comf * tb**2)[0]
        th_c = np.pi / 2 + w0 * tq
        if abs(w0) > 1e-3:
            ctrv = np.stack([v0 / w0 * (np.sin(th_c) - 1.0), -v0 / w0 * (np.cos(th_c) - 0.0)], -1)
        else:
            ctrv = np.stack([np.zeros_like(tq), v0 * tq], -1)
        guesses["const_vel_yaw_rate"] = ctrv
        warm = self._warm_guess(frame)
        if warm is not None:
            guesses["warm_start"] = warm

        # agents relevant to any guess
        ac_all, ar_all, chk = self._agents(frame, guesses)
        sel = np.zeros(0, int)
        if len(ar_all):
            G = np.stack(list(guesses.values()) + [left, right])[:, 1:]  # (G, N, 2)
            dmin = (
                np.linalg.norm(ac_all.mean(2)[None] - G[:, None], axis=-1).min((0, 2))
                - np.max(np.linalg.norm(ac_all - ac_all.mean(2, keepdims=True), axis=-1), axis=(1, 2))
                - ar_all
            )
            cand = np.where(dmin < p.agent_select_dist)[0]
            sel = cand[np.argsort(dmin[cand], kind="stable")][: p.max_agents]
        if len(sel) or not p.offsets_only_with_agents:
            guesses["offset_left"] = left
            guesses["offset_right"] = right
        A = p.max_agents
        ac = np.full((A, N, N_EGO_CIRCLES, 2), DUMMY_FAR)
        ar = np.zeros(A)
        ac[: len(sel)] = ac_all[sel]
        ar[: len(sel)] = ar_all[sel]
        ac_par = ac.transpose(1, 0, 2, 3).reshape(-1, 2).T  # (2, N*A*n), index (k*A+i)*n+j

        lbx, ubx = self._bounds(v0)

        def make_P(pos, yaw=None):
            """Parameters with reference points = projection of positions pos (N+1, 2) on the path.

            Costs are only comparable between candidates when each is evaluated with the points
            projected from its OWN trajectory (not from the initial guess it started from).
            drv_check corners: also the projections of the front bumper (headings yaw (N+1,)).
            """

            def refpts(q):
                idx = np.linalg.norm(q[:, None] - ref_xy[None], axis=-1).argmin(1)
                return np.stack(
                    [ref_xy[idx, 0], ref_xy[idx, 1], n_ref[idx, 0], n_ref[idx, 1], ref_k[idx], wl[idx], wr[idx]]
                )

            refp = refpts(pos[1:])
            out = np.r_[[0.0, 0.0, np.pi / 2, v0], [a0, w0], refp.T.ravel(), vref, ac_par.T.ravel(), ar]
            if "refF" in self._np:
                th = np.asarray(yaw, float)[1:]
                front = pos[1:] + self._veh.front * np.stack([np.cos(th), np.sin(th)], -1)
                out = np.r_[out, refpts(front).T.ravel()]
            return out

        def states(w):
            X_ = self._unpack(w)[0]
            return X_[:2].T, X_[2]

        results = []
        for name, gpos in guesses.items():
            gpos = np.asarray(gpos, float).copy()
            gpos[0] = 0.0
            X0, U0 = self._states_from_positions(gpos, v0, w0)
            P = make_P(gpos, X0[2])
            w_init = np.clip(self._pack(X0, U0), lbx, ubx)
            t0 = time.perf_counter()
            n_iter = 0
            try:
                x_start = w_init
                w_sol = w_prev = None  # always assigned in a round before they are read
                for rnd in range(1 + max(int(p.reproject_iters), 0)):
                    if rnd > 0:  # re-project the reference points from the current solution and re-solve
                        P = make_P(*states(w_sol))
                        x_start = np.clip(w_sol, lbx, ubx)
                    sol = self._solver(x0=x_start, p=P, lbx=lbx, ubx=ubx, lbg=self._lbg, ubg=self._ubg)
                    st = self._solver.stats()
                    status = st.get("return_status", "?")
                    ok = bool(st.get("success", False)) or status == "Solved_To_Acceptable_Level"
                    w_sol = np.asarray(sol["x"], float).ravel()
                    n_iter += int(st.get("iter_count", -1))
                    if not ok or not np.all(np.isfinite(w_sol)):
                        if rnd > 0 and p.reproject_keep_ok:  # keep the converged previous round
                            w_sol, ok, status = w_prev, True, f"{status} (kept round {rnd - 1})"
                        break
                    w_prev = w_sol
                # comparable cost: evaluated with points projected from the final solution itself
                P = make_P(*states(w_sol)) if np.all(np.isfinite(w_sol)) else P
                f_sol = float(self._cost(w_sol, P)) if np.all(np.isfinite(w_sol)) else np.inf
            except Exception as e:
                status, ok, w_sol, f_sol, n_iter = f"exception: {e!r}"[:120], False, None, np.inf, -1
            ms = 1000 * (time.perf_counter() - t0)
            if w_sol is not None and not np.all(np.isfinite(w_sol)):
                ok, w_sol = False, None
            if ok:  # double-check the hard constraints
                gv = np.asarray(self._cons(w_sol, P), float).ravel()
                viol = np.maximum(self._lbg - gv, 0).max(initial=0) + np.maximum(gv - self._ubg, 0).max(initial=0)
                ok = bool(viol < 1e-3)
            f_init = float(self._cost(w_init, make_P(*states(w_init))))
            results.append(
                dict(
                    name=name,
                    ok=ok,
                    status=status,
                    w=w_sol,
                    f=f_sol,
                    w_init=w_init,
                    f_init=f_init,
                    P=P,
                    ms=ms,
                    iter=n_iter,
                )
            )

        def collides(X):
            n = int((self._clearance(X, ac_all, ar_all) < 0).sum())
            if p.select_use_occupancy:
                pos = X[:2, self.out_idx].T
                n += int(chk.occupancy_hits(pos, yaw=X[2, self.out_idx]).sum())
            return n

        solved = [r for r in results if r["ok"]]
        fallback = None
        if solved:
            for r in solved:
                r["X"] = self._unpack(r["w"])[0]
                r["n_coll"] = collides(r["X"])
            if p.select_offroad == "corners":
                d0 = float(chk.drivable_distance(np.zeros((1, 2)), np.array([np.pi / 2]))[0])
                tol = max(0.0, p.select_offroad_margin - d0) + 0.05
                for r in solved:
                    d = chk.drivable_distance(r["X"][:2, 1:].T, r["X"][2, 1:])
                    r["off"] = bool((np.maximum(0.0, p.select_offroad_margin - d) > tol).any())
                info["n_offroad_solutions"] = int(sum(r["off"] for r in solved))
            elif p.select_offroad != "none":
                raise ConfigurationError(f"optim: unknown select_offroad {p.select_offroad!r}")  # checked in _build
            if p.consistency_w > 0:  # selection hysteresis: deviation from the previous plan (shifted by plan_period)
                prev = self._prev_positions(frame)
                for r in solved:
                    r["dev"] = (
                        0.0 if prev is None else float(np.mean(np.sum((r["X"][:2, 1:].T[prev[1]] - prev[0]) ** 2, -1)))
                    )
                info["consistency_ref"] = prev is not None
                best = min(
                    solved, key=lambda r: (r["n_coll"] > 0, r.get("off", False), r["f"] + p.consistency_w * r["dev"])
                )
                info["consistency_dev"] = round(best["dev"], 4)
            else:
                best = min(solved, key=lambda r: (r["n_coll"] > 0, r.get("off", False), r["f"]))
            X = best["X"]
            w_best = best["w"]
            if best["n_coll"] > 0:
                fallback = "no_collision_free_solution"
        else:
            # best initial guess (or failed iterate) by the same cost
            pool = []
            for r in results:
                pool.append((r["f_init"], r["w_init"], r["name"] + ":init"))
                if r["w"] is not None and np.all(np.isfinite(r["w"])):
                    f = float(self._cost(r["w"], make_P(*states(r["w"]))))
                    if np.isfinite(f):
                        pool.append((f, r["w"], r["name"] + ":iterate"))
            pool = [q for q in pool if np.isfinite(q[0])]
            if pool:
                f, w_b, nm = min(pool, key=lambda q: q[0])
                X = self._unpack(w_b)[0]
                w_best = w_b
                best = dict(name=nm, f=f, status="fallback")
                best["n_coll"] = collides(X)
                fallback = "all_solves_failed_best_guess"
            else:
                X = None
        if X is None or not np.all(np.isfinite(X[:2, self.out_idx])):
            self._prev = None
            info.update(fallback="brake_straight")
            return PlanOutput(self._brake_straight(v0), info)

        self._prev = (frame.scene, frame.index, X.copy())
        traj = X[:2, self.out_idx].T
        if p.export_dense:
            info["dense"] = self._dense(*self._unpack(w_best))
        info.update(
            chosen=best["name"],
            cost=float(best["f"]),
            status=best["status"],
            n_coll_steps=best["n_coll"],
            fallback=fallback,
            n_solves=len(results),
            n_ok=len(solved),
            n_agents=int(len(sel)),
            solves={
                r["name"]: dict(
                    ok=r["ok"], status=r["status"], f=round(r["f"], 3), iter=r["iter"], ms=round(r["ms"], 1)
                )
                for r in results
            },
        )
        return PlanOutput(traj, info)

    def _dense(self, X, U):
        """Sample a solution (X (4, N+1), U (2, N)) every dense_dt s on [0, N dt] (export_dense).

        Integrated within each step with its constant (a, omega) as the NLP dynamics do (theta + omega tau,
        v + a tau, position along the mid heading theta + omega tau / 2): exact at the NLP nodes.
        kappa = omega / v (0 below 0.1 m/s), clipped to +-2 kappa_max.
        """
        p, dt = self.p, self.p.dt
        t = np.arange(int(round(self.N * dt / p.dense_dt)) + 1) * p.dense_dt
        k = np.minimum((t / dt + 1e-9).astype(int), self.N - 1)
        tau = t - k * dt
        x, y, th, v = X[0, k], X[1, k], X[2, k], X[3, k]
        a, w = U[0, k], U[1, k]
        thm = th + 0.5 * tau * w
        dist = v * tau + 0.5 * a * tau**2
        vt = np.maximum(v + a * tau, 0.0)
        kap = np.where(vt > 0.1, w / np.maximum(vt, 0.1), 0.0)
        return dict(
            t=t,
            xy=np.stack([x + dist * np.cos(thm), y + dist * np.sin(thm)], -1),
            yaw=th + w * tau,
            v=vt,
            a=a.astype(float),
            kappa=np.clip(kap, -2 * p.kappa_max, 2 * p.kappa_max),
        )

    def _prev_positions(self, frame):
        """Previous plan in the current frame for the consistency_w hysteresis: (positions, t_fine indices).

        Positions of the previous frame's chosen solution at t_fine + plan_period, in the current frame
        (the current pose taken as the previous solution's state at plan_period, as _warm_guess does),
        and the indices of t_fine they cover (t + plan_period <= horizon). None without a previous plan
        of the same scene at index - 1.
        """
        if self._prev is None:
            return None
        scene, index, X = self._prev
        if scene != frame.scene or index + 1 != frame.index:
            return None
        tq = np.r_[0.0, self.t_fine]
        tp = self.p.plan_period
        valid = np.flatnonzero(self.t_fine + tp <= tq[-1] + 1e-9)
        if len(valid) == 0:
            return None
        th_all = np.unwrap(X[2])
        at = lambda arr, t: np.interp(t, tq, arr)  # noqa: E731
        x0, y0, th0 = at(X[0], tp), at(X[1], tp), at(th_all, tp)
        rot = np.pi / 2 - th0
        c, s = np.cos(rot), np.sin(rot)
        t = self.t_fine[valid] + tp
        rel = np.stack([at(X[0], t) - x0, at(X[1], t) - y0], -1)
        return rel @ np.array([[c, s], [-s, c]]), valid

    def _warm_guess(self, frame):
        """Previous frame's solution shifted by 0.5 s (DT) into the current frame, as positions (N+1, 2).

        Extended at constant speed and yaw rate; None without a previous plan of the same scene at
        index - 1 (or with warm_start off).
        """
        if not self.p.warm_start or self._prev is None:
            return None
        scene, index, X = self._prev
        if scene != frame.scene or index + 1 != frame.index:
            return None
        sh = int(round(DT / self.p.dt))
        x0, y0, th0 = X[0, sh], X[1, sh], X[2, sh]
        rot = np.pi / 2 - th0
        c, s = np.cos(rot), np.sin(rot)
        rel = X[:2, sh:].T - [x0, y0]
        pos = rel @ np.array([[c, s], [-s, c]])
        th = X[2, sh:] + rot
        v, w = X[3, -1], (X[2, -1] - X[2, -2]) / self.p.dt
        ext = [pos[-1]]
        th_e = th[-1]
        for _ in range(sh):
            th_e = th_e + w * self.p.dt
            ext.append(ext[-1] + v * self.p.dt * np.array([np.cos(th_e), np.sin(th_e)]))
        pos = np.vstack([pos, np.array(ext[1:])])
        return pos[: self.N + 1]


class OptimPlanner(_OptimCore, Planner):
    """Stand-alone NLP planner (registry name "optim") with its own reference path.

    The reference is the best of a fan of curvature profiles scored on UniAD's drivable and divider masks
    and the command (OptimParams ref_* and w_ref_* fields). The NLP (module docstring) then trades comfort,
    speed tracking (v_des_mode, vref_mode), lateral offset, the drivable corridor (w_drv, drv_margin) and
    clearance to predicted agents (w_col, col_margin) under hard speed / acceleration / curvature limits,
    solved from several initial guesses; the best collision-free converged solution is executed, with
    fallbacks to the best guess and to braking straight ahead. Keeps the previous solution for warm starts
    (reset clears it).

    Example:
        `frame` is a PerceptionFrame:

        ```python
        from cplan.planners import get_planner

        planner = get_planner("optim", w_col=200.0)
        planner.reset()  # at each scene start
        out = planner.plan(frame)  # out.traj: (6, 2) waypoints at t = 0.5 ... 3 s
        ```
    """

    name = "optim"
    Params = OptimParams

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan one frame.

        Args:
            frame: Perception input in the planning frame.

        Returns:
            PlanOutput with (6, 2) waypoints at t = 0.5 ... 3 s; `info` holds the reference (ref_*), the
            per-guess solves, the chosen guess, cost, any fallback reason and the runtime in ms.

        Raises:
            ConfigurationError: Invalid options, v_des_mode "speed_limit" on a frame without
                frame.extra["speed_limit"], or planning under a different ego vehicle than the NLP was
                built for.
        """
        return self._safe(frame, lambda: self._plan(frame))

    def _plan(self, frame):
        """Build the own reference and run the multi-start NLP."""
        v0, a0, w0, v_des = self._ego_state(frame)
        sdf_drv = (distance_transform_edt(frame.drivable) * MAP_GRID.res).astype(np.float32)
        ref_xy, ref_th, ref_k, ref_s, info = self._reference(frame, v0, w0, v_des, sdf_drv)
        return self._optimize(frame, ref_xy, ref_th, ref_k, ref_s, info, v0, a0, w0, v_des)

    def _reference(self, frame, v0, w0, v_des, sdf_drv):
        """Best path of the curvature fan: (xy (S, 2), heading (S,), curvature (S,), s (S,), info).

        sdf_drv: distance (m) to the nearest non-drivable cell on MAP_GRID.
        """
        p = self.p
        kappa0 = float(np.clip(w0 / max(v0, 1.0), -p.kappa_max, p.kappa_max))
        L = self._ref_length(v_des)
        s = np.arange(0.0, L + 1e-9, p.ref_ds)
        k1 = np.unique(np.r_[np.linspace(-p.kappa_max, p.kappa_max, p.ref_n_kappa), kappa0])
        s0 = np.asarray(p.ref_turn_starts, float)
        K1, S0 = np.meshgrid(k1, s0, indexing="ij")
        K1, S0 = K1.ravel(), S0.ravel()
        kap = kappa0 * (1 - _smoothstep(s[None] / p.ref_ramp)) + K1[:, None] * _smoothstep(
            (s[None] - S0[:, None]) / p.ref_ramp
        )
        # heading change capped (turn into the cross street, then straight; no loops)
        dth = np.concatenate([np.zeros((len(K1), 1)), np.cumsum(0.5 * (kap[:, 1:] + kap[:, :-1]) * p.ref_ds, 1)], 1)
        th = np.pi / 2 + np.clip(dth, -p.ref_max_heading_change, p.ref_max_heading_change)
        kap = np.gradient(th, p.ref_ds, axis=1)
        thm = 0.5 * (th[:, 1:] + th[:, :-1])
        xy = np.zeros((len(K1), len(s), 2))
        xy[:, 1:, 0] = np.cumsum(np.cos(thm) * p.ref_ds, 1)
        xy[:, 1:, 1] = np.cumsum(np.sin(thm) * p.ref_ds, 1)
        # nominal distance in 3 s (curve limit ignored here: it only sets where the command is checked;
        # UniAD's 3 s command rule, independent of nlp_horizon)
        s_cmd = float(np.clip(v_des * HORIZON, p.cmd_min_dist, L))
        # drivable term (points beyond the map count as fine)
        dist_in = MAP_GRID.lookup(sdf_drv, xy, outside=np.float32(p.drv_margin))
        c_drv = np.mean(np.maximum(p.drv_margin - dist_in, 0.0) ** 2, 1)
        # command term
        ic = min(int(round(s_cmd / p.ref_ds)), len(s) - 1)
        xc = xy[:, ic, 0]
        if frame.command == 1:
            c_cmd = np.maximum(xc + p.cmd_lat, 0) ** 2
        elif frame.command == 0:
            c_cmd = np.maximum(p.cmd_lat - xc, 0) ** 2
        else:
            c_cmd = np.maximum(np.abs(xc) - p.cmd_lat, 0) ** 2
        # dividers crossed, curvature continuity
        div = LANE_GRID.lookup(frame.lanes[0], xy[:, : ic + 1], outside=False).mean(1)
        c_dk = ((K1 - kappa0) / p.kappa_max) ** 2
        # curve limit: braking comfortably from v0, |kappa| <= a_lat_max / v^2 must be reachable
        v_reach2 = np.maximum(v0**2 - 2 * p.b_comf * s, 0.0)
        k_lim = p.a_lat_max / np.maximum(v_reach2, 1e-6)
        c_dyn = np.mean((np.maximum(np.abs(kap) - k_lim[None], 0.0) / p.kappa_max) ** 2, 1)
        score = (
            p.w_ref_drv * c_drv + p.w_ref_cmd * c_cmd + p.w_ref_div * div + p.w_ref_dkappa * c_dk + p.w_ref_dyn * c_dyn
        )
        b = int(np.argmin(score))
        info = dict(
            ref_kappa0=kappa0,
            ref_kappa1=float(K1[b]),
            ref_s0=float(S0[b]),
            ref_score=float(score[b]),
            ref_cmd_cost=float(c_cmd[b]),
            ref_drv_cost=float(c_drv[b]),
        )
        return xy[b], th[b], kap[b], s, info


class OptimTraj(_OptimCore, TrajPlanner):
    """Trajectory planner "optim" of the composites: the OptimPlanner NLP tracking an external path.

    Same NLP, guesses, selection and fallbacks as OptimPlanner, but the reference is the path of any path
    source (refline, astar, hybrid_astar, rrt_star, route) instead of the own fan, conditioned by
    `_path_reference` (OptimTrajParams `path_*` fields; too short or invalid paths -> straight ahead).
    """

    name = "optim"
    Params = OptimTrajParams

    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Plan one frame tracking `ref.path`.

        Args:
            frame: Perception input in the planning frame.
            ref: Reference path of the path source ((P, 2) float array of (x, y) in metres).

        Returns:
            PlanOutput with (6, 2) waypoints at t = 0.5 ... 3 s; `info` as OptimPlanner.plan, with the
            path conditioning info (ref_source, ref_path_len, ref_fallback, ...).

        Raises:
            ConfigurationError: As OptimPlanner.plan.
        """
        return self._safe(frame, lambda: self._plan_traj(frame, ref))

    def _plan_traj(self, frame, ref):
        """Condition the external path into a reference and run the multi-start NLP."""
        v0, a0, w0, v_des = self._ego_state(frame)
        path = None if ref is None else getattr(ref, "path", None)
        ref_xy, ref_th, ref_k, ref_s, info = self._path_reference(path, self._ref_length(v_des))
        return self._optimize(frame, ref_xy, ref_th, ref_k, ref_s, info, v0, a0, w0, v_des)

    def _path_reference(self, path, L):
        """External path -> reference (xy, heading, curvature, s) at s = 0, ref_ds, ..., L. Never raises.

        1. finite points only; the path must start at the ego (origin prepended otherwise); duplicates dropped
        2. resampled at path_resample_ds and Gaussian-smoothed (path_smooth_sigma) with odd reflection at both
           ends, which keeps the end points and straight lines unchanged and removes grid / tree kinks
        3. cut where the heading deviates more than ref_max_heading_change from the ego heading (no loops,
           no paths pointing backwards)
        4. extended straight to L along the heading of its last end_heading_len m (short search paths),
           cut at L, resampled at ref_ds; curvature from the heading, averaged over kappa_smooth, clipped
           to kappa_max
        5. shorter than min_path_len after 1-3 (or invalid): straight ahead along the ego heading
        """
        p = self.p
        info = dict(ref_source="path")
        pl = np.zeros((0, 2)) if path is None else np.asarray(path, float).reshape(-1, 2)
        n_in = len(pl)
        pl = pl[np.all(np.isfinite(pl), 1)]
        if len(pl) == 0 or np.linalg.norm(pl[0]) > 1e-3:
            info["ref_start_gap"] = float(np.linalg.norm(pl[0])) if len(pl) else None
            pl = np.vstack([np.zeros((1, 2)), pl])
        pl = pl[np.r_[True, np.linalg.norm(np.diff(pl, axis=0), axis=1) > 1e-6]]
        info.update(ref_path_points=n_in, ref_path_len=float(arclength(pl)[-1]))

        fine = pl
        if len(pl) >= 2 and arclength(pl)[-1] >= p.min_path_len:
            fine, _ = resample(pl, p.path_resample_ds)
            sig = p.path_smooth_sigma / p.path_resample_ds
            if sig > 0 and len(fine) >= 3:
                pad = int(np.ceil(4 * sig))
                ext = np.stack([np.pad(fine[:, j], pad, mode="reflect", reflect_type="odd") for j in range(2)], -1)
                fine = gaussian_filter1d(ext, sig, axis=0, mode="nearest")[pad:-pad]
            if len(fine) >= 2:
                g = np.diff(fine, axis=0)
                th = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
                th += 2 * np.pi * np.round((np.pi / 2 - th[0]) / (2 * np.pi))
                bad = np.abs(th - np.pi / 2) > p.ref_max_heading_change
                if bad.any():
                    k = int(np.argmax(bad))  # segment k leaves the cone
                    info["ref_cut_heading_at"] = float(k * p.path_resample_ds)
                    fine = fine[: k + 1]
        if len(fine) < 2 or arclength(fine)[-1] < p.min_path_len:
            info["ref_fallback"] = "straight"
            fine = np.array([[0.0, 0.0], [0.0, 1.0]])

        # straight extension to L along the end heading
        sf = arclength(fine)
        j = int(np.clip(np.searchsorted(sf, sf[-1] - p.end_heading_len), 0, len(fine) - 2))
        d = fine[-1] - fine[j]
        d = d / max(np.linalg.norm(d), 1e-9)
        if sf[-1] < L:
            n_ext = max(int(np.ceil((L - sf[-1]) / p.ref_ds)), 1)
            fine = np.vstack([fine, fine[-1] + d * np.linspace(L - sf[-1], 0, n_ext, endpoint=False)[::-1, None]])
            info["ref_extended"] = float(L - sf[-1])
        xy, s = resample(fine, p.ref_ds)
        keep = s <= L + 1e-9
        xy, s = xy[keep], s[keep]
        if len(s) < 2:  # cannot happen after the extension; guard anyway
            s = np.arange(0.0, L + 1e-9, p.ref_ds)
            xy = np.stack([np.zeros_like(s), s], -1)
            info["ref_fallback"] = "straight"
        g = np.gradient(xy, axis=0)
        th = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
        th += 2 * np.pi * np.round((np.pi / 2 - th[0]) / (2 * np.pi))
        kap = uniform_filter1d(
            np.gradient(th, p.ref_ds), size=max(int(round(p.kappa_smooth / p.ref_ds)), 1), mode="nearest"
        )
        kap = np.clip(kap, -p.kappa_max, p.kappa_max)
        info.update(
            ref_len=float(s[-1]), ref_kappa_absmax=float(np.abs(kap).max()), ref_end_heading=float(th[-1] - np.pi / 2)
        )
        return xy, th, kap, s, info
