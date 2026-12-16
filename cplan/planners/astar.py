"""Grid A* and Hybrid A* path planners, as path sources and as stand-alone planners with a speed profile.

The global path planner -> local trajectory planner split of cplan.compose applies here:

- [`AStarPath`][cplan.planners.astar.AStarPath], [`HybridAStarPath`][cplan.planners.astar.HybridAStarPath]: path
  sources (cplan.compose `"astar"`, `"hybrid_astar"`): steps 1-3, geometry only; Params AStarPathParams /
  HybridAStarPathParams.
- [`AStarPlanner`][cplan.planners.astar.AStarPlanner], [`HybridAStarPlanner`][cplan.planners.astar.HybridAStarPlanner]:
  stand-alone planners (REGISTRY `"astar"`, `"hybrid_astar"`) = the path source with its own goal + the speed
  step 4; Params AStarParams / HybridAStarParams.

Both share one pipeline per frame:

1. Static world (grid -> graph, obstacles, inflation). A planning grid around
   the ego (x in [-x_half, x_half], y in [-y_back, y_front], `res` m cells) is filled from
   UniAD's map masks and tracked boxes:

    - drivable: UniAD's drivable mask (small holes closed). Off-drivable is blocked.
    - static obstacles: tracks with score >= score_thresh whose current speed and mean speed over
      the most likely 3 s forecast are both < static_speed (parked cars, barriers, cones, standing
      pedestrians), rasterised as exact boxes at t = 0. Moving agents are NOT put into the map:
      they are handled by the speed profile (s-t idea). Static infrastructure
      (path_only_classes: barriers, cones) is map content: handled by the path search only and left
      out of the speed profile's checker (whose circle model inflates thin wide objects such as
      barriers by ~0.75 m and caused false stops along barrier rows). Stopped traffic participants
      stay in both (no squeezing past a stopped car at speed).
      Exception, "lead vehicles": static vehicles in the ego's current lane corridor ahead
      (aligned within lead_max_dyaw_deg) are stopped traffic, not parked obstacles: the path is not
      planned around them, the speed profile stops behind them instead.
    - costs: 1 per metre, plus soft bands near obstacles (out to the circumscribed radius) and
      road edges, plus a per-metre penalty inside UniAD's lane-divider mask (keeps the path in its
      lane unless a lane change pays off).

2. Goal. Shared goal (compose.shared_goal, goal_mode "shared"): the goal cell is the goal's own
   cell if it is free and connected to the ego, else the nearest such cell within goal_snap_lat of
   the map reference line (beside / before a parked car on the line, or where the line leaves the
   drivable mask); no such cell: the own goal logic below. Hybrid A* takes the reference line's
   heading there as goal heading. Optional soft guide: w_ref (default 0) adds a per-metre cost away
   from the reference line (ramp over ref_band). Lead vehicles stay out of the map as above; with
   lead_corridor "reference" their corridor is the goal's reference line instead of the current arc.
   Own goal (goal is None; no route, no centerlines; only the command and the masks). Lookahead
   `L = v0*T + a_reach*T^2/2 + goal_margin` (the farthest the ego can get in T = 3 s plus margin),
   clipped to [goal_min_dist, goal_max_dist]. Candidates are free cells on a ring of radius L that
   are connected to the ego through free space. Their bearing phi is measured from the ego heading
   (+y), positive to the left. Straight: the candidates closest to phi = 0; left / right: the most
   turned candidates (sign * phi, saturated at turn_max_deg). Among candidates within goal_window
   metres (along the ring; half a lane width) of that best bearing, the one farthest from lane
   lines / road edges wins (centre of that lane). No candidate: retry with smaller rings
   (goal_shrink), else fall back. Connectivity is 4-neighbour (A* never cuts corners).

3. Path search, grid A* (3a) or Hybrid A* (3b):

    - 3a. Grid A* (point robot on an inflated grid): 8-connected grid, f = g + h with the octile distance (admissible,
      cost multipliers are >= 1), no corner cutting. The ego is a point that must stay on the drivable mask (the box
      half-width towards the edge is a soft cost band, since UniAD's mask is ~1 m off near kerbs and a hard band
      pushed the start sideways); for obstacles the hard inflation is the ego half-width (+ margin) because a car
      driving along a lane edge or past a parked car needs exactly that, the soft cost band extends to the
      circumscribed radius about the reference point (blocking the whole circumscribed radius would close ordinary
      lanes next to parked cars). Smoothing: shortcut to the farthest visible waypoint, then a clamped cubic B-spline
      through the shortcut polygon starting tangent to the ego heading; the spline is checked against the free grid
      and the control polygon is densified until it passes; then a spline through the dense A* path (control points
      every dense_ctrl m) is tried; else the polyline is used.
    - 3b. Hybrid A* (vehicle footprint and kinematics in the search): nodes are exact poses (x, y, theta) reached by
      arcs of length prim_length with n_steer curvatures in [-k_max, k_max], k_max = tan(max_steer)/wheelbase (bicycle
      model, r_min = 3.7 m on nuScenes; wheelbase = the active vehicle's wheel_base, cplan.vehicle, e.g. 3.089 m ->
      r_min 4.4 m for nuPlan's Pacifica). Bookkeeping cells are (hyb_cell x hyb_cell m) x heading_bin_deg; a pose
      landing in an already expanded cell is discarded. Collision check with the exact ego box (sampled footprint
      points): no point may be on an (obs_margin-inflated) static obstacle, and the box centre line must be on the
      drivable mask (box corners may overhang it: the mask is ~1 m off near kerbs; the soft edge cost keeps the box
      in). Heuristic: the "holonomic with obstacles" cost-to-go (Dijkstra from the goal disc over the grid A* cost
      map), so the search follows the road. Goal: within goal_tol of the goal and heading within heading_tol_deg of
      the goal heading (direction of the grid path entering the goal). Budget max_expansions; on exhaustion the
      expanded pose closest to the goal (by cost-to-go) is used. The pose chain is shortcut (visibility checked with
      the exact footprint, heading along the segment) and smoothed with the same B-spline (checked with the
      footprint).

4. Speed (stand-alone planners only): cplan.speed.plan_along_path: speed + curve limit with
   forward/backward passes, then lower caps / earlier stops until the trajectory clears all
   predicted agents. The path is first extended straight to the distance reachable in 3 s.

Never crashes. Path sources: no goal / no path / exception -> PathResult(ok=False) with a 60 m
straight path and info['fail']. Stand-alone planners: then the straight path with the same speed
planner (stops for obstacles), and if even that fails a constant deceleration at b_max;
info['fallback'] says why. Invalid options (unknown lead_corridor) raise ConfigurationError at
construction.

Conventions: the planning frame of cplan.interface (x right, y forward, metres; yaw in rad from +x,
so straight ahead is pi/2); times in seconds. Grid rows run along +y, columns along +x. Stand-alone
plans are N_STEPS = 6 waypoints at DT = 0.5 s steps, t = 0.5 ... 3 s. The ego footprint and wheel
base come from the active vehicle (cplan.vehicle).
"""

import heapq
import math
import time
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.interpolate import BSpline

from ..collision import CollisionChecker, CollisionParams
from ..compose import Goal, PathResult, PathSource, reference_corridor
from ..interface import DT, LANE_GRID, MAP_GRID, N_STEPS, VEHICLE_IDS, Agents, PerceptionFrame, PlanOutput
from ..speed import SpeedParams, arclength, plan_along_path, resample
from ..vehicle import ego_vehicle, kinematic
from .base import ConfigurationError, Params, Planner

T_QUERY = DT * np.arange(1, N_STEPS + 1)
# Ego geometry comes from the active vehicle (cplan.vehicle.ego_vehicle(); nuScenes: Zoe 4.084 x 1.85 m, box
# centre 0.5 m ahead of the planned point, circumscribed radius about it 2.70 m; nuPlan: Pacifica, rear axle).
WHEELBASE_NOMINAL = 2.6  # m, bicycle model when neither the params nor the vehicle give a wheel base (nuScenes)


def _k_max(p):
    """Return the bicycle model's max curvature tan(max_steer) / wheelbase (param, else vehicle, else nominal)."""
    return math.tan(math.radians(p.max_steer_deg)) / kinematic(p.wheelbase, "wheel_base", WHEELBASE_NOMINAL)


# ----------------------------------------------------------------------------------------------
# Params
# ----------------------------------------------------------------------------------------------
@dataclass
class AStarPathParams(Params):
    """Parameters of the path source `astar` (geometry only).

    The stand-alone planner `astar` adds the speed fields (AStarParams). Distances in metres, angles in
    degrees where the name ends in `_deg`.

    Attributes:
        res: Planning-grid cell size (m).
        x_half: Half width of the planning window across the ego (m); x in [-x_half, x_half].
        y_back: Extent of the planning window behind the ego (m).
        y_front: Extent of the planning window ahead of the ego (m); should exceed goal_max_dist by a few
            metres so a goal near the maximum look-ahead is reachable.
        wheelbase: Bicycle-model wheel base (m). None: the active vehicle's wheel_base (cplan.vehicle), else the
            nominal default WHEELBASE_NOMINAL (2.6 m).
        max_steer_deg: Maximum steering angle (deg); k_max = tan(max_steer) / wheelbase. Used by the
            lead-vehicle arc corridor and by Hybrid A*'s primitives.
        score_thresh: Tracks with a lower score are ignored as static obstacles.
        static_speed: Speed threshold (m/s): tracks slower than this now and on average over their most likely
            3 s forecast are static path-search obstacles rather than speed-profile agents.
        close_cells: Iterations (cells) of morphological closing of the drivable mask; 0 disables it.
        road_margin: Hard margin (m) the reference point (grid `A*`) or the box centre line (Hybrid `A*`) must keep
            inside the drivable mask.
        obs_margin: Hard clearance (m) between the ego box and static obstacles (grid A*: added to the
            ego half width as obstacle inflation).
        soft_obs_band: Width (m) of the soft cost band beyond the hard obstacle inflation; 0 disables it.
        w_obs: Extra cost per metre at the obstacle edge, decaying linearly to 0 over soft_obs_band.
        soft_edge_band: Width (m) of the soft cost band inside the drivable edge; 0 disables it.
        w_edge: Extra cost per metre at the drivable edge, decaying linearly to 0 over soft_edge_band.
        w_divider: Extra cost per metre driven on a cell of the lane-divider mask.
        start_free_radius: Radius (m) around the ego in which every cell counts as free (mask noise).
        lead_halfwidth: Half width (m) of the ego's corridor for lead vehicles.
        lead_max_dyaw_deg: Maximum heading difference (deg) of a lead vehicle to the corridor.
        lead_corridor: Corridor for lead vehicles: "arc" (the ego's current-curvature arc) or "reference" (the
            shared goal's reference line, e.g. the nuPlan route centreline). Without a reference (own goal) the
            arc is used. Other values raise ConfigurationError.
        ignore_virtual: If True, boxes flagged in frame.extra["virtual_agents"] (nuPlan red-light boxes) are
            not path obstacles; the trajectory planner still stops for them.
        path_only_classes: Class ids (cplan.interface.CLASSES) of static infrastructure handled by the path
            search only and excluded from the stand-alone planners' speed-profile checker; default barrier and
            traffic cone.
        a_reach: Acceleration (m/s^2) of the own-goal look-ahead L = v0 T + a_reach T^2 / 2 + goal_margin,
            T = 3 s.
        goal_margin: Distance (m) added to the own-goal look-ahead.
        goal_min_dist: Lower clip (m) of the own-goal look-ahead.
        goal_max_dist: Upper clip (m) of the own-goal look-ahead; also the reach of the lead-vehicle corridor.
        goal_ring: Half width (m) of the own-goal candidate ring.
        goal_window: Distance (m) along the ring from the best bearing within which candidates compete on lane
            clearance (picks the centre of that lane).
        turn_max_deg: Bearings beyond this (deg) are excluded; turn scores saturate here.
        goal_shrink: Ring radii tried in order, as fractions of the look-ahead.
        goal_snap_lat: A blocked or unreachable shared goal moves to the nearest reachable free cell within this
            distance (m) of the reference line.
        w_ref: Soft guide weight: extra cost per metre at >= ref_band from the reference line (shared goal);
            0 disables it.
        ref_band: Distance (m) over which the reference-line cost ramps up linearly.
        start_tangent: Distance (m) of the B-spline control point inserted straight ahead of the ego (start
            heading); 0 disables it.
        smooth_refine: Number of densifications of the control polygon before the dense-path spline is tried.
        dense_ctrl: Control-point spacing (m) of the dense-path spline (last smoothing attempt).
        check_step: Sampling step (m) of the visibility and spline collision checks.
    """

    # planning grid (ego frame, x right, y forward)
    res: float = 0.5  # m per cell
    x_half: float = 30.0  # m, window half width
    y_back: float = 10.0  # m behind the ego
    # m ahead of the ego (>= goal_max_dist + ~4 m, so a goal near the max look-ahead is reachable)
    y_front: float = 55.0
    # vehicle (bicycle model)
    # m; None: the active vehicle's wheel_base (nuPlan Pacifica 3.089), else WHEELBASE_NOMINAL 2.6 (nuScenes)
    wheelbase: Optional[float] = None
    max_steer_deg: float = 35.0  # r_min = wheelbase / tan(max_steer) = 3.7 m (2.6 m) / 4.4 m (3.089 m)
    # static world
    score_thresh: float = 0.3  # tracks below this score are ignored (same as CollisionParams)
    # m/s; tracks slower than this now AND on average over their most likely 3 s forecast are static:
    # path-search obstacles, not speed-profile agents
    static_speed: float = 1.0
    close_cells: int = 1  # morphological closing of the drivable mask (cells)
    road_margin: float = 0.0  # m; hard: reference point / box centre line this far inside the drivable mask
    obs_margin: float = 0.3  # m kept between the ego box and static obstacles
    soft_obs_band: float = 1.5  # m; soft cost band beyond the hard inflation (to ~circumscribed radius)
    w_obs: float = 2.0  # extra cost per metre at the obstacle edge (decays linearly over the band)
    soft_edge_band: float = 2.0  # m; soft cost band inside the drivable edge (half width .93 m + ~1 m mask noise)
    w_edge: float = 2.0  # extra cost per metre at the drivable edge (decays linearly over the band)
    w_divider: float = 2.0  # extra cost per metre driven inside the lane-divider mask
    start_free_radius: float = 2.5  # m; around the ego everything is treated as free (mask noise)
    lead_halfwidth: float = 1.75  # m; half lane width of the ego's corridor for lead vehicles
    lead_max_dyaw_deg: float = 30.0  # lead vehicles are aligned with the corridor within this
    # corridor for lead vehicles: "arc": the ego's current-curvature arc (nuScenes); "reference": the shared
    # goal's reference line (nuPlan: route centreline; the yaw-rate arc is unstable in closed loop: a small
    # yaw rate at low speed bends it off a queue, which is then planned around through the oncoming lane);
    # without a reference (own goal): "arc"
    lead_corridor: str = "arc"
    # nuPlan: red-light boxes (frame.extra['virtual_agents']) are no path obstacles (a row of such boxes
    # walls off the lane; the trajectory planner still stops for them)
    ignore_virtual: bool = False
    path_only_classes: tuple = (5, 9)  # barrier, traffic cone: static map content, not checked by the speed profile
    # own goal (goal_mode "own")
    a_reach: float = 2.0  # m/s^2; look-ahead L = v0*T + a_reach*T^2/2 + goal_margin
    goal_margin: float = 5.0  # m beyond the farthest point reachable in 3 s
    goal_min_dist: float = 10.0  # m, clip of the look-ahead
    goal_max_dist: float = 45.0  # m (also the reach of the lead-vehicle corridor)
    goal_ring: float = 1.0  # m, half width of the goal ring
    # m along the ring (half lane width): candidates this close to the best bearing compete on lane
    # clearance (picks the centre of that lane)
    goal_window: float = 1.75
    turn_max_deg: float = 90.0  # bearings beyond this count as fully turned / are excluded
    goal_shrink: tuple = (1.0, 0.75, 0.5, 0.3)  # ring radii tried, as fractions of L
    # shared goal (goal_mode "shared", compose.shared_goal)
    # m; a blocked / unreachable shared goal moves to the nearest reachable free cell within this distance
    # of the reference line (one lane)
    goal_snap_lat: float = 3.5
    w_ref: float = 0.0  # extra cost per metre at >= ref_band from the reference line (soft guide)
    ref_band: float = 1.75  # m; the reference-line cost ramps up linearly over this distance
    # smoothing
    start_tangent: float = 2.0  # m; B-spline control point ahead of the ego (start heading)
    smooth_refine: int = 3  # densifications of the control polygon before the dense-path spline
    dense_ctrl: float = 1.0  # m; control-point spacing of the dense-path spline (last smooth try)
    check_step: float = 0.25  # m; sampling for visibility / spline checks


@dataclass
class HybridAStarPathParams(AStarPathParams):
    """Parameters of the path source `hybrid_astar`: all AStarPathParams fields plus the Hybrid A* search.

    Attributes:
        prim_length: Arc length (m) of each motion primitive.
        n_steer: Number of primitive curvatures, linearly spaced in [-k_max, k_max] (3 = left / straight /
            right; 1 = straight only).
        substep: Collision-sample spacing (m) along each primitive.
        hyb_cell: Bookkeeping cell size (m) of the closed set.
        heading_bin_deg: Bookkeeping heading bin (deg) of the closed set.
        w_steer: Length multiplier 1 + w_steer |k| / k_max for curved primitives.
        w_steer_change: Cost (m-equivalent) per full-range change of curvature between primitives.
        goal_tol: Goal disc radius (m).
        heading_tol_deg: Goal heading tolerance (deg).
        h_weight: Heuristic weight (1 = plain `A*`, > 1 = weighted `A*`).
        max_expansions: Expansion budget; when exhausted the best partial path is used.
        fp_nl: Footprint sample points along the ego length.
        fp_nw: Footprint sample points across the ego width.
    """

    prim_length: float = 2.0  # m per motion primitive (arc)
    n_steer: int = 5  # curvatures linearly spaced in [-k_max, k_max] (3 = left / straight / right)
    substep: float = 0.5  # m; collision samples along each primitive
    hyb_cell: float = 1.0  # m; bookkeeping cell size
    heading_bin_deg: float = 10.0  # bookkeeping heading bin
    w_steer: float = 0.2  # length multiplier (1 + w_steer*|k|/k_max) for curved primitives
    w_steer_change: float = 0.5  # m-equivalent per full-range change of curvature
    goal_tol: float = 2.0  # m, goal disc radius
    heading_tol_deg: float = 30.0  # goal heading tolerance
    h_weight: float = 1.0  # heuristic weight (1 = plain A*)
    max_expansions: int = 1500  # deterministic budget (~0.2 ms each); then the best partial path
    fp_nl: int = 7  # footprint sample points along the length
    fp_nw: int = 3  # ... and across the width


@dataclass
class _SpeedFields(Params):
    """Speed-step fields of the stand-alone planners (step 4).

    Attributes:
        v_max: Maximum speed (m/s) (cplan.speed.SpeedParams.v_max).
        a_lat_max: Lateral acceleration limit (m/s^2) for the curve speed limit.
        a_max: Maximum longitudinal acceleration (m/s^2).
        b_max: Comfortable braking deceleration (m/s^2); also the last-resort fallback deceleration.
        b_emergency: Braking deceleration (m/s^2) allowed to stop for obstacles.
        ds: Path resampling step (m).
        min_clearance: Required clearance (m) to predicted agents.
        col_modes: Forecast modes checked (cplan.collision.CollisionParams.modes).
        col_min_mode_prob: Minimum mode probability (CollisionParams.min_mode_prob).
        col_n_circles: Circles covering the ego box (CollisionParams.n_circles).
    """

    # speed profile (cplan.speed.SpeedParams; same meaning and defaults)
    v_max: float = 15.0  # m/s
    a_lat_max: float = 2.0  # m/s^2, curve limit
    a_max: float = 2.0  # m/s^2
    b_max: float = 4.0  # m/s^2, comfortable braking
    b_emergency: float = 8.0  # m/s^2, braking for obstacles
    ds: float = 0.25  # m, path resampling
    min_clearance: float = 0.3  # m to predicted agents
    # collision checker vs moving agents (cplan.collision.CollisionParams modes / min_mode_prob / n_circles)
    col_modes: str = "top"
    col_min_mode_prob: float = 0.1
    col_n_circles: int = 3


@dataclass
class AStarParams(AStarPathParams, _SpeedFields):
    """Parameters of the stand-alone `astar`: AStarPathParams plus the speed fields (see both)."""


@dataclass
class HybridAStarParams(HybridAStarPathParams, _SpeedFields):
    """Parameters of the stand-alone `hybrid_astar`: HybridAStarPathParams plus the speed fields (see both)."""


# ----------------------------------------------------------------------------------------------
# Grid search (numba): A* with octile heuristic, or multi-source Dijkstra when target < 0
# ----------------------------------------------------------------------------------------------
_DR = np.array([1, -1, 0, 0, 1, 1, -1, -1], np.int64)
_DC = np.array([0, 0, 1, -1, 1, -1, 1, -1], np.int64)


@njit(cache=False)
def _grid_search(cost, sources, target, res):
    """Run 8-connected grid A* (octile heuristic) to flat cell `target`, or multi-source Dijkstra if target < 0.

    cost (H, W) is the per-metre multiplier (>= 1, inf = blocked); edges cost length times the mean of
    both cells, diagonals may not cut corners. Returns (g (H*W,), parent (H*W,) flat indices, n_expanded).
    """
    H, W = cost.shape
    n = H * W
    g = np.full(n, np.inf)
    parent = np.full(n, -1, np.int64)
    closed = np.zeros(n, np.bool_)
    tr, tc = 0, 0
    if target >= 0:
        tr, tc = target // W, target % W
    sq2 = math.sqrt(2.0)
    heap = [(0.0, np.int64(0), np.int64(0))]
    heap.pop()
    cnt = np.int64(0)
    for s in sources:
        g[s] = 0.0
        h = 0.0
        if target >= 0:
            dr, dc = abs(s // W - tr), abs(s % W - tc)
            h = res * (max(dr, dc) + (sq2 - 1.0) * min(dr, dc))
        heapq.heappush(heap, (h, cnt, np.int64(s)))
        cnt += 1
    n_exp = 0
    while len(heap) > 0:
        f, _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = True
        n_exp += 1
        if u == target:
            break
        ur, uc = u // W, u % W
        cu = cost[ur, uc]
        for k in range(8):
            vr, vc = ur + _DR[k], uc + _DC[k]
            if vr < 0 or vr >= H or vc < 0 or vc >= W:
                continue
            cv = cost[vr, vc]
            if not np.isfinite(cv):
                continue
            if k >= 4:  # diagonal: no corner cutting
                if not (np.isfinite(cost[vr, uc]) and np.isfinite(cost[ur, vc])):
                    continue
                step = res * sq2
            else:
                step = res
            v = vr * W + vc
            if closed[v]:
                continue
            ng = g[u] + step * 0.5 * (cu + cv)
            if ng < g[v]:
                g[v] = ng
                parent[v] = u
                h = 0.0
                if target >= 0:
                    dr, dc = abs(vr - tr), abs(vc - tc)
                    h = res * (max(dr, dc) + (sq2 - 1.0) * min(dr, dc))
                heapq.heappush(heap, (ng + h, cnt, v))
                cnt += 1
    return g, parent, n_exp


def _warmup():
    """Compile the numba kernel once (outside the timed plan() calls)."""
    c = np.ones((4, 4))
    _grid_search(c, np.array([0], np.int64), 15, 0.5)
    _grid_search(c, np.array([0, 1], np.int64), -1, 0.5)


def _static_lead(frame, p, reference=None):
    """Return (static, lead) bool masks over frame.agents.

    static: path-search obstacles; lead: the static vehicles in the ego's corridor (current-curvature arc,
    or the reference line with lead_corridor "reference"), a subset of static.
    """
    a = frame.agents
    n = len(a)
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    keep = a.scores >= p.score_thresh
    speed = np.linalg.norm(a.vel, axis=-1)
    top = a.mode_probs.argmax(1)
    fc = a.forecasts[np.arange(n), top, N_STEPS - 1]  # most likely position at 3 s
    fc_speed = np.linalg.norm(fc - a.xy, axis=-1) / (DT * N_STEPS)
    static = keep & (speed < p.static_speed) & (fc_speed < p.static_speed)
    virt = (frame.extra or {}).get("virtual_agents") if getattr(p, "ignore_virtual", False) else None
    if virt is not None and len(virt) == n:
        static = static & ~np.asarray(virt, bool)
    if p.lead_corridor == "reference" and reference is not None and len(reference) >= 2:
        lead = np.isin(a.labels, VEHICLE_IDS) & reference_corridor(
            a.xy, a.yaw, reference, p.lead_halfwidth, p.goal_max_dist, math.radians(p.lead_max_dyaw_deg)
        )
        return static, static & lead
    return static, static & _lead_mask(frame, p)


def _lead_mask(frame, p):
    """Mask vehicles in the ego's current corridor (arc of the current curvature) that are aligned with it."""
    a = frame.agents
    k_max = _k_max(p)
    kap = float(np.clip(frame.ego_yaw_rate / max(frame.ego_speed, 1.0), -k_max, k_max))
    x, y = a.xy[:, 0], a.xy[:, 1]
    if abs(kap) < 1e-4:
        lat, s, tang = np.abs(x), y, np.full(len(x), np.pi / 2)
    else:
        R = 1 / abs(kap)
        cx = -1 / kap
        px, py = x - cx, y
        ox, oy = -cx, 0.0
        lat = np.abs(np.hypot(px, py) - R)
        ang = np.arctan2(ox * py - oy * px, ox * px + oy * py) * np.sign(kap)
        s = R * ang
        tang = np.arctan2(py, px) + np.sign(kap) * np.pi / 2
    dyaw = np.abs((a.yaw - tang + np.pi) % (2 * np.pi) - np.pi)
    veh = np.isin(a.labels, VEHICLE_IDS)
    return veh & (s > 0) & (s < p.goal_max_dist) & (lat < p.lead_halfwidth) & (dyaw < math.radians(p.lead_max_dyaw_deg))


# ----------------------------------------------------------------------------------------------
# Static world
# ----------------------------------------------------------------------------------------------
class _World:
    """Planning grid with the static layers (drivable, obstacles, distance fields, cost). Row = +y, col = +x."""

    def __init__(self, frame: PerceptionFrame, p: AStarParams, reference=None):
        self.p = p
        r = self.res = p.res
        self.x0, self.y0 = -p.x_half, -p.y_back
        self.W = int(round(2 * p.x_half / r))
        self.H = int(round((p.y_back + p.y_front) / r))
        self.xs = self.x0 + (np.arange(self.W) + 0.5) * r
        self.ys = self.y0 + (np.arange(self.H) + 0.5) * r
        X, Y = np.meshgrid(self.xs, self.ys)
        self.X, self.Y = X, Y
        centres = np.stack([X, Y], -1)

        # drivable (closed) and lane lines, resampled from MAP_GRID
        drv = MAP_GRID.lookup(frame.drivable, centres, outside=False)
        if p.close_cells > 0:
            k = p.close_cells + 1
            pad = np.pad(drv, k, mode="edge")
            pad = ndimage.binary_closing(pad, np.ones((3, 3), bool), iterations=p.close_cells)
            drv = pad[k:-k, k:-k]
        self.drivable = drv
        divider = LANE_GRID.lookup(frame.lanes[0], centres, outside=False)
        contour = LANE_GRID.lookup(frame.lanes[2], centres, outside=False)

        # static obstacles and lead vehicles
        a = frame.agents
        static, lead = _static_lead(frame, p, reference)
        self.static, self.lead = static, lead
        self.n_static, self.n_lead = int(static.sum()), int(lead.sum())
        obs = np.zeros((self.H, self.W), bool)
        for i in np.flatnonzero(static & ~lead):
            self._raster_box(obs, a.xy[i], a.size[i], a.yaw[i])
        self.obstacles = obs

        # distance fields (m, measured to the cell boundary; negative inside)
        self.d_road = self._edt(drv)
        self.d_obs = self._edt(~obs)
        self.lane_clear = self._edt(drv & ~divider & ~contour)
        self.near_start = np.hypot(X, Y) <= p.start_free_radius

        # grid A* layers: point model. Obstacles: hard inflation = half width (+ margin). Road: UniAD's
        # mask is ~1 m off near kerbs, so the hard constraint is only "reference point on the road";
        # keeping the whole box inside the mask is the soft edge band.
        r_road = p.road_margin
        r_obs = ego_vehicle().width / 2 + p.obs_margin
        self.free = ((self.d_road >= r_road) & (self.d_obs >= r_obs)) | self.near_start
        soft = np.ones((self.H, self.W))
        if p.soft_obs_band > 0:
            soft += p.w_obs * np.clip(1 - (self.d_obs - r_obs) / p.soft_obs_band, 0, 1)
        if p.soft_edge_band > 0:
            soft += p.w_edge * np.clip(1 - (self.d_road - r_road) / p.soft_edge_band, 0, 1)
        soft += p.w_divider * divider
        self.soft = soft
        self.cost = np.where(self.free, soft, np.inf)
        self.start_rc = self.to_cell(np.zeros(2))

    # -- helpers --------------------------------------------------------------------------------
    def _edt(self, inside):
        """Distance (m) from each cell centre to the nearest cell outside `inside`, minus half a cell."""
        if not inside.any():
            return np.full(inside.shape, -self.res / 2)
        if inside.all():
            return np.full(inside.shape, 1e3)
        return ndimage.distance_transform_edt(inside) * self.res - self.res / 2

    def _raster_box(self, grid, c, size, yaw):
        """Mark the cells of the box (centre c, size (length, width), yaw) in `grid`, grown by half a cell."""
        l2 = max(size[0], 0.1) / 2 + self.res / 2
        w2 = max(size[1], 0.1) / 2 + self.res / 2
        rad = math.hypot(l2, w2)
        c0 = int(np.floor((c[0] - rad - self.x0) / self.res))
        c1 = int(np.floor((c[0] + rad - self.x0) / self.res)) + 1
        r0 = int(np.floor((c[1] - rad - self.y0) / self.res))
        r1 = int(np.floor((c[1] + rad - self.y0) / self.res)) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, self.W), min(r1, self.H)
        if c0 >= c1 or r0 >= r1:
            return
        dx = self.X[r0:r1, c0:c1] - c[0]
        dy = self.Y[r0:r1, c0:c1] - c[1]
        cs, sn = math.cos(yaw), math.sin(yaw)
        u = dx * cs + dy * sn
        v = -dx * sn + dy * cs
        grid[r0:r1, c0:c1] |= (np.abs(u) <= l2) & (np.abs(v) <= w2)

    def to_cell(self, xy):
        """(row, col) of the cells containing points xy (..., 2)."""
        xy = np.asarray(xy, float)
        c = np.floor((xy[..., 0] - self.x0) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.y0) / self.res).astype(int)
        return r, c

    def lookup(self, grid, xy, outside):
        """grid[r, c] at points xy (..., 2); `outside` for points off the grid."""
        r, c = self.to_cell(xy)
        ok = (r >= 0) & (r < self.H) & (c >= 0) & (c < self.W)
        out = np.full(r.shape, outside, dtype=grid.dtype)
        out[ok] = grid[r[ok], c[ok]]
        return out

    def flat(self, rc):
        """Flat cell index of (row, col)."""
        return int(rc[0]) * self.W + int(rc[1])

    def cell_xy(self, idx):
        """Cell centres (..., 2) of flat cell indices."""
        idx = np.asarray(idx)
        return np.stack([self.xs[idx % self.W], self.ys[idx // self.W]], -1)

    def points_free(self, pts):
        """Point model (grid A*): all points on free cells (start region always free)."""
        return bool(self.lookup(self.free, pts, outside=False).all())

    def segs_free(self, samples):
        """Point model: which sampled segments (J, M, 2) lie entirely on free cells, (J,) bool."""
        return self.lookup(self.free, samples, outside=False).all(-1)

    def set_reference(self, reference):
        """Set the distance field to the reference line (d_ref, m) and, if w_ref > 0, the soft guide cost.

        Used in shared-goal mode. The guide adds up to w_ref per metre at >= ref_band from the line;
        multipliers stay >= 1, so the octile heuristic stays admissible.
        """
        p = self.p
        line = np.asarray(reference, float)
        on = np.zeros((self.H, self.W), bool)
        if len(line) >= 2:
            dense, _ = resample(line, 0.5 * self.res)
            r, c = self.to_cell(dense)
            ok = (r >= 0) & (r < self.H) & (c >= 0) & (c < self.W)
            on[r[ok], c[ok]] = True
        self.d_ref = self._edt(~on) + self.res / 2 if on.any() else np.full(on.shape, np.inf)
        if p.w_ref > 0 and on.any():
            self.soft = self.soft + p.w_ref * np.clip(self.d_ref / max(p.ref_band, 1e-6), 0, 1)
            self.cost = np.where(self.free, self.soft, np.inf)


# ----------------------------------------------------------------------------------------------
# Goal selection
# ----------------------------------------------------------------------------------------------
def _lookahead(frame, p):
    """Own-goal ring radius L = v0 T + a_reach T^2 / 2 + goal_margin (T = 3 s), clipped (m)."""
    T = DT * N_STEPS
    v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
    return float(np.clip(v0 * T + 0.5 * p.a_reach * T * T + p.goal_margin, p.goal_min_dist, p.goal_max_dist))


def _select_goal(world: _World, frame, p):
    """Select the own goal cell from command + drivable mask (module docstring); (flat idx or None, info)."""
    L = _lookahead(frame, p)
    lab, _ = ndimage.label(world.free)  # 4-connected: A* does not cut corners
    sr, sc = world.start_rc
    reach = lab == lab[sr, sc]
    dist = np.hypot(world.X, world.Y)
    phi = np.arctan2(-world.X, world.Y)  # bearing from +y, + = left
    tmax = math.radians(p.turn_max_deg)
    for frac in p.goal_shrink:
        Lk = L * frac
        if Lk < 2 * p.start_free_radius:
            break
        cand = reach & (np.abs(dist - Lk) <= p.goal_ring) & (np.abs(phi) <= tmax) & ~world.near_start
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            continue
        ph = phi.ravel()[idx]
        if frame.command == 2:
            score = -np.abs(ph)
        else:
            sgn = 1.0 if frame.command == 1 else -1.0
            score = np.minimum(sgn * ph, tmax)
        sel = (score.max() - score) * Lk <= p.goal_window
        idx = idx[sel]
        best = idx[np.argmax(world.lane_clear.ravel()[idx])]
        return int(best), dict(L=L, L_used=Lk, goal=world.cell_xy(best).round(2).tolist())
    return None, dict(L=L)


def _reachable(world):
    """Free cells 4-connected to the start (A* does not cut corners)."""
    lab, _ = ndimage.label(world.free)
    sr, sc = world.start_rc
    return lab == lab[sr, sc]


def _snap_goal(world, goal, p):
    """Snap the shared goal to a goal cell.

    The goal's own cell if it is free and reachable, else the nearest reachable free cell within
    goal_snap_lat of the reference line (e.g. beside or before a parked car on the line; near the window
    edge if the goal lies outside the grid). Returns (flat idx, goal heading, info) or (None, None, info).
    """
    world.set_reference(goal.reference)
    cand = _reachable(world) & ~world.near_start & (world.d_ref <= p.goal_snap_lat)
    gxy = np.asarray(goal.xy, float)
    info = dict(goal_shared=gxy.round(2).tolist())
    if not cand.any() or not np.all(np.isfinite(gxy)):
        return None, None, info
    r, c = world.to_cell(gxy)
    if 0 <= r < world.H and 0 <= c < world.W and cand[r, c]:
        best = int(r * world.W + c)
    else:
        idx = np.flatnonzero(cand)
        d = np.hypot(world.X.ravel()[idx] - gxy[0], world.Y.ravel()[idx] - gxy[1])
        best = int(idx[np.argmin(d)])
    bxy = world.cell_xy(best)
    moved = float(np.hypot(*(bxy - gxy)))
    yaw = float(goal.yaw)
    if moved > world.res:  # heading of the reference line next to the moved goal
        line = np.asarray(goal.reference, float)
        j = int(np.argmin(np.linalg.norm(line - bxy, axis=1)))
        j = min(max(j, 1), len(line) - 1)
        d = line[j] - line[j - 1]
        if np.linalg.norm(d) > 1e-6:
            yaw = math.atan2(d[1], d[0])
    info.update(goal=bxy.round(2).tolist(), goal_moved=round(moved, 2))
    return best, yaw, info


# ----------------------------------------------------------------------------------------------
# Smoothing
# ----------------------------------------------------------------------------------------------
def _shortcut(pts, segs_ok, step):
    """Keep only the farthest visible waypoint from each kept waypoint.

    segs_ok(samples (J, M, 2)) -> (J,) bool tells which straight segments are collision-free.
    """
    n = len(pts)
    keep = [0]
    i = 0
    while i < n - 1:
        js = np.arange(i + 1, n)
        seg = pts[js] - pts[i]
        m = max(int(math.ceil(np.linalg.norm(seg, axis=1).max() / step)), 1)
        t = np.linspace(0, 1, m + 1)
        samples = pts[i] + t[None, :, None] * seg[:, None, :]  # (J, m+1, 2)
        ok = np.asarray(segs_ok(samples), bool)
        ok[0] = True
        j = js[np.flatnonzero(ok).max()]
        keep.append(j)
        i = j
    return pts[keep]


def _bspline(ctrl, n_eval):
    """Evaluate the clamped uniform B-spline (degree <= 3) of control polygon `ctrl` at n_eval points."""
    n = len(ctrl)
    k = min(3, n - 1)
    inner = np.linspace(0, 1, n - k + 1)
    knots = np.r_[np.zeros(k), inner, np.ones(k)]
    return BSpline(knots, ctrl, k)(np.linspace(0, 1, n_eval))


def _subsample(path, spacing):
    """Return points every `spacing` m of arclength along `path`, plus its end point."""
    s = arclength(path)
    q = np.r_[np.arange(0.0, s[-1], spacing), s[-1]]
    return np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], -1)


def _smooth(ctrl, valid, p, start_tangent=True, dense=None):
    """Smooth the polygon `ctrl` (starts at the ego); return (curve, how).

    Tries a B-spline of `ctrl` (with a start-tangent point), densified until `valid(curve)`; then a
    spline through the dense search path `dense` (stays close to it); else the unchanged polygon
    ("polyline").
    """
    ctrl = np.asarray(ctrl, float)
    orig = ctrl.copy()  # the shortcut polygon itself was collision-checked by the caller
    if start_tangent and p.start_tangent > 0 and len(ctrl) >= 2:
        far = np.linalg.norm(ctrl[1:], axis=1) > 1.5 * p.start_tangent
        if far.any():
            ctrl = np.vstack([ctrl[:1], [[0.0, p.start_tangent]], ctrl[1:][np.argmax(far) :]])
    if len(ctrl) < 3:
        return orig, "polyline"
    poly = ctrl
    for it in range(p.smooth_refine + 1):
        length = arclength(poly)[-1]
        curve = _bspline(poly, max(int(length / (0.5 * p.check_step)), 10))
        if valid(curve):
            return curve, "spline" if it == 0 else f"spline_refined{it}"
        mid = 0.5 * (poly[1:] + poly[:-1])
        new = np.empty((2 * len(poly) - 1, 2))
        new[0::2], new[1::2] = poly, mid
        poly = new
    if dense is not None and len(dense) >= 3 and arclength(dense)[-1] > 1.0:
        poly = _subsample(np.asarray(dense, float), p.dense_ctrl)
        if len(poly) >= 3:
            curve = _bspline(poly, max(int(arclength(poly)[-1] / (0.5 * p.check_step)), 10))
            if valid(curve):
                return curve, "spline_dense"
    return orig, "polyline"  # not `ctrl`: its inserted start-tangent segment was never checked


def _extend(path, length):
    """Extend the path straight along its final direction to at least `length` metres.

    Returns (path, extended?); the direction is taken over the last ~2 m of arclength.
    """
    s = arclength(path)
    if s[-1] >= length:
        return path, False
    if len(path) >= 2:
        j = np.searchsorted(s, max(s[-1] - 2.0, 0.0))
        j = min(j, len(path) - 2)
        d = path[-1] - path[j]
    else:
        d = np.array([0.0, 1.0])
    nd = np.linalg.norm(d)
    d = d / nd if nd > 1e-6 else np.array([0.0, 1.0])
    extra = length - s[-1] + 1.0
    return np.vstack([path, path[-1] + d * extra]), True


# ----------------------------------------------------------------------------------------------
# Path sources (geometry only; compose.PATH_SOURCES "astar", "hybrid_astar")
# ----------------------------------------------------------------------------------------------
STRAIGHT_PATH = np.stack([np.zeros(241), np.linspace(0, 60, 241)], 1)  # fallback: 60 m straight ahead


class AStarPath(PathSource):
    """Path source `astar`: grid A* on the static cost map + shortcut/B-spline smoothing (steps 1-3a).

    The search runs on an 8-connected grid of `res` m cells (AStarPathParams). The ego is a point that
    must stay on the drivable mask (road_margin) and off static obstacles inflated by half the ego width
    plus obs_margin; soft per-metre costs near obstacles (w_obs, soft_obs_band), near the road edge
    (w_edge, soft_edge_band), on lane dividers (w_divider) and, optionally, away from the reference line
    (w_ref) shape the path. Moving agents and lead vehicles are not part of the path search; they are
    left to the trajectory planner. The grid path is shortcut and smoothed with a B-spline that is
    collision-checked against the free grid.

    Goal: the shared goal (cplan.compose.shared_goal), snapped to a free reachable cell near its
    reference line (goal_snap_lat), or with goal=None the own goal from command and drivable mask
    (look-ahead ring, a_reach / goal_margin / goal_*). If no shared-goal cell is reachable, the own
    goal logic is used (info["goal_src"] = "own_fallback").

    PathResult.info keys include goal, expansions, smooth, n_static, n_lead, `path_static` (indices of
    the agents the path already avoids as static obstacles), path_len, ms and `fail` when ok=False (then
    the path is STRAIGHT_PATH, 60 m straight ahead). Exceptions during planning are caught and reported
    the same way.
    """

    name = "astar"
    Params = AStarPathParams

    def __init__(self, **overrides):
        """Create the path source and compile the numba search kernel.

        Args:
            **overrides: AStarPathParams field overrides.

        Raises:
            ValueError: If an override is not a field of the Params dataclass.
            ConfigurationError: If lead_corridor is not "arc" or "reference".
        """
        super().__init__(**overrides)
        if self.p.lead_corridor not in ("arc", "reference"):
            raise ConfigurationError(f"{self.name}: unknown lead_corridor {self.p.lead_corridor!r}")
        _warmup()  # numba compilation outside the timed plan() calls

    def plan_path(self, frame: PerceptionFrame, goal: Optional[Goal] = None) -> PathResult:
        """Plan a geometric path from the ego towards the shared goal or the own goal.

        Args:
            frame: Perception input of the current time step.
            goal: Shared goal (cplan.compose.shared_goal); None selects the own goal from the command and
                the drivable mask.

        Returns:
            PathResult whose path is a (P, 2) float array of (x, y) in metres starting at the ego (0, 0);
            ok=False with a 60 m straight path and info["fail"] if no path was found.
        """
        return self._plan(frame, goal)[0]

    def _plan(self, frame, goal=None):
        """Return (PathResult, ctx); ctx['world'] is the static world (None if building it failed)."""
        t0 = time.perf_counter()
        p = self.p
        info = dict(source=self.name, goal_mode="own" if goal is None else "shared")
        ctx = dict(world=None)
        try:
            world = _World(frame, p, None if goal is None else goal.reference)
            ctx["world"] = world
            info.update(
                n_static=world.n_static,
                n_lead=world.n_lead,
                path_static=np.flatnonzero(world.static & ~world.lead).tolist(),
            )
            th_goal = None
            if goal is None:
                gidx, ginfo = _select_goal(world, frame, p)
            else:
                gidx, th_goal, ginfo = _snap_goal(world, goal, p)
                if gidx is None:  # nothing reachable near the reference line: own goal logic
                    world.set_reference(np.zeros((0, 2)))
                    gidx, ginfo2 = _select_goal(world, frame, p)
                    ginfo.update(ginfo2, goal_src="own_fallback")
            info.update(ginfo)
            if gidx is None:
                return self._failed(info, "no_goal", t0), ctx
            path = self._search(world, frame, gidx, info, th_goal)
            if path is None:
                return self._failed(info, info.get("fail", "no_path"), t0), ctx
            path = np.asarray(path, float)
            info["path_len"] = round(float(arclength(path)[-1]), 2)
            info["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            return PathResult(path, True, info), ctx
        except Exception as e:  # noqa: BLE001
            return self._failed(info, f"exception: {e!r}", t0), ctx

    @staticmethod
    def _failed(info, reason, t0):
        info["fail"] = reason
        info["ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return PathResult(STRAIGHT_PATH.copy(), False, info)

    # -- grid A* ---------------------------------------------------------------------------------
    def _grid_path(self, world, goal):
        """Run grid A* from the ego cell to flat cell `goal`; (cell centres (P, 2) or None, expansions)."""
        start = world.flat(world.start_rc)
        g, parent, n_exp = _grid_search(world.cost, np.array([start], np.int64), goal, world.res)
        if not np.isfinite(g[goal]):
            return None, n_exp
        cells = [goal]
        while cells[-1] != start:
            cells.append(int(parent[cells[-1]]))
        pts = world.cell_xy(np.array(cells[::-1]))
        pts[0] = 0.0
        return pts, n_exp

    def _search(self, world, frame, goal, info, th_goal=None):
        """Search, shortcut and smooth to flat goal cell `goal`; the path (P, 2) or None (info['fail'])."""
        pts, n_exp = self._grid_path(world, goal)
        info["expansions"] = int(n_exp)
        if pts is None:
            info["fail"] = "astar_no_path"
            return None
        sc = _shortcut(pts, world.segs_free, self.p.check_step)
        info["n_shortcut"] = len(sc)
        path, how = _smooth(sc, lambda c: world.points_free(c), self.p, dense=pts)
        info["smooth"] = how
        return path


class HybridAStarPath(AStarPath):
    """Path source `hybrid_astar`: Hybrid A* over (x, y, theta) with arc primitives + smoothing (step 3b).

    Same static world and goal selection as AStarPath. Nodes are exact poses expanded by n_steer arcs of
    prim_length m with curvatures in [-k_max, k_max] (bicycle model, k_max = tan(max_steer) / wheelbase);
    a closed set of hyb_cell x hyb_cell m x heading_bin_deg cells prunes duplicates. Each primitive is
    checked with sampled footprint points of the exact ego box (fp_nl x fp_nw): the whole box must keep
    obs_margin from static obstacles and its centre line must stay on the drivable mask. Primitive cost =
    length x mean soft cost multiplier x (1 + w_steer |k| / k_max), plus w_steer_change per change of
    curvature. The heuristic is the holonomic-with-obstacles cost-to-go (Dijkstra from the goal disc over
    the grid A* cost map), weighted by h_weight.

    Goal test: within goal_tol of the goal cell and heading within heading_tol_deg of the goal heading
    (shared goal: the reference line's heading there; own goal: heading of the grid path entering it).
    After max_expansions the expanded pose with the lowest cost-to-go is used if it got at least
    2 start_free_radius away from the ego (info["hybrid"] = "partial"); otherwise the smoothed grid A*
    path is returned (info["hybrid"] = "fallback_grid"). The pose chain is shortcut (footprint-checked)
    and B-spline smoothed; if no spline passes, the raw arc samples are used (info["smooth"] = "raw_arcs").
    """

    name = "hybrid_astar"
    Params = HybridAStarPathParams

    def __init__(self, **overrides):
        """Create the path source and build primitives and footprint for the active vehicle.

        Args:
            **overrides: HybridAStarPathParams field overrides.

        Raises:
            ValueError: If an override is not a field of the Params dataclass.
            ConfigurationError: If lead_corridor is not "arc" or "reference".
        """
        super().__init__(**overrides)
        self._geometry()

    def _geometry(self):
        """Build motion primitives (bicycle k_max) and footprint samples for the active vehicle.

        Rebuilt when the vehicle changes (planners may be constructed outside cplan.vehicle.use_ego_vehicle).
        """
        p = self.p
        veh = ego_vehicle()
        if getattr(self, "_veh", None) == veh:
            return
        self._veh = veh
        self.k_max = _k_max(p)
        self.kappas = np.linspace(-self.k_max, self.k_max, p.n_steer) if p.n_steer > 1 else np.zeros(1)
        n_sub = max(int(math.ceil(p.prim_length / p.substep)), 1)
        s = p.prim_length * np.arange(1, n_sub + 1) / n_sub
        # local arc samples (K, S): dx, dy along heading 0 = local +x
        ks = self.kappas[:, None]
        small = np.abs(ks) < 1e-9
        ksafe = np.where(small, 1.0, ks)
        self.prim_dx = np.where(small, s, np.sin(ks * s) / ksafe)
        self.prim_dy = np.where(small, 0.0, (1 - np.cos(ks * s)) / ksafe)
        self.prim_dth = ks * s
        ls = np.linspace(-veh.length / 2, veh.length / 2, p.fp_nl) + veh.centre_offset
        ws = np.linspace(-veh.width / 2, veh.width / 2, p.fp_nw)
        Lm, Wm = np.meshgrid(ls, ws, indexing="ij")
        self.fp_l, self.fp_w = Lm.ravel(), Wm.ravel()
        self.fp_axis = np.abs(self.fp_w) < 1e-9  # centre-line points: checked against the road mask

    def _poses_ok(self, world, x, y, th):
        """Check the footprint at poses (x, y, th) of any shape (...); bool (...), True = collision-free."""
        c, s = np.cos(th)[..., None], np.sin(th)[..., None]
        px = x[..., None] + self.fp_l * c - self.fp_w * s
        py = y[..., None] + self.fp_l * s + self.fp_w * c
        pts = np.stack([px, py], -1)
        d_obs = world.lookup(world.d_obs, pts, outside=-1.0)
        d_road = world.lookup(world.d_road, pts, outside=-1.0)
        # whole box vs static obstacles; box centre line vs the drivable mask (mask noise ~1 m, the
        # box-inside-mask preference is the soft edge cost)
        ok = (d_obs >= self.p.obs_margin).all(-1) & (d_road[..., self.fp_axis] >= self.p.road_margin).all(-1)
        return ok | (np.hypot(x, y) <= self.p.start_free_radius)

    def _segs_ok(self, world, samples):
        """Check straight segments (J, M, 2) driven with heading along the segment; (J,) bool."""
        d = samples[:, -1] - samples[:, 0]
        th = np.broadcast_to(np.arctan2(d[:, 1], d[:, 0])[:, None], samples.shape[:2])
        return self._poses_ok(world, samples[..., 0], samples[..., 1], th).all(-1)

    def _path_ok(self, world, curve):
        """Check the footprint along a dense curve (P, 2) driven with heading along its tangent."""
        d = np.gradient(curve, axis=0)
        th = np.arctan2(d[:, 1], d[:, 0])
        return bool(self._poses_ok(world, curve[:, 0], curve[:, 1], th).all())

    def _search(self, world, frame, goal, info, th_goal=None):
        p = self.p
        self._geometry()
        # holonomic-with-obstacles heuristic: Dijkstra from the goal disc
        gx, gy = world.cell_xy(goal)
        disc = world.free & (np.hypot(world.X - gx, world.Y - gy) <= p.goal_tol)
        disc.flat[goal] = True
        h_grid, parent, _ = _grid_search(world.cost, np.flatnonzero(disc).astype(np.int64), -1, world.res)
        start = world.flat(world.start_rc)
        if not np.isfinite(h_grid[start]):
            info["fail"] = "goal_unreachable"
            return None
        # grid path start -> goal (fallback and own-goal heading)
        cells = [start]
        while parent[cells[-1]] >= 0:
            cells.append(int(parent[cells[-1]]))
        gpath = world.cell_xy(np.array(cells))
        gpath[0] = 0.0
        if th_goal is None:
            sg = arclength(gpath)
            j = np.searchsorted(sg, max(sg[-1] - 5.0, 0.0))
            j = min(j, len(gpath) - 2) if len(gpath) >= 2 else 0
            dvec = gpath[-1] - gpath[j] if len(gpath) >= 2 else np.array([gx, gy])
            th_goal = math.atan2(dvec[1], dvec[0]) if np.linalg.norm(dvec) > 1e-6 else math.atan2(gy, gx)
        h_grid = h_grid.reshape(world.H, world.W)

        res = self._hybrid(world, h_grid, np.array([gx, gy]), th_goal, info)
        if res is None:
            info["hybrid"] = "fallback_grid"
            sc = _shortcut(gpath, world.segs_free, p.check_step)
            path, how = _smooth(sc, lambda c: world.points_free(c), p, dense=gpath)
            info["smooth"] = how
            return path
        nodes, raw = res
        # shortcut the pose chain (visibility checked with the exact footprint), then B-spline
        sc = _shortcut(nodes, lambda S: self._segs_ok(world, S), p.check_step)
        info["n_shortcut"] = len(sc)
        path, how = _smooth(sc, lambda c: self._path_ok(world, c), p, dense=raw)
        if how == "polyline":
            path, how = raw, "raw_arcs"
        info["smooth"] = how
        return path

    def _hybrid(self, world, h_grid, goal_xy, th_goal, info):
        """Run the Hybrid A* search; (pose chain (N, 2), dense arc samples (M, 2)) or None."""
        p = self.p
        nb = max(int(round(360.0 / p.heading_bin_deg)), 1)
        cx0, cy0 = -p.x_half, -p.y_back
        ncx = int(math.ceil(2 * p.x_half / p.hyb_cell))
        ncy = int(math.ceil((p.y_back + p.y_front) / p.hyb_cell))
        closed = np.zeros((ncy, ncx, nb), bool)
        best_g = np.full((ncy, ncx, nb), np.inf)
        h_inf = 2 * (p.y_front + p.y_back + 2 * p.x_half)  # cost-to-go where the grid has none
        htol = math.radians(p.heading_tol_deg)

        def key(x, y, th):
            ix = int((x - cx0) // p.hyb_cell)
            iy = int((y - cy0) // p.hyb_cell)
            it = int(((th % (2 * math.pi)) / (2 * math.pi)) * nb) % nb
            return iy, ix, it

        def heur(x, y):
            r = int((y - world.y0) // world.res)
            c = int((x - world.x0) // world.res)
            if 0 <= r < world.H and 0 <= c < world.W and np.isfinite(h_grid[r, c]):
                return float(h_grid[r, c])
            return h_inf + math.hypot(x - goal_xy[0], y - goal_xy[1])

        # node storage
        X, Y, TH, G, PAR, PRIM, HH = [0.0], [0.0], [math.pi / 2], [0.0], [-1], [-1], []
        HH.append(heur(0.0, 0.0))
        heap = [(p.h_weight * HH[0], 0, 0)]
        cnt = 1
        best_g[key(0.0, 0.0, math.pi / 2)] = 0.0
        n_exp, found = 0, -1
        best_node, best_h = 0, HH[0]
        K = len(self.kappas)
        while heap and n_exp < p.max_expansions:
            _, _, u = heapq.heappop(heap)
            ku = key(X[u], Y[u], TH[u])
            if closed[ku]:
                continue
            closed[ku] = True
            n_exp += 1
            if HH[u] < best_h:
                best_node, best_h = u, HH[u]
            dth = abs((TH[u] - th_goal + math.pi) % (2 * math.pi) - math.pi)
            if math.hypot(X[u] - goal_xy[0], Y[u] - goal_xy[1]) <= p.goal_tol and dth <= htol:
                found = u
                break
            # children: all primitives at once
            c, s = math.cos(TH[u]), math.sin(TH[u])
            xs = X[u] + self.prim_dx * c - self.prim_dy * s  # (K, S)
            ys = Y[u] + self.prim_dx * s + self.prim_dy * c
            ths = TH[u] + self.prim_dth
            ok = self._poses_ok(world, xs, ys, ths).all(1)
            mult = world.lookup(world.soft, np.stack([xs, ys], -1), outside=1e3).mean(1)
            for k in range(K):
                if not ok[k]:
                    continue
                xk, yk, tk = float(xs[k, -1]), float(ys[k, -1]), float(ths[k, -1])
                kk = key(xk, yk, tk)
                if kk[0] < 0 or kk[0] >= ncy or kk[1] < 0 or kk[1] >= ncx or closed[kk]:
                    continue
                kap = abs(self.kappas[k]) / self.k_max if self.k_max > 0 else 0.0
                step = p.prim_length * float(mult[k]) * (1 + p.w_steer * kap)
                if PRIM[u] >= 0:
                    step += p.w_steer_change * abs(self.kappas[k] - self.kappas[PRIM[u]]) / max(2 * self.k_max, 1e-9)
                ng = G[u] + step
                if ng >= best_g[kk]:
                    continue
                best_g[kk] = ng
                hk = heur(xk, yk)
                X.append(xk)
                Y.append(yk)
                TH.append(tk)
                G.append(ng)
                PAR.append(u)
                PRIM.append(k)
                HH.append(hk)
                heapq.heappush(heap, (ng + p.h_weight * hk, cnt, len(X) - 1))
                cnt += 1
        info["expansions"] = n_exp
        if found >= 0:
            info["hybrid"] = "goal"
            end = found
        else:
            # partial: closest expanded pose by cost-to-go, if it made real progress
            if best_node == 0 or math.hypot(X[best_node], Y[best_node]) < p.start_free_radius * 2:
                return None
            info["hybrid"] = "partial"
            end = best_node
        chain = [end]
        while PAR[chain[-1]] >= 0:
            chain.append(PAR[chain[-1]])
        chain = chain[::-1]
        nodes = np.array([[X[i], Y[i]] for i in chain])
        raw = [nodes[:1]]
        for i in chain[1:]:
            u, k = PAR[i], PRIM[i]
            c, s = math.cos(TH[u]), math.sin(TH[u])
            raw.append(
                np.stack(
                    [
                        X[u] + self.prim_dx[k] * c - self.prim_dy[k] * s,
                        Y[u] + self.prim_dx[k] * s + self.prim_dy[k] * c,
                    ],
                    1,
                )
            )
        return nodes, np.concatenate(raw)


# ----------------------------------------------------------------------------------------------
# Stand-alone planners (REGISTRY "astar", "hybrid_astar") = own-goal path source + speed step 4
# ----------------------------------------------------------------------------------------------
class AStarPlanner(Planner):
    """Stand-alone planner `astar`: AStarPath with its own goal + speed profile with s-t check.

    The path (see AStarPath) is extended straight to the distance reachable in 3 s and timed with
    cplan.speed.plan_along_path (v_max, a_lat_max, a_max, b_max, b_emergency, min_clearance; AStarParams),
    which lowers the speed cap or stops earlier until the trajectory clears the predicted agents
    (cplan.collision.CollisionChecker with col_modes / col_min_mode_prob / col_n_circles). Static
    infrastructure (path_only_classes) that the path search already avoids is left out of that check.

    Fallbacks: if the path search fails or raises, the 60 m straight path is timed the same way; if that
    fails too, the plan brakes straight ahead at b_max. info["fallback"] gives the reason.
    """

    name = "astar"
    Params = AStarParams
    PathCls = AStarPath

    def __init__(self, **overrides):
        """Create the planner and its path source from the path fields of the params.

        Args:
            **overrides: Params field overrides (path and speed fields).

        Raises:
            ValueError: If an override is not a field of the Params dataclass.
            ConfigurationError: If lead_corridor is not "arc" or "reference".
        """
        super().__init__(**overrides)
        path_fields = {f.name for f in fields(self.PathCls.Params)}
        self.path = self.PathCls(**{k: v for k, v in asdict(self.p).items() if k in path_fields})

    def _speed_params(self) -> SpeedParams:
        """Build cplan.speed.SpeedParams from the planner's speed fields."""
        p = self.p
        return SpeedParams(
            v_max=p.v_max,
            a_lat_max=p.a_lat_max,
            a_max=p.a_max,
            b_max=p.b_max,
            b_emergency=p.b_emergency,
            ds=p.ds,
            min_clearance=p.min_clearance,
        )

    def _checker(self, frame, exclude=None):
        """Build the speed-profile checker; `exclude` masks agents handled by the path search only."""
        p = self.p
        if exclude is not None and exclude.any():
            a = frame.agents
            k = ~exclude
            frame = replace(
                frame,
                agents=Agents(
                    a.xy[k], a.size[k], a.yaw[k], a.vel[k], a.labels[k], a.scores[k], a.forecasts[k], a.mode_probs[k]
                ),
            )
        return CollisionChecker(
            frame,
            CollisionParams(
                score_thresh=p.score_thresh,
                modes=p.col_modes,
                min_mode_prob=p.col_min_mode_prob,
                n_circles=p.col_n_circles,
            ),
        )

    def _finish(self, path, frame, checker, info):
        """Extend the path to the 3 s reach and time it with the speed profile; (N_STEPS, 2) waypoints."""
        p = self.p
        T = DT * N_STEPS
        need = max(frame.ego_speed, 0.0) * T + 0.5 * p.a_max * T * T + 2.0
        path, extended = _extend(np.asarray(path, float), need)
        traj, sinfo = plan_along_path(path, frame.ego_speed, checker, self._speed_params(), T_QUERY)
        info.update(
            speed=sinfo.get("mode"),
            v_cap=sinfo.get("v_cap"),
            stop_s=sinfo.get("stop_s"),
            extended=extended,
            path_len=round(float(arclength(path)[-1]), 2),
        )
        return traj

    def _fallback(self, frame, checker, info, reason):
        """Plan the straight path with the speed profile; if that fails too, brake at b_max straight ahead."""
        info["fallback"] = reason
        try:
            if checker is None:
                checker = self._checker(frame)
            traj = self._finish(STRAIGHT_PATH, frame, checker, info)
            if np.all(np.isfinite(traj)) and traj.shape == (N_STEPS, 2):
                return PlanOutput(traj, info)
        except Exception as e:  # noqa: BLE001
            info["fallback2"] = repr(e)
        v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
        t = np.minimum(T_QUERY, v0 / self.p.b_max)
        y = v0 * t - 0.5 * self.p.b_max * t**2
        return PlanOutput(np.stack([np.zeros(N_STEPS), y], 1), info)

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan the own-goal path, then the speed profile along it.

        Args:
            frame: Perception input of the current time step.

        Returns:
            PlanOutput with traj a (N_STEPS, 2) float array of (x, y) in metres at t = 0.5 ... 3 s; info
            holds the path source's diagnostics plus speed, v_cap, stop_s, extended, path_len, ms and,
            when a fallback was used, fallback.
        """
        t0 = time.perf_counter()
        info = dict(planner=self.name)
        checker = None
        try:
            res, ctx = self.path._plan(frame, None)
            info.update({k: v for k, v in res.info.items() if k not in ("source", "goal_mode", "ms", "path_len")})
            world = ctx["world"]
            if world is not None:
                infra = (
                    np.isin(frame.agents.labels, self.p.path_only_classes) if len(frame.agents) else np.zeros(0, bool)
                )
                checker = self._checker(frame, exclude=world.static & infra)
            if not res.ok:
                return self._fallback(frame, checker, info, info["fail"])
            traj = self._finish(res.path, frame, checker, info)
            info["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            return PlanOutput(traj, info)
        except Exception as e:  # noqa: BLE001
            return self._fallback(frame, checker, info, f"exception: {e!r}")


class HybridAStarPlanner(AStarPlanner):
    """Stand-alone planner `hybrid_astar`: HybridAStarPath with its own goal + speed profile with s-t check.

    Identical to AStarPlanner except for the path source (HybridAStarParams).
    """

    name = "hybrid_astar"
    Params = HybridAStarParams
    PathCls = HybridAStarPath
