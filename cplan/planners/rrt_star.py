"""RRT* path planner, as a path source and as a stand-alone planner with a speed profile.

The global path planner -> local trajectory planner split of cplan.compose applies here:

- [`RRTStarPath`][cplan.planners.rrt_star.RRTStarPath]: path source (cplan.compose `"rrt_star"`): steps 1-4, geometry
  only; RRTStarPathParams.
- [`RRTStarPlanner`][cplan.planners.rrt_star.RRTStarPlanner]: stand-alone planner (REGISTRY `"rrt_star"`) =
  RRTStarPath with its own goal + step 5; RRTStarParams.

Shared goal (compose.shared_goal, goal_mode "shared") replaces step 2: the map reference line up
to the goal is the guide (sampling band; ref_guide=False: straight ego -> goal), the drivable mask
is trusted if the line stays on it for drv_min_reliable of the needed length, and a goal that is
not free or not connected to the ego (8-neighbour) is moved as in step 2 (back along the line in
1 m steps, sideways up to 3 m). The in-lane look-ahead of step 1 is the goal's look-ahead.

Pipeline per frame:

1. Free space: UniAD's drivable mask minus *static* obstacles (tracked objects of any
   class slower than `static_speed`) at the current time, on a 0.256 m grid (MAP_GRID / 2).
   The ego is planned as a point (its reference point); obstacles are inflated by the radius of
   one of the ego's 3 covering circles (a tighter version of the circumscribed-radius inflation)
   plus a margin; the drivable mask is eroded by
   `drv_margin`. Footprint (cplan.vehicle.ego_vehicle()): the circle radius comes from the active
   vehicle; `ego_check="point"` (default, nuScenes: the reference point is 0.5 m behind the box centre,
   i.e. about the middle circle) checks the reference point only; `ego_check="circles"` checks the
   centres of all 3 covering circles along the edge / path heading (for a reference point far from the
   box centre, e.g. nuPlan's rear axle 1.46 m behind it with the box 4.05 m ahead). Goal cells are
   always checked at the reference point. Moving agents are left to the speed profile, and so
   are stopped vehicles in the ego's lane ahead (yield_in_lane; queue members: wait behind them,
   do not overtake).
   Near the ego the margins ramp up from zero over `root_relax_radius`, so a tight start
   (or a drivable mask that clips the ego) does not make the problem infeasible.
2. Goal from command + drivable mask (no HD map, no centerlines): a family of
   "straight - arc - straight" primitives (curvature up to 1/R_min, heading change up to 120 deg)
   is scored by how far it stays on (eroded) drivable area, whether its lateral offset at the
   expected 3 s distance matches UniAD's command definition (x <= -2 m left, x >= 2 m right,
   |x| < 2 m straight, as UniAD labels its planning commands), total heading change and road-edge
   proximity. The goal is the best primitive's point at the lookahead distance
   `L = v0*T + a_reach*T^2/2 + margin` (enough for 3 s of driving), moved to the nearest free spot if an
   obstacle sits on it. The primitive is also the "guide" for biased sampling.
3. RRT*: samples = goal bias + Gaussian band around the guide + uniform box around
   it; steer by `step`; choose-best-parent and rewire within r = min(gamma sqrt(log n / n), r_max).
   Edge cost = length weighted by a road-edge / obstacle proximity cost map + `w_turn` * |heading
   change|; edges must respect the minimum turning radius (|dpsi| <= len / R_min; at the root
   the chord of an arc from the ego heading, |dpsi| <= asin(len / 2 R_min)). Core loop in numba
   (brute-force nearest neighbour; JIT warmed up in `__init__`, not per frame). Sampling is seeded
   from `seed` and a CRC32 of the frame token, so a frame always gets the same tree.
4. Smoothing: greedy shortcutting (collision check + corners must be roundable with
   R_min), then a cubic smoothing spline that leaves the ego along its heading (phantom points
   behind the ego), kept only if it stays in free space (else less smoothing, else Chaikin).
5. Speed (stand-alone planner only): cplan.speed.plan_along_path (speed + curve limit, forward/backward
   passes, then the s-t style search against moving agents' forecasts). Desired speed = current
   speed (no speed limits are known) with a floor `v_des_min`. The checker sees a preprocessed
   copy of the agents (wide boxes such as barriers get circles along their long side; agents
   behind the ego in its lane and static obstacles already avoided by the path are ignored). If
   the path ends early (blocked), the profile stops at the path end.

Never crashes. Path source: any failure -> PathResult(ok=False) with a 60 m straight path and
info['fail']. Stand-alone planner: an exception -> straight-ahead braking at b_max, info['fallback'].
Invalid options (unknown ego_check / lead_corridor / speed_target) raise ConfigurationError at construction.

Conventions: the planning frame of cplan.interface (x right, y forward, metres; yaw in rad from +x,
so straight ahead is pi/2); times in seconds. Grid rows run along +y, columns along +x. Stand-alone
plans are N_STEPS = 6 waypoints at DT = 0.5 s steps, t = 0.5 ... 3 s. Footprint and turning radius
come from the active vehicle (cplan.vehicle).
"""

import time
import zlib
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.interpolate import splev, splprep
from scipy.ndimage import distance_transform_edt

try:
    from skimage.morphology import remove_small_holes
except ImportError:  # nuPlan venv has no scikit-image: identical scipy implementation (connectivity 1)
    from scipy import ndimage as _ndi

    def remove_small_holes(ar, area_threshold=64, connectivity=1):
        """Same as skimage.morphology.remove_small_holes (0.19): fill background components < area_threshold."""
        inv = ~np.asarray(ar, bool)
        ccs, _ = _ndi.label(inv, _ndi.generate_binary_structure(inv.ndim, connectivity))
        too_small = np.bincount(ccs.ravel()) < area_threshold
        too_small[0] = False
        inv[too_small[ccs]] = False
        return ~inv


from ..collision import CollisionChecker, CollisionParams
from ..compose import Goal, PathResult, PathSource, reference_corridor
from ..interface import DT, HORIZON, MAP_GRID, N_STEPS, VEHICLE_IDS, Agents, Grid, PerceptionFrame, PlanOutput
from ..speed import SpeedParams, arclength, curvature, plan_along_path, resample, speed_profile, time_parametrize
from ..vehicle import ego_vehicle, kinematic
from .base import ConfigurationError, Params, Planner

FINE = Grid(half=MAP_GRID.half, res=MAP_GRID.res / 2, n=2 * MAP_GRID.n)  # 400 x 400, aligned with MAP_GRID
N_EGO_CIRCLES = 3  # covering-circle model of the inflation (nuScenes Zoe: radius 1.15 m)
R_MIN_TURN_NOMINAL = 5.0  # m, turning radius when neither the params nor the vehicle give one (Zoe ~5.3 m)
_NO_OFFSETS = np.zeros(0)  # ego_check "point": the reference point only


def _ego_offsets():
    """Covering-circle centres ahead of the reference point along the heading (m), active vehicle."""
    v = ego_vehicle()
    return v.centre_offset + ((np.arange(N_EGO_CIRCLES) * 2 + 1) / (2 * N_EGO_CIRCLES) - 0.5) * v.length


@dataclass
class RRTStarPathParams(Params):
    """Parameters of the path source `rrt_star` (geometry only).

    The stand-alone planner `rrt_star` adds the speed fields (RRTStarParams). Distances in metres.

    Attributes:
        seed: RNG seed, combined with a CRC32 of the frame token, so a frame always gets the same tree.
        inflate: Obstacle inflation (m). None: the radius of the active vehicle's 3 covering circles plus
            inflate_margin.
        inflate_margin: Margin (m) added to the covering-circle radius when inflate is None.
        ego_check: "point" checks the reference point only (suits a reference point near the box centre, as
            on nuScenes); "circles" checks the 3 covering-circle centres along the edge / path heading (for a
            reference point far from the box centre, e.g. a rear axle). Other values raise ConfigurationError.
        drv_margin: Required distance (m) of the checked points from non-drivable cells.
        drv_fill_holes: Holes in the predicted drivable mask up to this area (m^2) are filled as segmentation
            noise; 0 disables it.
        static_speed: Agents slower than this (m/s) are static obstacles in the tree's free space.
        obs_score_thresh: Minimum track score of static obstacles.
        yield_in_lane: If True, stopped vehicles in the ego's lane ahead are left to the speed profile
            instead of being obstacles in the tree (wait behind them, do not overtake).
        lane_half_width: Half lane width (m) of the in-lane test (also used for ignore_behind).
        lead_corridor: In-lane test: "straight" (|x| < lane_half_width and 0 < y < look-ahead in the ego
            frame) or "reference" (within lane_half_width of the shared goal's reference line and ahead
            along it, e.g. the nuPlan route centreline). Without a reference the straight test is used.
            Other values raise ConfigurationError.
        ignore_virtual: If True, boxes flagged in frame.extra["virtual_agents"] (nuPlan red-light boxes)
            are not tree obstacles; the speed profile still stops for them.
        root_relax_radius: Distance (m) from the ego over which the drivable and obstacle margins ramp up
            linearly from 0, so a tight start does not make planning infeasible.
        root_free_radius: Radius (m) around the ego that is always free.
        drv_min_reliable: If the best guide stays on the drivable mask for less than this fraction of the
            needed length, the drivable mask is ignored for this frame.
        a_reach: Acceleration (m/s^2) of the maximum 3 s reach v0 T + a_reach T^2 / 2; also the upper clip
            of the ego acceleration for the expected 3 s distance.
        b_s3: Deceleration clip (m/s^2) of the ego acceleration for the expected 3 s distance.
        goal_margin: Distance (m) added to the maximum 3 s reach for the look-ahead L.
        goal_min_dist: Lower clip (m) of the look-ahead L.
        goal_max_dist: Upper clip (m) of the look-ahead L (the map covers +-51.2 m).
        cmd_lat: Lateral offset threshold (m) of the command test at the expected 3 s distance.
        s3_min: Minimum expected 3 s distance (m) assumed for the command test.
        r_min_turn: Minimum turning radius (m) of the reference point's path. None: the active vehicle's
            turn_radius, else the nominal default R_MIN_TURN_NOMINAL (5.0 m).
        w_goal_free: Guide score weight of 1 - (fraction of the look-ahead on drivable area).
        w_goal_cmd: Guide score weight per metre of command violation at the 3 s distance.
        w_goal_heading: Guide score weight per rad of total heading change.
        w_goal_edge: Guide score weight of the mean edge / obstacle proximity cost along the guide.
        ref_guide: Shared goal: if True the reference line up to the goal is the sampling guide, else the
            straight segment ego -> goal.
        n_iter: Number of samples (bounds the tree size).
        step: Steer distance (m).
        r_near_max: Cap (m) of the RRT* neighbour radius.
        goal_radius: Tree nodes this close (m) to the goal reach it; also sets the spread of goal samples.
        goal_bias: Fraction of samples drawn around the goal.
        guide_bias: Fraction of samples drawn in a Gaussian band around the guide.
        guide_sigma: Lateral standard deviation (m) of the guide samples.
        sample_margin: Margin (m) of the uniform-sampling box around guide, goal and ego.
        w_turn: Edge cost (m) per rad of heading change.
        max_turn: Cap (rad) of the heading change per edge (and per shortcut corner).
        w_edge: Cost-map weight of road-edge proximity.
        edge_cap: Road-edge distance (m) beyond which there is no edge penalty.
        w_obs: Cost-map weight of static-obstacle proximity.
        obs_cap: Distance (m) beyond `inflate` without obstacle penalty.
        check_ds: Collision-check spacing (m) along edges.
        smooth_ds: Resampling step (m) of the shortcut path before the spline.
        spline_sigma: Smoothing-spline tolerance (m) per point.
    """

    seed: int = 0  # RNG seed, combined with a stable hash of the frame token
    # --- free space ---
    # m, obstacle inflation; None: radius of the active vehicle's 3 covering circles + inflate_margin
    # (nuScenes Zoe 1.15 + 0.2 = 1.35 m)
    inflate: Optional[float] = None
    inflate_margin: float = 0.2  # m, see inflate
    # "point": reference point only (nuScenes); "circles": the 3 covering-circle centres along the heading
    # (needed when the reference point is far from the box centre)
    ego_check: str = "point"
    drv_margin: float = 0.5  # m, required distance of the ego point from non-drivable cells
    # m^2, holes in the predicted drivable mask up to this area are segmentation noise and filled
    # (a traffic island is larger)
    drv_fill_holes: float = 4.0
    static_speed: float = 0.5  # m/s, agents slower than this are static obstacles in the tree
    obs_score_thresh: float = 0.3  # track score for static obstacles (same as CollisionParams)
    yield_in_lane: bool = True  # stopped vehicles in the ego lane ahead -> speed profile, not tree
    lane_half_width: float = 1.75  # m, half of a 3.5 m lane, for the in-lane test
    # in-lane test: "straight" (|x| < lane_half_width ahead in the ego frame, nuScenes); "reference": within
    # lane_half_width of the shared goal's reference line (nuPlan: route centreline) and ahead along it
    # (curved lanes); without a reference: "straight"
    lead_corridor: str = "straight"
    # nuPlan: red-light boxes (frame.extra['virtual_agents']) are no tree obstacles (a row of such boxes
    # blocks the front circle at a stop line -> no tree path); the speed profile still stops for them
    ignore_virtual: bool = False
    # m, margins ramp up linearly from 0 at the ego to full here (the ego is where it is; a tight start
    # must not make planning infeasible)
    root_relax_radius: float = 4.0
    root_free_radius: float = 1.0  # m, always free around the ego point (nothing can be there)
    # if the best guide stays on drivable for < this fraction of the needed length, the drivable mask is
    # ignored for this frame
    drv_min_reliable: float = 0.5
    # --- goal from command + drivable (no HD map); own goal unless noted ---
    a_reach: float = 2.0  # m/s^2, max 3 s reach v0*T + a_reach*T^2/2 (also the accel clip for the 3 s distance)
    b_s3: float = 4.0  # m/s^2, ego deceleration clip for the expected 3 s distance
    goal_margin: float = 5.0  # m beyond the max 3 s reach
    goal_min_dist: float = 10.0  # m, clip of the look-ahead L
    goal_max_dist: float = 50.0  # m (map covers +-51.2 m)
    cmd_lat: float = 2.0  # m, UniAD's command threshold on the 3 s lateral offset
    s3_min: float = 5.0  # m, minimum distance assumed for the command test
    # m, minimum turning radius; None: the active vehicle's turn_radius (nuPlan Pacifica 6.05 m), else
    # R_MIN_TURN_NOMINAL 5.0 (nuScenes, Renault Zoe ~5.3 m)
    r_min_turn: Optional[float] = None
    w_goal_free: float = 10.0  # guide score: 1 - fraction of the lookahead on drivable
    w_goal_cmd: float = 2.0  # guide score: per m of command violation at the 3 s distance
    w_goal_heading: float = 0.5  # guide score: per rad of total heading change
    w_goal_edge: float = 1.0  # guide score: mean edge-proximity cost along the guide
    # shared goal: the reference line (up to the goal) is the sampling guide; False: straight segment ego -> goal
    ref_guide: bool = True
    # --- RRT* ---
    n_iter: int = 2000  # samples (tree size bound)
    step: float = 3.0  # m, steer distance
    r_near_max: float = 6.0  # m, cap of the RRT* neighbour radius
    goal_radius: float = 2.0  # m, tree nodes this close to the goal reach it
    goal_bias: float = 0.1  # fraction of samples at the goal
    guide_bias: float = 0.5  # fraction of samples near the guide primitive
    guide_sigma: float = 2.0  # m, lateral std of guide samples
    sample_margin: float = 6.0  # m, uniform-sampling box around guide and ego
    w_turn: float = 2.0  # m of cost per rad of heading change (sharp-turn penalty)
    max_turn: float = np.pi / 3  # rad, cap of the per-edge heading change
    w_edge: float = 1.0  # cost-map weight: proximity to the road edge
    edge_cap: float = 1.75  # m, road-edge distance beyond which there is no penalty
    w_obs: float = 1.0  # cost-map weight: proximity to static obstacles
    obs_cap: float = 1.0  # m beyond `inflate` without penalty
    check_ds: float = 0.2  # m, collision check spacing along edges
    # --- smoothing ---
    smooth_ds: float = 2.0  # m, densify the shortcut path before the spline
    spline_sigma: float = 0.3  # m, smoothing spline tolerance per point


@dataclass
class _SpeedFields(Params):
    """Speed-step fields of the stand-alone planner (step 5), see cplan.speed.SpeedParams.

    Attributes:
        v_max: Maximum speed (m/s).
        a_lat_max: Lateral acceleration limit (m/s^2) for the curve speed limit.
        a_max: Maximum longitudinal acceleration (m/s^2); also sets the 3 s reach the path must cover.
        b_max: Comfortable braking deceleration (m/s^2); also the exception fallback's deceleration.
        b_emergency: Braking deceleration (m/s^2) allowed to stop for obstacles or at a blocked path end.
        min_clearance: Required clearance (m) to predicted agents.
        col_score_thresh: Track score threshold of the collision checker (cplan.collision.CollisionParams).
        col_modes: Forecast modes checked (CollisionParams.modes).
        col_n_circles: Circles per box, ego and agents (CollisionParams.n_circles).
        col_swap_wide: If True, boxes wider than long (barriers) get their axes swapped so the circles run
            along the long side.
        st_static: If True, the speed check also sees the static obstacles the tree already avoids; if False
            the path handles static and the speed profile moving agents.
        ignore_behind: If True, the speed check ignores agents behind the ego's rear bumper within
            lane_half_width of x = 0.
        speed_occupancy: If True, predicted occupancy hits also count as collisions in the speed search.
        speed_target: Speed cap: "current" = min(max(v0, v_des_min), v_max) (no speed limits known) or
            "v_max" (cap v_max; the cruise speed stays max(v0, 5 m/s)). Other values raise ConfigurationError.
        v_des_min: Minimum desired speed (m/s) of the "current" mode (moving off from standstill).
    """

    v_max: float = 15.0  # m/s
    a_lat_max: float = 2.0  # m/s^2, curve limit
    a_max: float = 2.0  # m/s^2
    b_max: float = 4.0  # m/s^2, comfortable braking
    b_emergency: float = 8.0  # m/s^2, braking for obstacles
    min_clearance: float = 0.3  # m to predicted agents
    col_score_thresh: float = 0.3  # collision checker (cplan.collision.CollisionParams): track score threshold
    col_modes: str = "top"  # ... forecast modes
    # circles per box (ego and agents); 3 overestimates the half-width of a 10 m truck by ~0.8 m, 5 by ~0.3 m
    col_n_circles: int = 5
    col_swap_wide: bool = True  # boxes wider than long (barriers): circles along the long side
    # s-t check also sees the static obstacles the tree already avoids (False: path handles static, speed
    # handles moving; True: a parked truck alongside can force a stop)
    st_static: bool = False
    # s-t check ignores agents behind the ego in its lane (rear-end responsibility is the follower's;
    # braking would always "collide")
    ignore_behind: bool = True
    speed_occupancy: bool = False  # also treat predicted occupancy as an obstacle in the s-t search
    # "current": cruise at max(v0, v_des_min) (no speed limits known); "v_max": accelerate to v_max whenever possible
    speed_target: str = "current"
    v_des_min: float = 5.0  # m/s, minimum desired speed (moving off from standstill / crawl)


@dataclass
class RRTStarParams(RRTStarPathParams, _SpeedFields):
    """Parameters of the stand-alone `rrt_star`: RRTStarPathParams plus the speed fields (see both)."""


# ----------------------------------------------------------------------------------------------
# numba core
# ----------------------------------------------------------------------------------------------
@njit(cache=False)
def _wrap(a):
    """Wrap an angle (rad) to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


@njit(cache=False)
def _seg(free, cgrid, half, res, ax, ay, bx, by, ds, offs):
    """Return (collision-free, cost-weighted length) of segment a->b on the fine grid.

    offs: empty = the point itself; else points at these distances ahead along the segment heading are
    checked (cost = their max).
    """
    L = np.hypot(bx - ax, by - ay)
    n = max(int(np.ceil(L / ds)), 1)
    size = free.shape[0]
    acc = 0.0
    no = offs.shape[0]
    if no > 0:
        hx, hy = (bx - ax) / max(L, 1e-12), (by - ay) / max(L, 1e-12)
    else:
        hx, hy = 0.0, 0.0
    for k in range(1, n + 1):
        t = k / n
        x = ax + t * (bx - ax)
        y = ay + t * (by - ay)
        if no == 0:
            c = int(np.floor((x + half) / res))
            r = int(np.floor((y + half) / res))
            if r < 0 or r >= size or c < 0 or c >= size:
                return False, 0.0
            if not free[r, c]:
                return False, 0.0
            acc += cgrid[r, c]
        else:
            cmax = 0.0
            for j in range(no):
                c = int(np.floor((x + offs[j] * hx + half) / res))
                r = int(np.floor((y + offs[j] * hy + half) / res))
                if r < 0 or r >= size or c < 0 or c >= size:
                    return False, 0.0
                if not free[r, c]:
                    return False, 0.0
                cmax = max(cmax, cgrid[r, c])
            acc += cmax
    return True, L * acc / n


@njit(cache=False)
def _rrt_star(
    free,
    cgrid,
    half,
    res,
    samples,
    gx,
    gy,
    goal_r,
    step,
    r_near_max,
    gamma,
    rmin,
    max_turn,
    w_turn,
    ds,
    root_heading,
    offs,
):
    """Grow an RRT* tree from the ego (root at (0, 0) with heading root_heading) over the samples (n, 2).

    Steers by `step`, chooses the best parent and rewires within r = max(min(gamma sqrt(log n / n),
    r_near_max), step); edges respect the turning radius rmin and max_turn, cost = cost-weighted length +
    w_turn |dpsi|. gx, gy, goal_r are accepted for the call signature but unused (the goal enters via
    the samples). Returns node x, y, parent, cost-to-come, heading.
    """
    N = samples.shape[0] + 1
    px = np.zeros(N)
    py = np.zeros(N)
    parent = np.full(N, -1, np.int64)
    cost = np.zeros(N)
    head = np.zeros(N)
    ecost = np.zeros(N)
    tabs = np.zeros(N)
    first_child = np.full(N, -1, np.int64)
    next_sib = np.full(N, -1, np.int64)
    near = np.zeros(N, np.int64)
    stack = np.zeros(N, np.int64)
    head[0] = root_heading
    n = 1
    for it in range(samples.shape[0]):
        qx, qy = samples[it, 0], samples[it, 1]
        bi, bd = 0, 1e18
        for i in range(n):
            d = (px[i] - qx) ** 2 + (py[i] - qy) ** 2
            if d < bd:
                bd, bi = d, i
        bd = np.sqrt(bd)
        if bd < 1e-3:
            continue
        if bd > step:
            nx = px[bi] + (qx - px[bi]) * step / bd
            ny = py[bi] + (qy - py[bi]) * step / bd
        else:
            nx, ny = qx, qy
        r = min(gamma * np.sqrt(np.log(n + 1.0) / (n + 1.0)), r_near_max)
        r = max(r, step)
        m = 0
        for i in range(n):
            if (px[i] - nx) ** 2 + (py[i] - ny) ** 2 <= r * r:
                near[m] = i
                m += 1
        # choose the best parent
        best, bc, bec, bta = -1, 1e18, 0.0, 0.0
        for k in range(m):
            i = near[k]
            dx, dy = nx - px[i], ny - py[i]
            L = np.hypot(dx, dy)
            if L < 1e-6:
                continue
            dpsi = abs(_wrap(np.arctan2(dy, dx) - head[i]))
            lim = np.arcsin(min(L / (2 * rmin), 1.0)) if i == 0 else min(L / rmin, max_turn)
            if dpsi > lim:
                continue
            if cost[i] + L + w_turn * dpsi >= bc:  # lower bound (cost map >= 1)
                continue
            ok, ec = _seg(free, cgrid, half, res, px[i], py[i], nx, ny, ds, offs)
            if not ok:
                continue
            c = cost[i] + ec + w_turn * dpsi
            if c < bc:
                best, bc, bec, bta = i, c, ec, dpsi
        if best < 0:
            continue
        j = n
        n += 1
        px[j], py[j] = nx, ny
        parent[j] = best
        head[j] = np.arctan2(ny - py[best], nx - px[best])
        ecost[j], tabs[j], cost[j] = bec, bta, bc
        next_sib[j] = first_child[best]
        first_child[best] = j
        # rewire
        for k in range(m):
            i = near[k]
            if i == best or i == 0:
                continue
            dx, dy = px[i] - nx, py[i] - ny
            L = np.hypot(dx, dy)
            if L < 1e-6:
                continue
            ang = np.arctan2(dy, dx)
            dpsi = abs(_wrap(ang - head[j]))
            if dpsi > min(L / rmin, max_turn):
                continue
            if cost[j] + L + w_turn * dpsi >= cost[i]:
                continue
            ok, ec = _seg(free, cgrid, half, res, nx, ny, px[i], py[i], ds, offs)
            if not ok:
                continue
            newc = cost[j] + ec + w_turn * dpsi
            if newc >= cost[i]:
                continue
            # children of i must still respect the turning radius with i's new heading
            feasible = True
            ch = first_child[i]
            while ch != -1:
                cl = np.hypot(px[ch] - px[i], py[ch] - py[i])
                cd = abs(_wrap(np.arctan2(py[ch] - py[i], px[ch] - px[i]) - ang))
                if cd > min(cl / rmin, max_turn):
                    feasible = False
                    break
                ch = next_sib[ch]
            if not feasible:
                continue
            # unlink i from its old parent
            op = parent[i]
            if first_child[op] == i:
                first_child[op] = next_sib[i]
            else:
                ch = first_child[op]
                while ch != -1 and next_sib[ch] != i:
                    ch = next_sib[ch]
                if ch != -1:
                    next_sib[ch] = next_sib[i]
            parent[i] = j
            next_sib[i] = first_child[j]
            first_child[j] = i
            head[i], ecost[i], tabs[i], cost[i] = ang, ec, dpsi, newc
            # children of i: new turn terms; deeper descendants: shift with their parent
            ch = first_child[i]
            while ch != -1:
                tabs[ch] = abs(_wrap(head[ch] - head[i]))
                ch = next_sib[ch]
            top = 0
            ch = first_child[i]
            while ch != -1:
                stack[top] = ch
                top += 1
                ch = next_sib[ch]
            while top > 0:
                top -= 1
                d = stack[top]
                cost[d] = cost[parent[d]] + ecost[d] + w_turn * tabs[d]
                ch = first_child[d]
                while ch != -1:
                    stack[top] = ch
                    top += 1
                    ch = next_sib[ch]
    return px[:n].copy(), py[:n].copy(), parent[:n].copy(), cost[:n].copy(), head[:n].copy()


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _box_polys(xy, size, yaw, grid):
    """Return box corners (N, 4, 2) in continuous (col, row) pixel coordinates of `grid`."""
    l, w = size[:, 0] / 2, size[:, 1] / 2
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], float)  # (4, 2) of (l, w) signs
    dx = loc[None, :, 0] * l[:, None]
    dy = loc[None, :, 1] * w[:, None]
    x = xy[:, None, 0] + dx * c[:, None] - dy * s[:, None]
    y = xy[:, None, 1] + dx * s[:, None] + dy * c[:, None]
    return np.stack([(x + grid.half) / grid.res - 0.5, (y + grid.half) / grid.res - 0.5], -1)


def _primitives(L, r_min, ds=1.0):
    """Build straight(d0) - arc(kappa, up to phi) - straight paths from the ego; ((K, S, 2) points, s, params)."""
    kap = np.array([1 / 200, 1 / 100, 1 / 50, 1 / 30, 1 / 20, 1 / 15, 1 / 10, 1 / 7.5, 1 / r_min])
    kap = np.unique(np.r_[0.0, kap[kap <= 1 / r_min + 1e-9], -kap[kap <= 1 / r_min + 1e-9]])
    phis = np.deg2rad([10, 20, 30, 45, 60, 90, 120])
    d0s = np.arange(0.0, L, 2.5)
    K, P, D = np.meshgrid(kap, phis, d0s, indexing="ij")
    K, P, D = K.ravel(), P.ravel(), D.ravel()
    straight = K == 0
    keep = ~straight | ((phis[0] == P) & (D == 0))  # one pure straight line
    K, P, D = K[keep], P[keep], D[keep]
    s = np.arange(0.0, L + 1e-9, ds)
    u_end = np.where(K == 0, np.inf, P / np.maximum(np.abs(K), 1e-12))  # arc length of the turn
    u = np.clip(s[None] - D[:, None], 0, None)
    ua = np.minimum(u, u_end[:, None])  # along the arc
    ub = u - ua  # straight after the arc
    th0 = np.pi / 2
    Kc = K[:, None]
    small = np.abs(Kc) < 1e-9
    Ks = np.where(small, 1.0, Kc)
    ax = np.where(small, ua * np.cos(th0), (np.sin(th0 + Kc * ua) - np.sin(th0)) / Ks)
    ay = np.where(small, ua * np.sin(th0), -(np.cos(th0 + Kc * ua) - np.cos(th0)) / Ks)
    th1 = th0 + Kc * ua
    x = ax + ub * np.cos(th1)
    y = np.minimum(s[None], D[:, None]) + ay + ub * np.sin(th1)
    heading_change = np.abs(K * np.minimum(np.maximum(L - D, 0), u_end))
    return np.stack([x, y], -1), s, dict(kappa=K, phi=P, d0=D, dpsi=heading_change)


def _brake_straight(v0, b):
    """Return (N_STEPS, 2) waypoints braking straight ahead at b (m/s^2) from v0 until standstill."""
    t = DT * np.arange(1, N_STEPS + 1)
    tstop = v0 / b if b > 0 else np.inf
    tt = np.minimum(t, tstop)
    return np.stack([np.zeros_like(t), v0 * tt - 0.5 * b * tt**2], 1)


def _move_goal(guide, gi, g_len, free):
    """Return the goal guide[gi], moved to a free spot if it is not free.

    Tries back along the guide (1 m index steps, up to half of g_len), at each place sideways 0, +-1, +-2,
    +-3 m. Unchanged if nothing is free.
    """
    goal = guide[gi]
    if FINE.lookup(free, goal):
        return goal
    tan = guide[gi] - guide[gi - 1]
    tan = tan / max(np.linalg.norm(tan), 1e-9)
    nrm = np.array([-tan[1], tan[0]])
    for back in np.arange(0, 0.5 * g_len, 1.0):
        j = max(gi - int(back), 1)
        for lat in (0, 1, -1, 2, -2, 3, -3):
            q = guide[j] + lat * nrm
            if FINE.lookup(free, q):
                return q
    return goal


class _OccChecker:
    """Duck-typed checker for plan_along_path: agent clearance, -1 where predicted occupancy is hit."""

    def __init__(self, checker):
        self.c = checker

    def clearance(self, traj, t=None, yaw=None):
        """Return CollisionChecker.clearance, but -1 at steps whose footprint hits predicted occupancy."""
        cl = self.c.clearance(traj, t, yaw)
        return np.where(self.c.occupancy_hits(traj, t, yaw), -1.0, cl)


STRAIGHT_PATH = np.stack([np.zeros(241), np.linspace(0, 60, 241)], 1)  # fallback: 60 m straight ahead


class RRTStarPath(PathSource):
    """Path source `rrt_star`: RRT* in the static free space + shortcut / spline smoothing (steps 1-4).

    Free space is UniAD's drivable mask (margin drv_margin) minus static obstacles inflated by `inflate`
    (covering-circle radius + inflate_margin), on a 0.256 m grid, with margins relaxed near the ego
    (root_relax_radius). The tree (n_iter samples: goal_bias around the goal, guide_bias in a band of
    guide_sigma around the guide, the rest uniform within sample_margin) is grown with RRT* (step,
    r_near_max); edge cost = length weighted by the edge / obstacle proximity cost map (w_edge, w_obs) plus
    w_turn per rad of heading change; edges must respect the minimum turning radius (r_min_turn) and
    max_turn. Moving agents and stopped vehicles in the ego's lane are left to the trajectory planner.

    Goal: the shared goal (cplan.compose.shared_goal), whose reference line up to the goal is the sampling
    guide (ref_guide), or with goal=None the own goal from a fan of straight-arc-straight primitives
    scored against the command and the drivable mask. The drivable mask is ignored for the frame if the
    guide leaves it early (drv_min_reliable); a goal that is not free (shared goal: or not connected to
    the ego) is moved back along the guide and sideways up to 3 m.

    PathResult.info keys include goal, L, reached, partial (the tree did not reach the goal: path to the
    node closest to it), n_nodes, smoothing, `path_static` (agent indices the tree avoids as static
    obstacles), ms and `fail` when ok=False (then the path is STRAIGHT_PATH, 60 m straight ahead).
    Sampling is deterministic per frame (seed + CRC32 of the frame token).
    """

    name = "rrt_star"
    Params = RRTStarPathParams

    def __init__(self, **overrides):
        """Create the path source and compile the numba RRT* kernel.

        Args:
            **overrides: RRTStarPathParams field overrides.

        Raises:
            ValueError: If an override is not a field of the Params dataclass.
            ConfigurationError: If ego_check is not "point" / "circles" or lead_corridor is not
                "straight" / "reference".
        """
        super().__init__(**overrides)
        # JIT warm-up once per process so per-frame timing excludes compilation
        self._ones = np.ones((FINE.size, FINE.size))  # dummy cost grid for checks
        free = np.ones((8, 8), bool)
        for offs in (_NO_OFFSETS, np.array([0.0, 0.5])):
            _rrt_star(
                free,
                np.ones((8, 8)),
                2.0,
                0.5,
                np.array([[0.0, 1.0], [0.1, 1.5]]),
                0.0,
                1.5,
                1.0,
                1.0,
                2.0,
                5.0,
                1.0,
                np.pi / 3,
                1.0,
                0.2,
                np.pi / 2,
                offs,
            )
        if self.p.ego_check not in ("point", "circles"):
            raise ConfigurationError(f"rrt_star: unknown ego_check {self.p.ego_check!r}")
        if self.p.lead_corridor not in ("straight", "reference"):
            raise ConfigurationError(f"rrt_star: unknown lead_corridor {self.p.lead_corridor!r}")

    # ------------------------------------------------------------------ vehicle
    def _inflate(self):
        """Return the obstacle inflation (m): `inflate` or the active vehicle's covering-circle radius + margin."""
        p = self.p
        return (
            float(p.inflate) if p.inflate is not None else ego_vehicle().circle_radius(N_EGO_CIRCLES) + p.inflate_margin
        )

    def _r_min(self):
        """Return the minimum turning radius (m): param, else the active vehicle's, else R_MIN_TURN_NOMINAL."""
        return kinematic(self.p.r_min_turn, "turn_radius", R_MIN_TURN_NOMINAL)

    def _offs(self):
        """Return the checked offsets ahead of the reference point along the heading (empty: the point itself)."""
        return _NO_OFFSETS if self.p.ego_check == "point" else _ego_offsets()

    def _pts_free(self, free, pts):
        """Check path samples (P, 2): the points themselves ("point") or the circle centres along the heading."""
        pts = np.asarray(pts, float)
        if self.p.ego_check == "point" or len(pts) < 2:
            return bool(FINE.lookup(free, pts).all())
        d = np.gradient(pts, axis=0)
        h = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        q = pts[:, None, :] + _ego_offsets()[None, :, None] * h[:, None, :]
        return bool(FINE.lookup(free, q).all())

    # ------------------------------------------------------------------ free space
    def _free_space(self, frame, L, reference=None):
        """Build the free space on FINE (step 1); (free_drv, free_obs, cost grid, info, static agent mask)."""
        p = self.p
        res, size = FINE.res, FINE.size
        drv = np.asarray(frame.drivable, bool)
        if p.drv_fill_holes > 0:
            drv = remove_small_holes(drv, area_threshold=max(int(p.drv_fill_holes / MAP_GRID.res**2), 1))
        drv = np.repeat(np.repeat(drv, 2, 0), 2, 1)
        clr_drv = distance_transform_edt(drv) * res
        a = frame.agents
        speed = np.linalg.norm(a.vel, axis=1) if len(a) else np.zeros(0)
        static = (a.scores >= p.obs_score_thresh) & (speed < p.static_speed)
        virt = (frame.extra or {}).get("virtual_agents") if p.ignore_virtual else None
        if virt is not None and len(virt) == len(a):
            static = static & ~np.asarray(virt, bool)
        if p.yield_in_lane and len(a):
            veh = np.isin(a.labels, VEHICLE_IDS)
            if p.lead_corridor == "reference" and reference is not None and len(reference) >= 2:
                in_lane = reference_corridor(a.xy, a.yaw, reference, p.lane_half_width, L)
            else:
                in_lane = (np.abs(a.xy[:, 0]) < p.lane_half_width) & (a.xy[:, 1] > 0) & (a.xy[:, 1] < L)
            static &= ~(veh & in_lane)
        obs = np.zeros((size, size), np.uint8)
        if static.any():
            import cv2

            polys = _box_polys(a.xy[static], a.size[static], a.yaw[static], FINE)
            pts = [np.round(q * 16).astype(np.int32) for q in polys]
            cv2.fillPoly(obs, pts, 1, lineType=cv2.LINE_8, shift=4)
        clr_obs = distance_transform_edt(obs == 0) * res
        rr, cc = np.mgrid[0:size, 0:size]
        cen = FINE.cell_centres(rr, cc)
        dist_root = np.hypot(cen[..., 0], cen[..., 1])
        r0, c0 = FINE.to_cell(np.zeros(2))
        d0_drv, d0_obs = clr_drv[r0, c0], clr_obs[r0, c0]
        ramp = np.clip(dist_root / max(p.root_relax_radius, 1e-6), 0, 1)  # margins grow from 0 at the ego
        thr_drv = p.drv_margin * ramp
        inflate = self._inflate()
        thr_obs = inflate * ramp
        free_drv = clr_drv > thr_drv
        free_obs = clr_obs > thr_obs
        root = dist_root < p.root_free_radius
        free_drv |= root
        free_obs |= root
        e = np.clip((p.edge_cap - clr_drv) / max(p.edge_cap, 1e-6), 0, 1) ** 2
        o = np.clip((inflate + p.obs_cap - clr_obs) / max(p.obs_cap, 1e-6), 0, 1) ** 2
        cgrid = 1.0 + p.w_edge * e + p.w_obs * o
        info = dict(n_static=int(static.sum()), d0_drv=float(d0_drv), d0_obs=float(d0_obs))
        return free_drv, free_obs, cgrid, info, static

    # ------------------------------------------------------------------ goal
    def _goal(self, frame, L, s3, free_drv, free_obs, cgrid):
        """Select the own goal (step 2); (guide polyline, goal xy, drivable mask trusted?, info)."""
        p = self.p
        prim, s, prm = _primitives(L, self._r_min())
        ok = FINE.lookup(free_drv, prim)  # (K, S)
        first_bad = np.where(ok.all(1), len(s), np.argmin(ok, axis=1))
        free_len = s[np.clip(first_bad, 0, len(s) - 1)]
        free_len = np.where(ok.all(1), L, free_len)
        need = min(s3 + p.goal_margin, L)
        drv_ok = free_len.max() >= p.drv_min_reliable * need
        if not drv_ok:  # map unreliable here
            free_len = np.full(len(prim), L)
        i3 = min(int(round(s3 / (s[1] - s[0]))), len(s) - 1)
        x3 = prim[:, i3, 0]
        cmd = frame.command
        if cmd == 1:
            viol = np.maximum(x3 + p.cmd_lat, 0)
        elif cmd == 0:
            viol = np.maximum(p.cmd_lat - x3, 0)
        else:
            viol = np.maximum(np.abs(x3) - p.cmd_lat, 0)
        ce = FINE.lookup(cgrid, prim, outside=2.0).mean(1) - 1.0
        J = (
            p.w_goal_free * (1 - free_len / L)
            + p.w_goal_cmd * viol
            + p.w_goal_heading * prm["dpsi"]
            + p.w_goal_edge * ce
        )
        k = int(np.argmin(J))
        guide = prim[k]
        g_len = float(free_len[k]) if drv_ok else L
        gi = max(int(np.searchsorted(s, g_len - 1.0, side="right")) - 1, 1)
        # move the goal to a free spot if a static obstacle sits on it
        free_all = free_drv & free_obs if drv_ok else free_obs
        goal = _move_goal(guide, gi, g_len, free_all)
        info = dict(
            cmd_viol=float(viol[k]),
            kappa=float(prm["kappa"][k]),
            phi=float(prm["phi"][k]),
            d0=float(prm["d0"][k]),
            guide_free=float(free_len[k]),
            drv_reliable=bool(drv_ok),
        )
        return guide[: gi + 1], np.asarray(goal, float), drv_ok, info

    def _shared_guide(self, goal, need, free_drv, free_obs):
        """Build the shared-goal guide (reference line up to the goal, 1 m samples); goal moved if blocked.

        Returns (guide, goal xy, drivable mask trusted?, info); raises ValueError if the reference line
        does not start on the map.
        """
        p = self.p
        gxy = np.asarray(goal.xy, float)
        ref = np.asarray(goal.reference, float)
        line, s = resample(ref, 1.0)
        inside = np.abs(line).max(1) < FINE.half - 1.0  # stay on the map
        if not inside[0]:
            raise ValueError("reference line does not start on the map")
        line = line[: np.argmin(inside)] if not inside.all() else line
        if not (np.abs(gxy).max() < FINE.half - 1.0):  # goal off the map: line end
            gxy = line[-1]
        j = int(np.argmin(np.linalg.norm(line - gxy, axis=1)))  # goal's place on the line
        line = np.vstack([line[: j + 1], gxy[None]]) if np.linalg.norm(line[j] - gxy) > 1e-6 else line[: j + 1]
        s = arclength(line)
        g_len = float(s[-1])
        ok = FINE.lookup(free_drv, line)
        free_len = g_len if ok.all() else float(s[np.argmin(ok)])
        drv_ok = free_len >= p.drv_min_reliable * min(need, g_len)
        free_all = free_drv & free_obs if drv_ok else free_obs
        lab, _ = ndimage.label(free_all, np.ones((3, 3), bool))  # tree edges may go diagonally
        r0, c0 = FINE.to_cell(np.zeros(2))
        reach = free_all & (lab == lab[r0, c0])
        guide = (
            line if p.ref_guide else np.stack([np.linspace(0, gxy[0], len(line)), np.linspace(0, gxy[1], len(line))], 1)
        )
        gi = len(guide) - 1
        new = gxy if gi < 1 else _move_goal(guide, gi, g_len, reach)
        g0 = np.asarray(goal.xy, float)
        info = dict(
            goal_shared=g0.round(2).tolist(),
            guide_free=free_len,
            drv_reliable=bool(drv_ok),
            goal_moved=round(float(np.linalg.norm(new - g0)), 2),
            goal_free=bool(FINE.lookup(reach, new)),
        )
        return guide, np.asarray(new, float), drv_ok, info

    # ------------------------------------------------------------------ sampling
    def _samples(self, rng, guide, goal):
        """Draw n_iter samples (goal bias, Gaussian band around the guide, uniform box); (samples, box area m^2)."""
        p = self.p
        n = p.n_iter
        u = rng.random(n)
        out = np.empty((n, 2))
        g = u < p.goal_bias
        out[g] = goal + rng.normal(0, p.goal_radius / 2, (g.sum(), 2))
        gd = (u >= p.goal_bias) & (u < p.goal_bias + p.guide_bias)
        k = rng.integers(0, len(guide), gd.sum())
        tan = np.gradient(guide, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
        out[gd] = guide[k] + nrm[k] * rng.normal(0, p.guide_sigma, gd.sum())[:, None]
        un = ~(g | gd)
        pts = np.vstack([guide, goal[None], np.zeros((1, 2))])
        lo, hi = pts.min(0) - p.sample_margin, pts.max(0) + p.sample_margin
        out[un] = lo + rng.random((un.sum(), 2)) * (hi - lo)
        return out, float(np.prod(hi - lo))

    # ------------------------------------------------------------------ smoothing
    def _seg_ok(self, free, a, b):
        """Return whether the straight segment a -> b is collision-free."""
        return _seg(free, self._ones, FINE.half, FINE.res, a[0], a[1], b[0], b[1], self.p.check_ds, self._offs())[0]

    def _turn_ok(self, h_in, l_in, a, b):
        """Return whether the corner at a (incoming heading h_in over length l_in) can be rounded with R_min.

        Root (l_in = None): the chord of an arc from the ego heading, angle <= asin(L / 2R).
        Inner vertex: tangent length R tan(theta/2) must fit in half of the shorter segment.
        Both are also capped by max_turn.
        """
        d = b - a
        L = np.hypot(*d)
        th = abs((np.arctan2(d[1], d[0]) - h_in + np.pi) % (2 * np.pi) - np.pi)
        R = self._r_min()
        lim = np.arcsin(min(L / (2 * R), 1.0)) if l_in is None else 2 * np.arctan(min(l_in, L) / (2 * R))
        return th <= min(lim, self.p.max_turn) + 1e-9

    def _shortcut(self, free, path):
        """Shortcut the tree path greedily.

        From each kept node jump to the farthest node reachable by a collision-free segment whose corners
        can still be rounded with the minimum turning radius.
        """
        out = [path[0]]
        h_in, l_in = np.pi / 2, None
        i = 0
        while i < len(path) - 1:
            nxt = i + 1
            for j in range(len(path) - 1, i + 1, -1):
                if not self._turn_ok(h_in, l_in, path[i], path[j]) or not self._seg_ok(free, path[i], path[j]):
                    continue
                if j + 1 < len(path):
                    d = path[j] - path[i]
                    if not self._turn_ok(np.arctan2(d[1], d[0]), np.hypot(*d), path[j], path[j + 1]):
                        continue
                nxt = j
                break
            d = path[nxt] - path[i]
            h_in, l_in = np.arctan2(d[1], d[0]), np.hypot(*d)
            out.append(path[nxt])
            i = nxt
        return np.array(out)

    def _spline(self, free, poly):
        """Smooth the shortcut polygon; return (path at 0.25 m spacing, "spline" | "chaikin" | "polyline").

        Cubic smoothing spline; phantom points behind the ego make the path leave the ego along its
        heading (+y), and the part behind the ego is cut off again. Smaller tolerances are tried if the
        spline leaves free space, then Chaikin corner cutting, else the polyline.
        """
        p = self.p
        pts, _ = resample(poly, p.smooth_ds)
        if np.linalg.norm(pts[-1] - poly[-1]) > 1e-3:
            pts = np.vstack([pts, poly[-1]])
        if len(pts) < 2:
            return resample(poly, 0.25)[0], "polyline"
        ph = np.array([[0.0, -2 * p.smooth_ds], [0.0, -p.smooth_ds]])
        allp = np.vstack([ph, pts])
        w = np.ones(len(allp))
        w[:3] = w[-1] = 100.0  # pin phantom, ego and end

        def cut(q):
            # dense samples, start at the sample nearest the ego and shift (by mm) so it is exactly
            # the ego: overwriting a point would put a kink (curvature spike -> speed drop) at s = 0
            q, _ = resample(q, 0.05)
            k = int(np.argmin(np.linalg.norm(q - poly[0], axis=1)))
            q = q[k:] - (q[k] - poly[0])
            return resample(q, 0.25)[0]

        if len(allp) >= 4:
            for sig in (p.spline_sigma, p.spline_sigma / 3, p.spline_sigma / 10):  # less smoothing if it hits
                tck, _ = splprep([allp[:, 0], allp[:, 1]], w=w, s=len(allp) * sig**2, k=3)
                n_eval = max(10 * len(allp), int(arclength(allp)[-1] / 0.05))
                fine = cut(np.stack(splev(np.linspace(0, 1, n_eval), tck), 1))
                if len(fine) >= 2 and self._pts_free(free, fine):
                    return fine, "spline"
        # Chaikin corner cutting: stays inside each corner's triangle (kinks would make the curve
        # speed limit collapse)
        q = allp
        for _ in range(4):
            a, b = q[:-1], q[1:]
            mid = np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)
            q = np.vstack([q[:1], mid, q[-1:]])
        qc = cut(q)
        if len(qc) >= 2 and self._pts_free(free, qc):
            return qc, "chaikin"
        return cut(allp), "polyline"  # corner cutting would enter an obstacle: keep the checked polyline

    # ------------------------------------------------------------------ main
    def plan_path(self, frame: PerceptionFrame, goal: Optional[Goal] = None) -> PathResult:
        """Plan a geometric path from the ego towards the shared goal or the own goal.

        Args:
            frame: Perception input of the current time step.
            goal: Shared goal (cplan.compose.shared_goal); None selects the own goal from the command and
                the drivable mask.

        Returns:
            PathResult whose path is a (P, 2) float array of (x, y) in metres starting at the ego (0, 0);
            ok=False with a 60 m straight path and info["fail"] if no usable tree path was found or
            planning raised.
        """
        return self._plan(frame, goal)[0]

    def _plan(self, frame, goal=None):
        """Return (PathResult, ctx).

        ctx: static (agent mask of tree obstacles), path (the smoothed tree path, possibly a single point),
        reached, error (exception or None).
        """
        p = self.p
        t_start = time.perf_counter()
        v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
        info = dict(source=self.name, goal_mode="own" if goal is None else "shared")
        ctx = dict(static=None, path=None, reached=False, error=None)
        try:
            T = HORIZON
            need_s = v0 * T + 0.5 * p.a_reach * T**2  # max 3 s reach
            L = float(np.clip(need_s + p.goal_margin, p.goal_min_dist, p.goal_max_dist))
            acc = float(np.clip(frame.ego_accel if np.isfinite(frame.ego_accel) else 0.0, -p.b_s3, p.a_reach))
            t_stop = v0 / -acc if acc < 0 else np.inf  # expected 3 s distance
            tt = min(T, t_stop)
            s3 = max(v0 * tt + 0.5 * acc * tt**2, p.s3_min)
            if goal is not None:
                L = float(goal.info.get("lookahead", np.linalg.norm(goal.xy)))
            free_drv, free_obs, cgrid, finfo, static = self._free_space(
                frame, L, None if goal is None else goal.reference
            )
            ctx["static"] = static
            if goal is None:
                guide, goal_xy, drv_ok, ginfo = self._goal(frame, L, s3, free_drv, free_obs, cgrid)
            else:
                guide, goal_xy, drv_ok, ginfo = self._shared_guide(goal, min(s3 + p.goal_margin, L), free_drv, free_obs)
            info.update(
                finfo, **ginfo, goal=goal_xy.round(2).tolist(), L=L, path_static=np.flatnonzero(static).tolist()
            )
            free = (free_drv & free_obs) if drv_ok else free_obs
            rng = np.random.default_rng((p.seed + zlib.crc32(frame.token.encode())) & 0xFFFFFFFF)
            samples, area = self._samples(rng, guide, goal_xy)
            gamma = 2 * np.sqrt(1.5 * area * free.mean() / np.pi)
            px, py, par, cost, _ = _rrt_star(
                free,
                cgrid,
                FINE.half,
                FINE.res,
                samples,
                goal_xy[0],
                goal_xy[1],
                p.goal_radius,
                p.step,
                p.r_near_max,
                gamma,
                self._r_min(),
                p.max_turn,
                p.w_turn,
                p.check_ds,
                np.pi / 2,
                self._offs(),
            )
            nodes = np.stack([px, py], 1)
            dg = np.linalg.norm(nodes - goal_xy, axis=1)
            at_goal = np.nonzero(dg <= p.goal_radius)[0]
            reached = len(at_goal) > 0
            end = int(at_goal[np.argmin(cost[at_goal])]) if reached else int(np.argmin(dg))
            idx = [end]
            while par[idx[-1]] >= 0:
                idx.append(int(par[idx[-1]]))
            path = nodes[idx[::-1]]
            info.update(n_nodes=len(nodes), reached=reached, tree_path_len=float(arclength(path)[-1]))
            if len(path) >= 2:
                sc = self._shortcut(free, path)
                path_s, smoothing = self._spline(free, sc)
                info.update(n_shortcut=len(sc), smoothing=smoothing)
            else:
                path_s = path
            ctx.update(path=path_s, reached=reached)
            info["partial"] = not reached
            path_s = np.asarray(path_s, float)
            ok = len(path_s) >= 2 and float(arclength(path_s)[-1]) >= 0.5 and np.all(np.isfinite(path_s))
            if not ok:
                info["fail"] = "no_tree_path"
            res = PathResult(path_s if ok else STRAIGHT_PATH.copy(), bool(ok), info)
        except Exception as e:  # never crash: straight ahead
            ctx["error"] = e
            info.update(fail=f"{type(e).__name__}: {e}")
            res = PathResult(STRAIGHT_PATH.copy(), False, info)
        info["ms"] = 1000 * (time.perf_counter() - t_start)
        return res, ctx


class RRTStarPlanner(Planner):
    """Stand-alone planner `rrt_star`: RRTStarPath with its own goal + speed profile (step 5).

    The tree path is timed with cplan.speed.plan_along_path at a speed cap from speed_target (v_max,
    v_des_min), checked against the predicted agents with a cplan.collision.CollisionChecker
    (col_score_thresh, col_modes, col_n_circles) on a preprocessed copy of the agents (col_swap_wide,
    ignore_behind, st_static; with speed_occupancy also against predicted occupancy). If the path is
    shorter than the 3 s reach and the tree did not reach the goal (or the normal profile would run into
    the path end), the ego comes to rest on the path: the farthest collision-free stop point, at b_max if
    that is possible, else at b_emergency, else an emergency stop from the start; a path shorter than
    0.5 m gives an emergency stop straight ahead. Any exception gives straight-ahead braking at b_max
    (info["fallback"]).
    """

    name = "rrt_star"
    Params = RRTStarParams

    def __init__(self, **overrides):
        """Create the planner and its path source from the path fields of the params.

        Args:
            **overrides: RRTStarParams field overrides (path and speed fields).

        Raises:
            ValueError: If an override is not a field of the Params dataclass.
            ConfigurationError: If ego_check, lead_corridor or speed_target has an unknown value.
        """
        super().__init__(**overrides)
        if self.p.speed_target not in ("current", "v_max"):
            raise ConfigurationError(f"rrt_star: unknown speed_target {self.p.speed_target!r}")
        path_fields = {f.name for f in fields(RRTStarPathParams)}
        self.path = RRTStarPath(**{k: v for k, v in asdict(self.p).items() if k in path_fields})
        self._static = None

    # ------------------------------------------------------------------ speed
    def _checker_frame(self, frame):
        """Return a frame copy whose agents suit the circle checker.

        Wide boxes (barriers: size given as length 0.5, width 2) get their axes swapped so circles run
        along the long side; agents behind the ego in its lane and (unless st_static) the static obstacles
        already in the tree's free space are dropped.
        """
        p, a = self.p, frame.agents
        if not len(a):
            return frame
        size, yaw = a.size.copy(), a.yaw.copy()
        if p.col_swap_wide:
            wide = size[:, 1] > size[:, 0]
            size[wide] = size[wide][:, ::-1]
            yaw[wide] += np.pi / 2
        keep = np.ones(len(a), bool)
        if p.ignore_behind:
            keep &= ~((a.xy[:, 1] < -ego_vehicle().rear) & (np.abs(a.xy[:, 0]) < p.lane_half_width))
        static = getattr(self, "_static", None)
        if not p.st_static and static is not None and len(static) == len(a):
            keep &= ~static
        ag = Agents(
            xy=a.xy[keep],
            size=size[keep],
            yaw=yaw[keep],
            vel=a.vel[keep],
            labels=a.labels[keep],
            scores=a.scores[keep],
            forecasts=a.forecasts[keep],
            mode_probs=a.mode_probs[keep],
        )
        return replace(frame, agents=ag)

    def _speed(self, frame, v0, path, partial, need_s):
        """Time `path` (step 5); (traj (N_STEPS, 2), info), stopping on it if it is too short to drive on."""
        p = self.p
        v_cap = min(max(v0, p.v_des_min), p.v_max) if p.speed_target == "current" else p.v_max
        sp = SpeedParams(
            v_max=v_cap,
            a_lat_max=p.a_lat_max,
            a_max=p.a_max,
            b_max=p.b_max,
            b_emergency=p.b_emergency,
            min_clearance=p.min_clearance,
        )
        checker = CollisionChecker(
            self._checker_frame(frame),
            CollisionParams(score_thresh=p.col_score_thresh, modes=p.col_modes, n_circles=p.col_n_circles),
        )
        chk = _OccChecker(checker) if p.speed_occupancy else checker
        L = float(arclength(path)[-1])
        t_query = np.arange(1, N_STEPS + 1) * DT
        if need_s <= L:
            return plan_along_path(path, v0, chk, sp)
        if not partial and L >= 0.5:
            traj, info = plan_along_path(path, v0, chk, sp)
            if np.linalg.norm(traj[-1] - path[-1]) > 0.5:  # does not run into the path end
                return traj, info
        # path blocked or too short (no tree path / drivable area ends): come to rest at its end
        if L < 0.5:
            return _brake_straight(v0, p.b_emergency), dict(mode="blocked_stop")
        pts, s = resample(path, sp.ds)
        kappa = curvature(pts)
        for brake in (sp.b_max, sp.b_emergency):
            for st in np.linspace(s[-1], 0, 12):
                if brake == sp.b_max and v0**2 / (2 * sp.b_max) > st:  # cannot stop comfortably
                    continue
                v = speed_profile(s, kappa, v0, sp, stop_s=st, brake=brake)
                traj = time_parametrize(pts, s, v, t_query)
                if np.all(chk.clearance(traj, t_query) > sp.min_clearance):
                    return traj, dict(mode="stop_at_end", stop_s=float(st), brake=brake)
        v = speed_profile(s, kappa, v0, sp, stop_s=0.0, brake=sp.b_emergency)
        return time_parametrize(pts, s, v, t_query), dict(mode="emergency_stop")

    # ------------------------------------------------------------------ main
    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan the own-goal RRT* path, then the speed profile along it.

        Args:
            frame: Perception input of the current time step.

        Returns:
            PlanOutput with traj a (N_STEPS, 2) float array of (x, y) in metres at t = 0.5 ... 3 s; info
            holds the path source's diagnostics, speed (the speed step's info), ms and, after an exception,
            fallback.
        """
        p = self.p
        t_start = time.perf_counter()
        v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
        info = dict()
        self._static = None
        try:
            res, ctx = self.path._plan(frame, None)
            info.update(
                {
                    k: v
                    for k, v in res.info.items()
                    if k not in ("source", "goal_mode", "ms", "path_static", "partial", "fail")
                }
            )
            if ctx["error"] is not None:
                raise ctx["error"]
            self._static = ctx["static"]
            need_s = v0 * HORIZON + 0.5 * p.a_max * HORIZON**2  # max 3 s reach
            traj, sinfo = self._speed(frame, v0, ctx["path"], not ctx["reached"], need_s)
            info.update(speed=sinfo)
            traj = np.asarray(traj, float)
            if traj.shape != (N_STEPS, 2) or not np.all(np.isfinite(traj)):
                raise ValueError("bad trajectory")
        except Exception as e:  # never crash: brake straight
            traj = _brake_straight(v0, p.b_max)
            info.update(fallback=f"{type(e).__name__}: {e}")
        info["ms"] = 1000 * (time.perf_counter() - t_start)
        return PlanOutput(traj, info)
