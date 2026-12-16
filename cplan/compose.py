"""Planning hierarchy: a path source followed by a trajectory planner.

This module defines the two-stage composites and the pieces they share:

- [`PathSource`][cplan.compose.PathSource]: geometric path only (where to drive): refline (map reference line), astar,
  hybrid_astar, rrt_star, and route (nuPlan only).
- [`TrajPlanner`][cplan.compose.TrajPlanner]: timed 3 s trajectory along / around a reference path: speed (simple
  speed profile), st, lattice, optim, dwa.
- [`Composite`][cplan.compose.Composite]: the planner `"<source>+<traj>"`, e.g. `"astar+st"`, `"rrt_star+lattice"`,
  `"refline+optim"`. Param overrides are prefixed: `{"src.goal_margin": 5, "traj.k_d": 1.0}`.

Conventions: the planning frame of cplan.interface (x right, y forward, metres; yaw in rad from
+x, so straight ahead is pi/2); paths are (P, 2) float polylines starting at the ego (0, 0);
trajectories are N_STEPS = 6 waypoints at t = 0.5, 1.0, ..., 3.0 s.

Goal: nuScenes has no route or goal, only UniAD's command (from the GT future: last valid waypoint
within 3 s at x >= 2 m -> right, x <= -2 m -> left, else straight). `shared_goal` turns the command
and UniAD's drivable mask into one goal for every path source (the end of the map reference line at
a speed-dependent look-ahead), so path planners are compared on the same intent. Sources may keep
their own goal logic behind a `goal_mode="own"` param.

nuPlan (goal.source="route"): the same rule on the route centreline instead of the mask reference line:
goal = the point of frame.extra["route_centerline"] (set by the adapter, e.g. the nuPlan example; it starts at the
ego's projection onto the centreline) at the same look-ahead clip(3 v0 + 9 + 5, 10, 50) m along it, heading = the
centreline's there, Goal.reference = the centreline (the `A*` snapping band / soft guide, the `RRT*` sampling
guide). One rule for every path source (astar, hybrid_astar, rrt_star); the route source itself ignores the goal.
"""

import importlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Optional

import numpy as np

from .interface import PerceptionFrame, PlanOutput
from .planners.base import ConfigurationError, Params, Planner

# ----------------------------------------------------------------------------- results


@dataclass
class PathResult:
    """Result of a path source: a geometric path plus diagnostics.

    Attributes:
        path: (P, 2) float array of points in metres in the planning frame, ordered forward, first
            point at the ego (0, 0). May be shorter than the 3 s reach (consumers extend it
            straight).
        ok: False means the source failed and `path` is a fallback (e.g. straight ahead).
        info: Source-specific diagnostics.
    """

    path: np.ndarray
    ok: bool = True
    info: dict = field(default_factory=dict)


@dataclass
class Goal:
    """Shared goal of the path sources (see shared_goal).

    Attributes:
        xy: (2,) float array, goal position in metres.
        yaw: Heading at the goal in rad from +x (the line's heading there).
        reference: (P, 2) float array, the line the goal lies on (map reference line or route
            centreline).
        info: Diagnostics of the line extraction plus "lookahead" (m).
    """

    xy: np.ndarray  # (2,) m
    yaw: float  # rad, heading at the goal (from +x)
    reference: np.ndarray  # (P, 2) map reference line the goal lies on
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- shared goal


@dataclass
class GoalParams(Params):
    """Look-ahead distance and source line of the shared goal.

    The goal lies clip(v0 t_look + a_look t_look^2 / 2 + margin, l_min, l_max) metres along the
    line, with v0 the current ego speed.

    Attributes:
        t_look: Look-ahead time in seconds.
        a_look: Acceleration in m/s^2 assumed for the look-ahead.
        margin: Distance in metres added to the look-ahead.
        l_min: Minimum look-ahead in metres.
        l_max: Maximum look-ahead in metres.
        source: Line the goal lies on: "refline" (map-mask reference line chosen with the command,
            cplan.refline) or "route" (nuPlan only: the route centreline in
            frame.extra["route_centerline"]).
    """

    t_look: float = 3.0  # s; look-ahead covers the horizon at current speed plus acceleration
    a_look: float = 2.0  # m/s^2 used for the look-ahead
    margin: float = 5.0  # m added to the look-ahead
    l_min: float = 10.0  # m, minimum look-ahead
    l_max: float = 50.0  # m, maximum look-ahead
    # line the goal lies on: "refline" (map-mask reference line + command, nuScenes) | "route" (nuPlan
    # route centreline frame.extra["route_centerline"])
    source: str = "refline"


def lookahead(frame: PerceptionFrame, gp: Optional[GoalParams] = None) -> float:
    """Compute the goal distance along the reference line for the ego's current speed.

    Args:
        frame: The perception frame (ego_speed; non-finite or negative speeds count as 0).
        gp: Look-ahead parameters; None uses GoalParams() defaults.

    Returns:
        Look-ahead distance in metres (see GoalParams).
    """
    gp = gp or GoalParams()
    v0 = max(float(frame.ego_speed), 0.0) if np.isfinite(frame.ego_speed) else 0.0
    L = v0 * gp.t_look + 0.5 * gp.a_look * gp.t_look**2 + gp.margin
    return float(np.clip(L, gp.l_min, gp.l_max))


def shared_goal(frame: PerceptionFrame, gp: Optional[GoalParams] = None, ref_params=None) -> Goal:
    """Compute the shared goal: the point of a reference line at the look-ahead distance.

    The line is the map reference line (cplan.refline, chosen with frame.command; goal.source
    "refline") or the nuPlan route centreline (goal.source "route"). A route centreline is cleaned
    (non-finite and duplicate points dropped); with fewer than 2 points left a straight line of
    l_max metres ahead is used. The look-ahead is capped just below the line's length.

    Args:
        frame: The perception frame.
        gp: Goal parameters; None uses GoalParams() defaults.
        ref_params: Optional cplan.refline.RefLineParams for the "refline" source.

    Returns:
        The Goal (position, heading, line, info).

    Raises:
        ConfigurationError: goal.source is unknown, or "route" without
            frame.extra["route_centerline"].
    """
    from .refline import Frenet, reference_line

    gp = gp or GoalParams()
    if gp.source == "route":
        line = frame.extra.get("route_centerline") if isinstance(frame.extra, dict) else None
        if line is None:
            raise ConfigurationError("goal.source 'route' needs frame.extra['route_centerline'] (nuPlan adapter)")
        line = np.asarray(line, float).reshape(-1, 2)
        line = line[np.isfinite(line).all(1)]
        if len(line) >= 2:
            line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]]
        if len(line) < 2:
            line = np.array([[0.0, 0.0], [0.0, gp.l_max]])
        info = dict(goal_source="route")
    elif gp.source == "refline":
        line, info = (
            reference_line(frame, frame.command, ref_params)
            if ref_params is not None
            else reference_line(frame, frame.command)
        )
    else:
        raise ConfigurationError(f"unknown goal.source {gp.source!r}")
    fr = Frenet(line)
    L = min(lookahead(frame, gp), fr.length - 1e-3)
    xy = np.asarray(fr.point(L), float).reshape(2)
    yaw = float(np.asarray(fr.heading(L)).reshape(()))
    return Goal(xy=xy, yaw=yaw, reference=np.asarray(line, float), info=dict(info, lookahead=L))


def reference_corridor(xy, yaw, reference, halfwidth, s_max, max_dyaw=None):
    """Select agents inside a corridor along a reference line, ahead of the ego.

    An agent is selected when its centre lies within `halfwidth` of the line and ahead of the ego's
    projection on it by 0 < ds < s_max; with `max_dyaw` also when its yaw is within `max_dyaw` of
    the line's heading there. Used by the path sources' lead-vehicle / in-lane tests
    (`lead_corridor="reference"`): traffic in the ego's lane along the route (e.g. the route
    centreline of goal.source "route"), rather than around the instantaneous yaw-rate arc.

    Args:
        xy: (N, 2) float array of agent centres in metres.
        yaw: (N,) float array of agent headings in rad (only used with `max_dyaw`).
        reference: (P, 2) float array, the reference line; None or fewer than 2 points selects none.
        halfwidth: Corridor half width in metres.
        s_max: Maximum distance in metres ahead of the ego along the line.
        max_dyaw: Maximum heading difference in rad; None disables the alignment test.

    Returns:
        (N,) bool array.
    """
    from .refline import Frenet

    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) == 0 or reference is None or len(reference) < 2:
        return np.zeros(len(xy), bool)
    fr = Frenet(np.asarray(reference, float))
    s, d = fr.to_sd(xy)
    (s0,), _ = fr.to_sd(np.zeros((1, 2)))
    ok = (s > s0) & (s - s0 < s_max) & (np.abs(d) < halfwidth)
    if max_dyaw is not None:
        h = np.asarray(fr.heading(s), float).reshape(-1)
        ok &= np.abs((np.asarray(yaw, float) - h + np.pi) % (2 * np.pi) - np.pi) < max_dyaw
    return ok


# ----------------------------------------------------------------------------- base classes


class _Configurable:
    """Params handling shared by path sources and trajectory planners (as cplan.planners.base.Planner)."""

    name = "base"
    Params = Params

    def __init__(self, **overrides):
        known = {f.name for f in fields(self.Params)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; known {sorted(known)}")
        self.p = replace(self.Params(), **overrides)

    def params(self) -> dict:
        """Return the resolved parameters as a plain dict."""
        return asdict(self.p)

    def reset(self):
        """Reset per-scene state; called at each scene start (no-op by default)."""


class PathSource(_Configurable, ABC):
    """First stage of a composite: a geometric path (where to drive), no timing.

    Subclasses set `name` and `Params` and implement [`plan_path`][cplan.compose.PathSource.plan_path]. Construct with
    keyword overrides of Params fields (ValueError for unknown names); resolved values are in `self.p`.
    """

    @abstractmethod
    def plan_path(self, frame: PerceptionFrame, goal: Optional[Goal] = None) -> PathResult:
        """Plan a geometric path from the ego toward a goal.

        Args:
            frame: The perception frame.
            goal: The shared goal, or None to let the source use its own goal logic.

        Returns:
            The PathResult (path, ok flag, info).
        """


class TrajPlanner(_Configurable, ABC):
    """Second stage of a composite: a timed trajectory along / around the path of a PathSource.

    Subclasses set `name` and `Params` and implement [`plan_traj`][cplan.compose.TrajPlanner.plan_traj]. Construct
    with keyword overrides of Params fields (ValueError for unknown names); resolved values are in `self.p`.
    """

    @abstractmethod
    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Plan a 3 s trajectory following / around the reference path.

        Args:
            frame: The perception frame.
            ref: The path source's result.

        Returns:
            PlanOutput with N_STEPS = 6 waypoints at t = 0.5 ... 3 s.
        """


# ----------------------------------------------------------------------------- simple pieces


@dataclass
class RefLineSourceParams(Params):
    """No parameters."""


class RefLineSource(PathSource):
    """Path source "refline": the map reference line itself (no obstacle-aware search).

    With a shared goal the goal's reference line is returned (the same line for goal.source
    "refline", the route centreline for "route"); without one, cplan.refline.reference_line for
    frame.command. Always ok=True.
    """

    name = "refline"
    Params = RefLineSourceParams

    def plan_path(self, frame: PerceptionFrame, goal: Optional[Goal] = None) -> PathResult:
        """Return the reference line as the path.

        Args:
            frame: The perception frame.
            goal: The shared goal; None extracts the map reference line for frame.command.

        Returns:
            PathResult with the line (P, 2) and the line extraction's info.
        """
        if goal is not None:
            return PathResult(goal.reference, True, dict(goal.info))
        from .refline import reference_line

        line, info = reference_line(frame, frame.command)
        return PathResult(np.asarray(line, float), True, info)


@dataclass
class SimpleSpeedParams(Params):
    """Params of the "speed" trajectory planner: SpeedParams fields plus the CollisionParams track filter.

    Attributes:
        v_max: Hard speed cap in m/s (SpeedParams.v_max).
        cruise: Desired speed rule, "current" or "v_max" (SpeedParams.cruise).
        v_des_min: Floor in m/s of the desired speed with cruise "current".
        a_lat_max: Lateral acceleration limit in m/s^2 (curve speed limit).
        a_max: Acceleration limit in m/s^2.
        b_max: Comfortable braking deceleration in m/s^2.
        b_emergency: Braking deceleration in m/s^2 when stopping for an obstacle.
        min_clearance: Required gap in metres to the predicted agents.
        score_thresh: Tracks below this score are ignored (CollisionParams.score_thresh).
        modes: Forecast modes checked, "top" or "all" (CollisionParams.modes).
    """

    v_max: float = 15.0
    cruise: str = "current"
    v_des_min: float = 5.0
    a_lat_max: float = 2.0
    a_max: float = 2.0
    b_max: float = 4.0
    b_emergency: float = 8.0
    min_clearance: float = 0.3
    score_thresh: float = 0.3
    modes: str = "top"


class SimpleSpeed(TrajPlanner):
    """Trajectory planner "speed": a speed profile along the fixed path (baseline).

    Runs cplan.speed.plan_along_path: the desired speed cap, then lower caps, then stop points,
    until the trajectory keeps min_clearance from the predicted agents (CollisionChecker). The path
    itself is never changed.
    """

    name = "speed"
    Params = SimpleSpeedParams

    def plan_traj(self, frame: PerceptionFrame, ref: PathResult) -> PlanOutput:
        """Time the reference path with the collision-checked speed profile.

        Args:
            frame: The perception frame.
            ref: The path source's result; ref.path is followed.

        Returns:
            PlanOutput with 6 waypoints and plan_along_path's info ("mode", "v_cap", "stop_s").
        """
        from .collision import CollisionChecker, CollisionParams
        from .speed import SpeedParams, plan_along_path

        p = self.p
        sp = SpeedParams(
            v_max=p.v_max,
            cruise=p.cruise,
            v_des_min=p.v_des_min,
            a_lat_max=p.a_lat_max,
            a_max=p.a_max,
            b_max=p.b_max,
            b_emergency=p.b_emergency,
            min_clearance=p.min_clearance,
        )
        cc = CollisionChecker(frame, CollisionParams(score_thresh=p.score_thresh, modes=p.modes))
        traj, info = plan_along_path(ref.path, frame.ego_speed, cc, sp)
        return PlanOutput(traj, info)


# ----------------------------------------------------------------------------- composite

# name -> "module:Class" (module relative to cplan)
PATH_SOURCES = {
    "refline": "compose:RefLineSource",
    "astar": "planners.astar:AStarPath",
    "hybrid_astar": "planners.astar:HybridAStarPath",
    "rrt_star": "planners.rrt_star:RRTStarPath",
    "route": "route:RouteSource",  # route centreline from frame.extra["route_centerline"] (e.g. the nuPlan example)
}
TRAJ_PLANNERS = {
    "speed": "compose:SimpleSpeed",
    "st": "st:STPlanner",
    "lattice": "planners.lattice:LatticeTraj",
    "optim": "planners.optim:OptimTraj",
    "dwa": "planners.dwa:DWATraj",
}


def _load(spec: str):
    """Import and return the class of a "module:Class" spec relative to the cplan package."""
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(f"cplan.{mod}"), cls)


@dataclass
class CompositeParams(Params):
    """Top-level options of a composite; the pieces' own params use the "src." / "traj." / "goal." prefixes.

    Attributes:
        goal_mode: "shared" (every source gets shared_goal, so all path sources aim at the same
            point) or "own" (any other value: the source gets goal=None and uses its own goal logic).
    """

    goal_mode: str = "shared"  # "shared": every source gets shared_goal; "own": source decides


class Composite(Planner):
    """Planner `"<source>+<traj>"`: a PathSource (PATH_SOURCES) followed by a TrajPlanner (TRAJ_PLANNERS).

    For each frame: compute the shared goal (goal_mode "shared"), let the path source plan a path to it, then let the
    trajectory planner time / refine it. Overrides without a dot go to CompositeParams, `"src.<field>"` to the path
    source, `"traj.<field>"` to the trajectory planner and `"goal.<field>"` to GoalParams. Runtime errors fall back to
    a flagged constant-velocity plan (info["fallback"]); ConfigurationError is re-raised. The output info holds
    "src_ok", "src_info" and "traj_info".

    Example:
        A* path followed by the Frenet lattice, with a larger static-obstacle margin for A* and a
        shorter maximum goal look-ahead:

        ```python
        from cplan.planners import get_planner

        planner = get_planner("astar+lattice", **{"src.obs_margin": 0.5, "goal.l_max": 40.0})
        out = planner.plan(frame)  # frame: cplan.interface.PerceptionFrame
        out.traj                   # (6, 2) waypoints at t = 0.5 ... 3 s
        out.info["src_ok"]         # False if A* fell back to a straight path
        ```
    """

    Params = CompositeParams

    def __init__(self, source: str, traj: str, **overrides):
        """Build the path source and trajectory planner with their prefixed overrides.

        Args:
            source: Path source name, a key of PATH_SOURCES.
            traj: Trajectory planner name, a key of TRAJ_PLANNERS.
            **overrides: Params overrides; keys without a dot for CompositeParams, otherwise prefixed
                with "src.", "traj." or "goal.".

        Raises:
            KeyError: Unknown source or trajectory planner name.
            ValueError: Unknown prefix or unknown param name of any piece.
        """
        self.name = f"{source}+{traj}"
        own = {k: v for k, v in overrides.items() if "." not in k}
        src = {k[4:]: v for k, v in overrides.items() if k.startswith("src.")}
        trj = {k[5:]: v for k, v in overrides.items() if k.startswith("traj.")}
        gol = {k[5:]: v for k, v in overrides.items() if k.startswith("goal.")}
        bad = [k for k in overrides if "." in k and not k.startswith(("src.", "traj.", "goal."))]
        if bad:
            raise ValueError(f"{self.name}: unknown param prefixes {bad} (use src., traj., goal.)")
        if source not in PATH_SOURCES:
            raise KeyError(f"unknown path source {source!r}; known: {sorted(PATH_SOURCES)}")
        if traj not in TRAJ_PLANNERS:
            raise KeyError(f"unknown trajectory planner {traj!r}; known: {sorted(TRAJ_PLANNERS)}")
        known_goal = {f.name for f in fields(GoalParams)}
        if set(gol) - known_goal:
            raise ValueError(
                f"{self.name}: unknown params {sorted('goal.' + k for k in set(gol) - known_goal)}; "
                f"known goal params {sorted(known_goal)}"
            )
        super().__init__(**own)
        self.source = _load(PATH_SOURCES[source])(**src)
        self.traj = _load(TRAJ_PLANNERS[traj])(**trj)
        self.goal_params = replace(GoalParams(), **gol)

    def params(self) -> dict:
        """Return all resolved params, the pieces' with their prefixes."""
        out = dict(super().params())
        out.update({f"src.{k}": v for k, v in self.source.params().items()})
        out.update({f"traj.{k}": v for k, v in self.traj.params().items()})
        out.update({f"goal.{k}": v for k, v in asdict(self.goal_params).items()})
        return out

    def reset(self):
        """Reset the path source and the trajectory planner."""
        self.source.reset()
        self.traj.reset()

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan one frame: shared goal, path, then trajectory.

        Args:
            frame: The perception frame.

        Returns:
            PlanOutput with 6 waypoints; on a runtime error a constant-velocity plan with
            info["fallback"] set.

        Raises:
            ConfigurationError: A piece cannot work with this frame or these options.
        """
        from .planners.constant_velocity import ConstantVelocity

        info = {}
        try:
            goal = shared_goal(frame, self.goal_params) if self.p.goal_mode == "shared" else None
            ref = self.source.plan_path(frame, goal)
            info.update(src_ok=ref.ok, src_info=ref.info)
            out = self.traj.plan_traj(frame, ref)
            out.info = dict(info, traj_info=out.info)
            return out
        except ConfigurationError:  # misconfiguration (e.g. nuPlan-only pieces on nuScenes): fail loudly
            raise
        except Exception as e:  # never crash a whole run: brake-free constant velocity, flagged
            out = ConstantVelocity().plan(frame)
            out.info = dict(info, fallback=f"composite exception: {type(e).__name__}: {e}")
            return out
