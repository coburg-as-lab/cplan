"""Path source "route" (cplan.compose.PATH_SOURCES): a route centreline given with the frame as the reference path.

Shared component (any adapter that knows the route). Dependencies: numpy only. No environment variables. Frame:
cplan's ego frame (origin = planned point, x right, y forward, metres).

The adapter puts the part of the route centreline ahead of the ego into frame.extra["route_centerline"]: a (P, 2)
polyline in the cplan frame starting at the ego's projection onto the centreline (the ego is usually not exactly on
it). The nuPlan example (cplan_nuplan.adapter) computes it once per scenario with PDM-Closed's method (route
roadblock correction + Dijkstra over the on-route lanes from the starting lane).

This source returns that polyline, optionally blended so it starts at the ego:

- `blend_dist = 0` (default): the centreline itself (lattice: Frenet frame on the lane centre, the ego's lateral
  offset becomes d0, lane offsets +-3.5 m line up with neighbouring lanes).
- `blend_dist > 0`, `blend_mode="position"`: path(s) = centreline(s) + (ego - centreline(0)) (1 - smoothstep(s /
  blend_dist)): starts exactly at the ego with the centreline's heading and joins it after blend_dist m (optim's path
  conditioning prepends the ego origin to a path that does not start there, which would make a sideways kink).
- `blend_mode="pose"`: path(s) = centreline(s) + d(s) n(s) (n = left normal of the centreline) with the cubic
  Hermite d(s) = d0 h00(s/L) + L d0' h10(s/L) for s < L, 0 beyond: starts at the ego with the ego's heading (d0 =
  lateral offset, d0' = (1 - kappa0 d0) tan(heading error)) and joins the centreline with matching heading after
  L = max(blend_dist, blend_time * ego speed) m. Re-planned every cycle this is a path-following feedback law in
  space (the reference always starts where the car is and how it points; offset dynamics d'' = -6 d / L^2 - 4 d' /
  L, damping 0.82), so the trajectory planner never has to remove a heading error within its first centimetres
  (the lattice's Frenet candidates otherwise turn sharply at standstill and all fail the curvature check). Heading
  errors above pose_max_heading fall back to "position".
- `blend_mode="pose5"`: as "pose" with a quintic Hermite d(s) that also matches the ego's current path curvature
  at s = 0 (d0'' from the inverse Frenet transform of kappa_ego = `frame.extra["ego_curvature"]`, the
  steering-angle curvature tan(steer) / wheel base, e.g. set by the nuPlan adapter; else yaw rate / speed), clipped to
  +-pose5_kappa_max, and joins the centreline with d = d' = d'' = 0 (curvature-continuous at both ends). The cubic
  blend's start curvature is set by d0 and d0' alone and jumps from one 0.1 s replanning cycle to the next; the
  trajectory planners then start every plan with a curvature the car (steering angle) does not have, which
  nuPlan's LQR tracker can only follow with a lag.

Frames without "route_centerline" (e.g. nuScenes): `missing="error"` (default) raises ConfigurationError,
which cplan.compose.Composite re-raises (fails loudly); `missing="refline"` falls back to the map
reference line of cplan.refline (shared goal's line if given), flagged ok=False.
"""

from dataclasses import dataclass

import numpy as np

from .compose import PathResult, PathSource
from .planners.base import ConfigurationError, Params


@dataclass
class RouteSourceParams(Params):
    """Parameters of [`RouteSource`][cplan.route.RouteSource] (see the module docstring for the blend modes).

    Attributes:
        length: Metres of centreline returned (consumers extend it straight beyond its end).
        blend_dist: Blend length (m); 0 returns the raw centreline, > 0 starts the path at the ego and joins
            the centreline after this distance.
        blend_mode: `"position"`, `"pose"` or `"pose5"`.
        blend_time: Pose modes: blend length at least `blend_time * ego speed` (s).
        pose_max_heading: Pose modes: larger heading errors (rad) fall back to the position blend.
        pose5_kappa_max: Pose5 mode: cap on the absolute start curvature (1/m).
        missing: Without `frame.extra["route_centerline"]`: `"error"` (ConfigurationError) or
            `"refline"` (map reference line, flagged ok=False).
    """

    length: float = 120.0  # m of centreline returned (consumers extend straight beyond its end)
    blend_dist: float = 0.0  # m, 0 = raw centreline; > 0 = start at the ego and join the centreline after this
    blend_mode: str = "position"  # "position" | "pose" (see module docstring)
    blend_time: float = 0.0  # s, pose mode: blend length at least blend_time * ego speed
    pose_max_heading: float = 1.0  # rad, pose mode: larger heading errors -> position blend
    pose5_kappa_max: float = 0.2  # 1/m, pose5 mode: |start curvature| cap (lattice kappa_max)
    missing: str = "error"  # no route in frame.extra: "error" (ConfigurationError) | "refline"


def _smoothstep(u):
    """Cubic smoothstep 3u^2 - 2u^3 of u clipped to [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


class RouteSource(PathSource):
    """Path source returning the route centreline an adapter puts into `frame.extra` (e.g. the nuPlan example).

    Construct with keyword overrides of [`RouteSourceParams`][cplan.route.RouteSourceParams], e.g.
    `RouteSource(blend_mode="pose5", blend_dist=10.0)`; as part of a composite planner the name is
    `"route+<trajectory planner>"` with params `src.<field>`.
    """

    name = "route"
    Params = RouteSourceParams

    def plan_path(self, frame, goal=None):
        """Return the route centreline ahead of the ego, optionally blended to start at the ego.

        Args:
            frame: PerceptionFrame; reads `frame.extra["route_centerline"]` ((P, 2), cplan frame), and for the
                pose blends `ego_speed`, `ego_yaw_rate` and `extra["ego_curvature"]`.
            goal: Shared goal of a composite; only used by the `missing="refline"` fallback.

        Returns:
            PathResult with the (K, 2) path (at most `length` m), ok=False for the straight-ahead fallback
            (fewer than 2 finite distinct points) or the refline fallback, and diagnostics in `info`.

        Raises:
            ConfigurationError: If the route is missing and `missing="error"`, or `blend_mode` is unknown.
        """
        p = self.p
        line = frame.extra.get("route_centerline") if isinstance(frame.extra, dict) else None
        if line is None:
            if p.missing == "refline":
                from .compose import RefLineSource

                res = RefLineSource().plan_path(frame, goal)
                return PathResult(res.path, False, dict(res.info, route="missing -> refline"))
            raise ConfigurationError(
                "path source 'route' needs frame.extra['route_centerline'] (set by an adapter such as the "
                "nuPlan example's); without a route use refline or route with missing='refline'"
            )
        line = np.asarray(line, float).reshape(-1, 2)
        line = line[np.isfinite(line).all(1)]
        if len(line) >= 2:
            line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]]
        if len(line) < 2:
            return PathResult(np.array([[0.0, 0.0], [0.0, p.length]]), False, dict(route="degenerate -> straight"))
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        keep = s <= p.length + 1e-9
        keep[:2] = True
        line, s = line[keep], s[keep]
        info = dict(route_len=float(s[-1]), route_offset=float(np.linalg.norm(line[0])))
        if p.blend_mode not in ("position", "pose", "pose5"):
            raise ConfigurationError(f"route: unknown blend_mode {p.blend_mode!r}")
        if p.blend_mode in ("pose", "pose5") and p.blend_dist > 0:
            v0 = float(frame.ego_speed) if np.isfinite(frame.ego_speed) else 0.0
            L = max(p.blend_dist, p.blend_time * max(v0, 0.0))
            k_ego = None
            if p.blend_mode == "pose5":
                k_ego = frame.extra.get("ego_curvature")
                if k_ego is None or not np.isfinite(k_ego):
                    w0 = float(frame.ego_yaw_rate) if np.isfinite(frame.ego_yaw_rate) else 0.0
                    k_ego = w0 / max(v0, 1.0)
                k_ego = float(np.clip(k_ego, -p.pose5_kappa_max, p.pose5_kappa_max))
            res = _pose_blend(line, s, L, p.pose_max_heading, k_ego)
            if res is not None:
                line, binfo = res
                info.update(binfo, blend_dist=L, blend_mode=p.blend_mode)
                return PathResult(line, True, info)
            info["blend_pose_skipped"] = True
        if p.blend_dist > 0:
            off = -line[0]  # vector centreline start -> ego (origin)
            line = line + off[None] * (1.0 - _smoothstep(s / p.blend_dist))[:, None]
            info["blend_dist"] = p.blend_dist
        return PathResult(line, True, info)


def _pose_blend(line, s, L, max_heading, k_ego=None):
    """Blend a centreline (P, 2) with arclength s into a path starting at the ego (origin, heading +y).

    k_ego None: cubic Hermite (mode "pose"); else quintic matching the path curvature k_ego at the ego
    ("pose5"); see the module docstring. Returns (path, info), or None if the heading error exceeds max_heading.
    """
    tan = np.gradient(line, s, axis=0)
    tan = tan / np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)  # left normal
    th = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    dth = float((np.pi / 2 - th[0] + np.pi) % (2 * np.pi) - np.pi)  # ego heading - centreline heading
    if abs(dth) > max_heading:
        return None
    d0 = float(np.dot(-line[0], nrm[0]))
    k0 = float((th[1] - th[0]) / max(s[1] - s[0], 1e-9)) if len(s) > 1 else 0.0
    dd0 = (1.0 - k0 * d0) * np.tan(dth)
    u = np.clip(s / max(L, 1e-6), 0.0, 1.0)
    if k_ego is None:
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        d = d0 * h00 + L * dd0 * h10
        extra = {}
    else:
        # inverse Frenet transform (Werling et al. 2010, kappa_r' ~ 0): d'' giving the path curvature k_ego at s = 0.
        # Start heading / curvature of the centreline from central differences (th[0] is a one-sided difference,
        # half a sample late, which halves k0 on an arc)
        if len(s) > 2:
            k0 = float((th[2] - th[1]) / max(s[2] - s[1], 1e-9))
            th_s = th[1] - k0 * (s[1] - s[0])
            dth = float((np.pi / 2 - th_s + np.pi) % (2 * np.pi) - np.pi)
            dd0 = (1.0 - k0 * d0) * np.tan(dth)
        q = 1.0 - k0 * d0
        c = np.cos(dth)
        ddd0 = -k0 * dd0 * np.tan(dth) + q / c**2 * (k_ego * q / c - k0)
        h0 = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
        h1 = u - 6 * u**3 + 8 * u**4 - 3 * u**5
        h2 = 0.5 * u**2 - 1.5 * u**3 + 1.5 * u**4 - 0.5 * u**5
        d = d0 * h0 + L * dd0 * h1 + L * L * ddd0 * h2
        extra = dict(blend_k_ego=round(float(k_ego), 4), blend_dd0=round(float(ddd0), 4))
    path = line + d[:, None] * nrm
    path[0] = 0.0  # exactly at the ego (removes projection round-off)
    return path, dict(blend_d0=round(d0, 3), blend_dth=round(dth, 4), **extra)
