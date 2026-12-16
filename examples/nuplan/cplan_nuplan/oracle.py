"""Oracle planners inside the nuPlan adapter (audit / diagnostics only, never a benchmark entry).

They replace the cplan planner by a trivial, known-good plan and send it through the adapter's own
machinery (start state, frame construction, output conversion dense_states / dense_from_native,
time_advance, rear-axle EgoStates, InterpolatedTrajectory), so a score drop against nuPlan's own
reference planners isolates the adapter:

- `oracle="expert"`: the expert's logged future (scenario, rear axle, 0.1 s) in the cplan frame of the measured
  ego: waypoints at 0.5 ... 3 s through dense_states (`output="waypoints"`) or the 0.1 s states through
  dense_from_native (`output="native"`). Reference: log_future_planner.
- `oracle="expert_direct"`: [current simulated EgoState] + the expert's future EgoStates, no cplan conversion at all
  (log_future_planner starts at the expert's current state instead).
- `oracle="route_idm"`: IDM along the adapter's route centreline (`frame.extra["route_centerline"]`) with the
  adapter's agents (incl. red-light boxes, constant velocity), PDM-Closed's IDM parameters and target speed = the
  adapter's speed limit; `path="centerline"`: states on the centreline from the ego's projection (PDM-Closed's
  proposal geometry, the LQR removes the offset) | `path="blend"`: the route source's pose5 blend (starts at the
  ego, as our route planners). Reference: PDM-Closed without its scorer (one proposal), nuPlan's idm_planner.

Needs the scenario (requires_scenario) only for the expert oracles.

Benchmark: nuPlan closed loop (diagnostics). Needs nuplan-devkit and tuplan_garage (examples/nuplan/README.md). No
environment variables. Frames as in the adapter: nuPlan's global frame, converted to cplan's ego frame (origin on
the rear axle, x right, y forward, metres).
"""

import logging

import numpy as np

try:
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
except ImportError as _e:  # pragma: no cover - depends on the environment
    raise ImportError(
        "cplan_nuplan.oracle needs nuplan-devkit and tuplan_garage, see examples/nuplan/README.md"
    ) from _e

from cplan.interface import PlanOutput
from cplan.vehicle import ego_vehicle

from . import frames as F
from .adapter import ClassicalNuPlanPlanner

logger = logging.getLogger(__name__)


def _curvature(xy, yaw):
    """Curvature d(yaw)/ds of a sampled path (0 where samples are closer than 1 mm)."""
    s = F.arclength(xy)
    ds = np.gradient(s)
    k = np.gradient(np.unwrap(yaw)) / np.maximum(ds, 1e-3)
    k[ds < 1e-3] = 0.0
    return k


class _OraclePlanner:
    """Stand-in for the cplan planner inside the adapter: expert replay or IDM along the route."""

    name = "oracle"

    def __init__(self, adapter, mode, output, path, idm):
        """Keep the adapter (for expert data), mode, output kind, path mode and IDM parameters."""
        self.a, self.mode, self.output, self.path, self.idm = adapter, mode, output, path, idm

    def reset(self):
        pass

    def params(self):
        return {}

    # -------------------------------------------------------------- expert
    def _expert(self, frame):
        """Plan = the expert's future in the cplan frame of the frame's ego pose (waypoints and dense states)."""
        A = self.a
        ex = A._expert_future(A._cur_iter)
        t_now = A._cur_time_us
        x0, y0, h0 = frame.extra["ego_global"]
        t = np.array([(e.time_point.time_us - t_now) * 1e-6 for e in ex])
        xy_g = np.array([[e.rear_axle.x, e.rear_axle.y] for e in ex])
        yaw_g = np.array([e.rear_axle.heading for e in ex])
        xy = F.global_to_local(xy_g, (x0, y0), h0)
        yaw = np.unwrap(np.r_[np.pi / 2, F.yaw_global_to_local(yaw_g, h0)])
        v = np.array([e.dynamic_car_state.rear_axle_velocity_2d.x for e in ex])
        acc = np.array([e.dynamic_car_state.rear_axle_acceleration_2d.x for e in ex])
        T = np.r_[0.0, t]
        XY = np.vstack([[0.0, 0.0], xy])
        V = np.r_[frame.ego_speed, v]
        Acc = np.r_[frame.ego_accel, acc]
        K = _curvature(XY, yaw)
        tw = np.arange(1, 7) * 0.5
        wp = np.stack([np.interp(tw, T, XY[:, 0]), np.interp(tw, T, XY[:, 1])], 1)
        info = dict(oracle="expert")
        if self.output == "native":
            info["dense"] = dict(t=T, xy=XY, yaw=yaw, v=V, a=Acc, kappa=K)
        return PlanOutput(wp, info)

    # -------------------------------------------------------------- route + IDM
    def _route_idm(self, frame):
        """Plan = IDM along the route centreline (or its pose5 blend) behind the nearest agent in the corridor."""
        from cplan.route import RouteSource

        p = self.idm
        line = np.asarray(frame.extra["route_centerline"], float)
        if self.path == "blend":
            src = RouteSource(blend_mode="pose5", blend_dist=10.0, blend_time=2.0)
            line = src.plan_path(frame).path
        s_l = F.arclength(line)
        keep = np.r_[True, np.diff(s_l) > 1e-6]
        line, s_l = line[keep], s_l[keep]
        if len(line) < 2 or s_l[-1] < 1.0:
            line = np.array([[0.0, 0.0], [0.0, 200.0]])
            s_l = F.arclength(line)
        # extend straight by 100 m (route end)
        d_end = line[-1] - line[-2]
        d_end = d_end / max(np.linalg.norm(d_end), 1e-9)
        line = np.vstack([line, line[-1] + np.outer(np.arange(1, 101, 1.0), d_end)])
        s_l = F.arclength(line)
        sq = np.arange(0.0, s_l[-1], 0.25)
        P = F.interp_polyline(line, s_l, sq)
        tan = np.gradient(P, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        hd = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
        kap = np.gradient(hd) / 0.25
        e = ego_vehicle()
        hw = e.width / 2 + p["corridor_margin"]
        ag = frame.agents
        virt = np.asarray(frame.extra.get("virtual_agents", np.zeros(len(ag), bool)), bool)
        # projection of the ego (origin) onto the path
        s_e = float(sq[np.argmin(np.linalg.norm(P, axis=1))]) if self.path == "centerline" else 0.0
        v = max(float(frame.ego_speed), 0.0)
        v_des = float(frame.extra.get("speed_limit", 15.0))
        v_cap = None
        if p["a_lat"] > 0:  # curve speed cap: v(s) <= sqrt(a_lat / |kappa|), reachable with b_comf braking ahead
            kk = np.abs(kap)
            # smooth the curvature over +-2 m (0.25 m samples) against vertex noise
            kk = np.convolve(kk, np.ones(17) / 17, mode="same")
            vc = np.sqrt(p["a_lat"] / np.maximum(kk, 1e-4))
            v_cap = vc.copy()
            for i in range(len(v_cap) - 2, -1, -1):  # backward pass: v(s)^2 <= v(s + ds)^2 + 2 b ds
                v_cap[i] = min(v_cap[i], np.sqrt(v_cap[i + 1] ** 2 + 2 * p["b_comf"] * 0.25))
        dt, n = 0.1, int(round(p["horizon"] / 0.1))
        S, Vv, Aa = [s_e], [v], []
        corners0 = F.box_corners(ag.xy, ag.yaw, ag.size[:, 0], ag.size[:, 1]) if len(ag) else np.zeros((0, 4, 2))
        lead_s, lead_v = None, 0.0
        for k in range(n):
            t = k * dt
            if k % p["lead_update"] == 0:
                lead_s, lead_v = np.inf, 0.0
                if len(ag):
                    c = corners0 + (ag.vel * t)[:, None, :]
                    pts = np.concatenate([c, (ag.xy + ag.vel * t)[:, None]], 1).reshape(-1, 2)  # (5N, 2)
                    # nearest path sample for every point (path within 120 m ahead only)
                    d2 = ((pts[:, None, :] - P[None, :, :]) ** 2).sum(-1)
                    j = d2.argmin(1)
                    rel = pts - P[j]
                    dlat = tan[j, 0] * rel[:, 1] - tan[j, 1] * rel[:, 0]
                    slon = sq[j] + (tan[j] * rel).sum(1)
                    dlat, slon = dlat.reshape(-1, 5), slon.reshape(-1, 5)
                    far = np.sqrt(d2.min(1)).reshape(-1, 5).min(1) > 10.0
                    hit = ((dlat.min(1) <= hw) & (dlat.max(1) >= -hw)) & ~far
                    ahead = slon[:, 4] > S[-1]
                    sel = hit & ahead
                    if sel.any():
                        gaps = slon[sel].min(1)
                        i = int(np.argmin(gaps))
                        idx = np.flatnonzero(sel)[i]
                        lead_s = float(gaps[i])
                        jj = int(j.reshape(-1, 5)[idx, 4])
                        lead_v = 0.0 if virt[idx] else float(max(np.dot(ag.vel[idx], tan[jj]), 0.0))
            gap = lead_s - (S[-1] + e.front)
            vv = Vv[-1]
            v_t = v_des if v_cap is None else min(v_des, float(np.interp(S[-1] + e.front, sq, v_cap)))
            if np.isfinite(gap):
                s_star = p["s0"] + vv * p["T"] + vv * (vv - lead_v) / (2 * np.sqrt(p["a_max"] * p["b"]))
                acc = p["a_max"] * (1 - (vv / max(v_t, 0.1)) ** 4 - (max(s_star, 0.0) / max(gap, 0.1)) ** 2)
            else:
                acc = p["a_max"] * (1 - (vv / max(v_t, 0.1)) ** 4)
            acc = float(np.clip(acc, -p["b_hard"], p["a_max"]))
            vn = max(vv + acc * dt, 0.0)
            acc = (vn - vv) / dt
            S.append(S[-1] + 0.5 * (vv + vn) * dt)
            Vv.append(vn)
            Aa.append(acc)
        S, Vv = np.array(S), np.array(Vv)
        Aa = np.r_[Aa, Aa[-1]]
        T = np.arange(n + 1) * dt
        xy = np.stack([np.interp(S, sq, P[:, 0]), np.interp(S, sq, P[:, 1])], 1)
        yaw = np.interp(S, sq, hd)
        K = np.interp(S, sq, kap)
        if self.path == "blend":
            xy[0] = 0.0
        tw = np.arange(1, 7) * 0.5
        wp = np.stack([np.interp(tw, T, xy[:, 0]), np.interp(tw, T, xy[:, 1])], 1)
        info = dict(oracle="route_idm", lead=float(lead_s) if lead_s is not None else None)
        if self.output == "native":
            info["dense"] = dict(t=T, xy=xy, yaw=yaw, v=Vv, a=Aa, kappa=K)
        return PlanOutput(wp, info)

    def plan(self, frame):
        """Return the oracle's PlanOutput for the frame."""
        return self._expert(frame) if self.mode == "expert" else self._route_idm(frame)


class ClassicalNuPlanOracle(ClassicalNuPlanPlanner):
    """ClassicalNuPlanPlanner with an oracle in place of the cplan planner (see the module docstring).

    Diagnostics only; `requires_scenario` is True, so nuPlan passes the scenario (needed by the expert
    oracles and `expert_anchor`).
    """

    requires_scenario: bool = True

    def __init__(
        self,
        scenario=None,
        oracle: str = "expert",
        output: str = "native",
        path: str = "centerline",
        idm_a_max: float = 1.5,
        idm_b: float = 3.0,
        idm_T: float = 1.5,
        idm_s0: float = 1.0,
        idm_b_hard: float = 8.0,
        idm_corridor_margin: float = 0.0,
        idm_lead_update: int = 1,
        idm_horizon: float = 8.0,
        idm_a_lat: float = 0.0,
        idm_b_comf: float = 2.0,
        expert_anchor: bool = False,
        **adapter_kw,
    ):
        """Configure the oracle; all other options go to ClassicalNuPlanPlanner.

        Args:
            scenario: nuPlan scenario (passed by nuPlan because `requires_scenario` is True).
            oracle: `"expert"`, `"expert_direct"` or `"route_idm"` (see the module docstring).
            output: `"native"` (dense states through dense_from_native) or `"waypoints"` (6 waypoints
                through dense_states); sets the adapter's native_dense.
            path: route_idm only: `"centerline"` or `"blend"` (pose5 route blend).
            idm_a_max: IDM maximum acceleration (m/s^2).
            idm_b: IDM comfortable deceleration (m/s^2).
            idm_T: IDM time headway (s).
            idm_s0: IDM minimum gap (m).
            idm_b_hard: Deceleration limit (m/s^2).
            idm_corridor_margin: Lateral margin (m) added to half the ego width for lead detection.
            idm_lead_update: Re-detect the lead every this many 0.1 s steps.
            idm_horizon: IDM rollout length (s).
            idm_a_lat: Lateral acceleration (m/s^2) for a curve speed cap; 0 = off.
            idm_b_comf: Deceleration (m/s^2) for reaching the curve speed cap.
            expert_anchor: Start each plan from the expert's state at the current iteration instead of the
                measured one.
            **adapter_kw: ClassicalNuPlanPlanner options; `planner_name` defaults to `"constant_velocity"`
                (built, then replaced by the oracle) and `planner_params` is dropped.

        Raises:
            AssertionError: For an unknown oracle, output or path.
        """
        adapter_kw.setdefault("planner_name", "constant_velocity")
        adapter_kw.pop("planner_params", None)
        super().__init__(**adapter_kw)
        assert oracle in ("expert", "expert_direct", "route_idm"), oracle
        assert output in ("native", "waypoints"), output
        assert path in ("centerline", "blend"), path
        self._scenario = scenario
        self._oracle, self._output, self._path = oracle, output, path
        self._opt["native_dense"] = output == "native"
        self._idm = dict(
            a_max=idm_a_max,
            b=idm_b,
            T=idm_T,
            s0=idm_s0,
            b_hard=idm_b_hard,
            corridor_margin=idm_corridor_margin,
            lead_update=int(idm_lead_update),
            horizon=idm_horizon,
            a_lat=float(idm_a_lat),
            b_comf=float(idm_b_comf),
        )
        self._expert_anchor = bool(expert_anchor)

    def name(self) -> str:
        """Return the nuPlan planner name, `Oracle[<oracle>,<output>,<path>]`."""
        return f"Oracle[{self._oracle},{self._output},{self._path}]"

    def initialize(self, initialization):
        """Reset the adapter per scenario, then put the oracle in place of the cplan planner."""
        super().initialize(initialization)
        self._planner = _OraclePlanner(
            self, "expert" if self._oracle.startswith("expert") else "route_idm", self._output, self._path, self._idm
        )
        self._expert_cache = None

    def _expert_future(self, it, horizon=8.0):
        """Expert EgoStates after the current time up to `horizon` s (cached per scenario, deduplicated by time)."""
        sc = self._scenario
        if self._expert_cache is None:
            ex = list(sc.get_expert_ego_trajectory())
            try:
                ex += list(sc.get_ego_future_trajectory(len(ex) - 1, horizon))[:]
            except Exception:  # noqa: BLE001
                logger.warning("oracle: no expert future beyond the scenario end")
            # deduplicate by time
            seen, out = set(), []
            for e in ex:
                if e.time_point.time_us not in seen:
                    seen.add(e.time_point.time_us)
                    out.append(e)
            out.sort(key=lambda e: e.time_point.time_us)
            self._expert_cache = out
            self._expert_t = np.array([e.time_point.time_us for e in out])
        t_now = self._cur_time_us
        sel = (self._expert_t > t_now) & (self._expert_t <= t_now + horizon * 1e6 + 1)
        fut = [e for e, k in zip(self._expert_cache, sel) if k]
        if len(fut) < 2:
            fut = self._expert_cache[-2:]
        return fut

    def _start_state(self, ego_state):
        """Adapter start state, or with expert_anchor the expert's state at the current iteration."""
        if not self._expert_anchor:
            return super()._start_state(ego_state)
        # the expert's state at the current time (log_future_planner's first state) instead of the measured one
        e = self._scenario.get_ego_state_at_iteration(self._cur_iter)
        dyn = e.dynamic_car_state
        return (
            float(e.rear_axle.x),
            float(e.rear_axle.y),
            float(e.rear_axle.heading),
            float(dyn.rear_axle_velocity_2d.x),
            float(dyn.rear_axle_acceleration_2d.x),
            float(dyn.angular_velocity),
            "expert",
            0.0,
        )

    def compute_planner_trajectory(self, current_input):
        """Return the oracle trajectory for this step (expert_direct: the expert's EgoStates, no conversion)."""
        ego_state, _ = current_input.history.current_state
        self._cur_iter = int(current_input.iteration.index)
        self._cur_time_us = ego_state.time_point.time_us
        if self._oracle == "expert_direct":
            if self._route is None:
                self._init_route(ego_state)
            fut = self._expert_future(self._cur_iter)
            return InterpolatedTrajectory([ego_state] + list(fut))
        return super().compute_planner_trajectory(current_input)
