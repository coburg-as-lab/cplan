"""Reference lines from the BEV map masks, and a Frenet frame along them.

Shared component: the "refline" path source (cplan.compose), the shared goal of the composites and
the Frenet-based planners (lattice, optim, dwa, st) build on it. UniAD-style perception gives no
lane centrelines and no HD map, only BEV masks (drivable, divider, crossing, contour) and the
navigation command. Usage:

```python
line, info = reference_line(frame)        # (P, 2) polyline from the ego, info dict
F = Frenet(line)
s, d = F.to_sd(xy)                        # project points
xy = F.to_xy(s, d)                        # and back
F.heading(s), F.curvature(s)
yaw_rate_line(frame)                      # the fallback line alone
```

Method (details in [`reference_line`][cplan.refline.reference_line]): a fan of clothoid-like candidate paths from the
ego pose, scored on the drivable mask (distance driven before leaving it, plus small tie-breakers), filtered by the
navigation command, with the current heading extended by the yaw rate as fallback when the masks are poor. Optional
road following (shift the line to keep the distance to a drivable edge) exists but is off by default, as the ragged
mask edges made the line fit ground-truth ego paths worse on straight roads. The divider layer is not used:
ground-truth ego paths lie on it about as often as on random drivable cells, so it is no reliable lane boundary.

Conventions: the planning frame of cplan.interface (ego at the origin heading +y, x right, metres;
yaw in rad from +x). The Frenet lateral offset d is positive to the LEFT of the line (for a line
straight ahead: d = -x). Command indices as UniAD: LEFT = 1, RIGHT = 0, STRAIGHT = 2.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter1d

from .interface import LANE_GRID, MAP_GRID, PerceptionFrame

LEFT, RIGHT, STRAIGHT = 1, 0, 2  # UniAD command indices


@dataclass
class RefLineParams:
    """Parameters of the reference-line extraction (see reference_line).

    Attributes:
        lookahead: Length in metres of each candidate path scored on the masks.
        step: Spacing in metres between candidate path samples.
        total_length: Length in metres to which the chosen line is extended straight.
        curvatures: Target curvatures in 1/m of the fan (each used with both signs, clipped to
            kappa_max).
        onsets: Distances in metres driven straight before the curvature ramp starts.
        ramp_len: Length in metres of the linear curvature transition (clothoid-like).
        max_turn_deg: Heading change in degrees after which a candidate continues straight.
        kappa_max: Maximum curvature in 1/m (about the nuScenes vehicle's ~5 m turning radius).
        v_curv_min: Speed floor in m/s when turning the yaw rate into a curvature.
        corridor_half: Half width in metres of the lateral corridor sampled on the drivable mask.
        exit_window: Arclength in metres a corridor must be off the drivable mask before the
            candidate counts as having left the road.
        dt_cap: Cap in metres of the distance-to-edge bonus.
        w_dt: Weight of the distance-to-edge bonus.
        w_contour: Weight of the predicted road-boundary (contour mask) penalty.
        w_kappa: Penalty per 1/m of target curvature (prefers simpler paths).
        cmd_rule: How candidates are classified by the command: "lateral3s" (the rule of UniAD's
            planning labels: lateral offset at the expected 3 s travel distance >= cmd_lat is right,
            <= -cmd_lat is left, else straight) or "heading" (heading change, see turn_deg and
            straight_max_deg).
        cmd_lat: Lateral threshold in metres of "lateral3s".
        cmd_t: Horizon in seconds of "lateral3s".
        cmd_a_min: Lower clip in m/s^2 of the CAN-bus acceleration used for the travel distance.
        cmd_a_max: Upper clip in m/s^2 of that acceleration.
        cmd_s_min: Minimum travel distance in metres considered by "lateral3s".
        turn_deg: Heading change in degrees that makes a candidate a left / right turn ("heading").
        straight_max_deg: Largest heading change in degrees still compatible with "straight"
            ("heading").
        min_cmd_score: Score the best candidate of the commanded class must reach to be used;
            otherwise the best candidate overall is taken.
        min_score: Fraction of `lookahead` the best candidate must stay on the drivable mask;
            below it the masks are deemed useless and the fallback line is used.
        min_drivable_cells: Minimum number of drivable cells within near_radius of the ego,
            otherwise fallback.
        near_radius: Radius in metres around the ego for min_drivable_cells.
        follow_road: Road following: "off" (default), "near_edge" (keep the distance to the edge
            nearer at the ego) or "centre" (keep the offset from the road centre).
        ray_half: Length in metres of the lateral rays used to find road edges.
        ray_step: Sample spacing in metres along the lateral rays.
        road_min_width: Road widths in metres below this are treated as mask noise.
        road_max_width: Road widths in metres above this (junctions, open areas) are ignored.
        max_shift: Clip in metres of the road-following shift.
        smooth_len: Arclength in metres over which the shift fades in (the line starts at the ego
            with its heading).
    """

    lookahead: float = 40.0  # m of path scored on the masks
    step: float = 0.5  # m between path samples
    total_length: float = 120.0  # m, line extended straight to this length
    curvatures: tuple = (0.0, 0.005, 0.01, 0.02, 0.033, 0.05, 0.07, 0.1, 0.14)  # 1/m, both signs
    onsets: tuple = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)  # m driven straight before the curvature ramp
    ramp_len: float = 5.0  # m, linear curvature transition (clothoid-like)
    max_turn_deg: float = 100.0  # heading change cap of one candidate
    kappa_max: float = 0.2  # 1/m (Renault Zoe turning radius ~5 m)
    v_curv_min: float = 2.0  # m/s, speed floor when turning yaw rate into curvature
    corridor_half: float = 0.9  # m, lateral corridor samples (half ego width)
    exit_window: float = 3.0  # m off drivable before a candidate counts as "left the road"
    dt_cap: float = 1.5  # m, cap of the distance-to-edge bonus
    w_dt: float = 0.2  # weight of the distance-to-edge bonus
    w_contour: float = 0.5  # weight of the predicted road-boundary (contour) penalty
    w_kappa: float = 0.5  # per 1/m of target curvature (prefer simpler paths)
    # "lateral3s": benchmark rule (UniAD get_sdc_planning_label): lateral offset at the expected 3 s
    # travel distance >= cmd_lat -> right / <= -cmd_lat -> left; "heading": heading-change rule
    # (turn_deg, straight_max_deg)
    cmd_rule: str = "lateral3s"
    cmd_lat: float = 2.0  # m, the benchmark's threshold
    cmd_t: float = 3.0  # s, the benchmark's horizon
    cmd_a_min: float = -4.0  # m/s^2, clip of the CAN-bus accel used for the travel distance
    cmd_a_max: float = 2.0  # m/s^2, upper clip of that accel
    cmd_s_min: float = 3.0  # m, minimum travel distance considered
    turn_deg: float = 20.0  # |heading change| that makes a candidate a left/right turn
    straight_max_deg: float = 45.0  # |heading change| still compatible with "go straight"
    min_cmd_score: float = 0.6  # best commanded candidate must reach this score
    min_score: float = 0.35  # below this the masks are deemed useless -> fallback
    min_drivable_cells: int = 50  # drivable cells within near_radius of the ego
    near_radius: float = 10.0  # m, radius around the ego for min_drivable_cells
    follow_road: str = "off"  # "near_edge" | "centre" | "off" (see _follow_road; off is best on train)
    ray_half: float = 12.0  # m, lateral ray length for road edges
    ray_step: float = 0.25  # m, sample spacing along the lateral rays
    road_min_width: float = 2.5  # m, narrower = mask noise
    road_max_width: float = 20.0  # m, wider = intersection / open area, ignored
    max_shift: float = 2.0  # m, clip of the road-following shift
    smooth_len: float = 10.0  # m, fade-in of the shift (line starts at the ego with its heading)


def _integrate(kappa, step, yaw0=np.pi / 2):
    """Positions (K, N+1, 2) and headings (K, N+1) from curvature samples (K, N) at spacing `step`."""
    yaw = yaw0 + np.concatenate([np.zeros((len(kappa), 1)), np.cumsum(kappa * step, axis=1)], axis=1)
    ym = 0.5 * (yaw[:, 1:] + yaw[:, :-1])
    d = np.stack([np.cos(ym), np.sin(ym)], -1) * step
    xy = np.concatenate([np.zeros((len(kappa), 1, 2)), np.cumsum(d, axis=1)], axis=1)
    return xy, yaw


def _ego_curvature(frame, p: RefLineParams) -> float:
    """Current path curvature (1/m) from yaw rate / speed (speed floored at v_curv_min), clipped to kappa_max."""
    v = float(frame.ego_speed) if np.isfinite(frame.ego_speed) else 0.0
    w = float(frame.ego_yaw_rate) if np.isfinite(frame.ego_yaw_rate) else 0.0
    return float(np.clip(w / max(v, p.v_curv_min), -p.kappa_max, p.kappa_max))


def _fan(p: RefLineParams, kappa0):
    """Curvature samples (K, N) of the candidate fan and (onset, target curvature) per candidate."""
    n = int(round(p.lookahead / p.step))
    s = (np.arange(n) + 0.5) * p.step
    targets = sorted({float(np.clip(sg * k, -p.kappa_max, p.kappa_max)) for k in p.curvatures for sg in (1, -1)})
    cand, meta = [], []
    for onset in p.onsets:
        for kt in targets:
            if kt == 0.0 and onset > 0:
                continue  # straight line already covered by onset 0
            ka = kappa0 if onset == 0 else 0.0  # onset-0 candidates start at the ego's curvature
            ramp = np.clip((s - onset) / max(p.ramp_len, 1e-6), 0, 1)
            cand.append(np.where(s < onset, 0.0, ka + (kt - ka) * ramp))
            meta.append((onset, kt))
    cand.append(np.full(n, kappa0))  # the pure yaw-rate arc
    meta.append((0.0, kappa0))
    kap = np.array(cand)
    turn = np.cumsum(kap * p.step, axis=1)
    kap = np.where(np.abs(turn) > np.deg2rad(p.max_turn_deg), 0.0, kap)  # cap the heading change
    return kap, np.array(meta)


def _extend(xy, total_length):
    """Extend a polyline straight along its last segment to arclength >= total_length."""
    if len(xy) < 2:
        return xy
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    if length >= total_length:
        return xy
    d = xy[-1] - xy[-2]
    d = d / max(np.linalg.norm(d), 1e-9)
    extra = total_length - length
    n = max(int(np.ceil(extra)), 1)
    return np.concatenate([xy, xy[-1] + d * np.linspace(extra / n, extra, n)[:, None]], 0)


def yaw_rate_line(frame: PerceptionFrame, p: Optional[RefLineParams] = None) -> np.ndarray:
    """Build the fallback line: the current heading extended with the yaw rate.

    An arc of the current curvature (yaw rate / max(speed, v_curv_min), clipped to kappa_max)
    until the heading has turned by max_turn_deg, then straight up to total_length.

    Args:
        frame: The perception frame (ego_speed and ego_yaw_rate are used).
        p: Parameters; None uses RefLineParams() defaults.

    Returns:
        (P, 2) float array of points in metres starting at the ego (0, 0).
    """
    p = p or RefLineParams()
    n = int(round(p.lookahead / p.step))
    k = np.full((1, n), _ego_curvature(frame, p))
    k = np.where(np.abs(np.cumsum(k * p.step, axis=1)) > np.deg2rad(p.max_turn_deg), 0.0, k)
    xy, _ = _integrate(k, p.step)
    return _extend(xy[0], p.total_length)


def reference_line(frame: PerceptionFrame, command: Optional[int] = None, params: Optional[RefLineParams] = None):
    """Extract a reference line from the map masks, guided by the navigation command.

    The line starts at the ego (0, 0) with heading +y. Never raises: any error yields the fallback.

    1. Fan of candidate paths: straight for an onset distance, linear curvature ramp to a target
       curvature, constant curvature until the heading turned by max_turn_deg, then straight.
       Onset-0 candidates start at the ego's current curvature; the yaw-rate arc is included.
    2. Score on the masks: arclength driven before a corridor across the ego width has been off
       the drivable mask for exit_window m (normalised); tie-breakers: capped distance to the
       drivable edge ("stay well inside", not "drive in the middle"), predicted road-boundary
       (contour) hits, target curvature. The divider layer is not used.
    3. Command: by default the benchmark's own rule: a candidate's lateral offset at the distance
       the ego is expected to travel in 3 s (CAN speed and accel) is >= cmd_lat (right),
       <= -cmd_lat (left) or in between (straight); cmd_rule="heading" uses heading-change
       classes (left > +turn_deg, right < -turn_deg, straight |change| <= straight_max_deg). Best of
       the commanded class if it scores >= min_cmd_score, else the best overall (commands are also
       issued for gentle bends and lane changes).
    4. Optional road following: shift the line so the ego keeps its distance to the nearer
       drivable edge (or its offset from the road centre) along the line.
    5. Fallback (few drivable cells near the ego, ego off drivable, best candidate leaves the
       drivable area early, or any error): yaw_rate_line.

    Args:
        frame: The perception frame (drivable and contour masks, CAN-bus speed, acceleration and
            yaw rate).
        command: Navigation command (RIGHT = 0, LEFT = 1, STRAIGHT = 2); None uses frame.command.
        params: Parameters; None uses RefLineParams() defaults.

    Returns:
        Tuple (line, info): line is a (P, 2) float array in metres, at least total_length long;
        info a dict with "method" ("mask" or "fallback"), "reason" for a fallback and, when the fan
        was scored, the chosen candidate's "onset", "kappa", "kappa0", "score", "s_exit",
        "turn_deg", "command_class_used" (and "cmd_s3" with "lateral3s", "shift_max" /
        "shift_valid" with road following).
    """
    p = params or RefLineParams()
    command = frame.command if command is None else command
    info = dict(method="mask")
    try:
        return _from_masks(frame, command, p, info)
    except Exception as e:  # noqa: BLE001
        info.update(method="fallback", reason=f"error: {type(e).__name__}: {e}")
        return yaw_rate_line(frame, p), info


_CELL_CENTRES = None


def _cell_centres():
    """Centres (200, 200, 2) of all MAP_GRID cells (cached)."""
    global _CELL_CENTRES
    if _CELL_CENTRES is None:
        r, c = np.mgrid[0 : MAP_GRID.size, 0 : MAP_GRID.size]
        _CELL_CENTRES = MAP_GRID.cell_centres(r, c)
    return _CELL_CENTRES


def _from_masks(frame, command, p, info):
    """Run steps 1-5 of reference_line on the frame's masks; returns (line, info). May raise."""
    drv = np.asarray(frame.drivable, bool)
    contour = np.asarray(frame.lanes[2], bool)
    near = np.linalg.norm(_cell_centres(), axis=-1) <= p.near_radius
    n_near = int((drv & near).sum())
    ego_on = bool(MAP_GRID.lookup(drv, np.array([[0.0, 0.0], [0.0, 2.0]]), outside=False).any())
    if n_near < p.min_drivable_cells or not ego_on:
        info.update(method="fallback", reason=f"poor mask near ego (cells {n_near}, ego_on {ego_on})")
        return yaw_rate_line(frame, p), info

    kappa0 = _ego_curvature(frame, p)
    kap, meta = _fan(p, kappa0)
    xy, yaw = _integrate(kap, p.step)  # (K, N+1, 2), (K, N+1)
    turn = np.rad2deg(yaw[:, -1] - yaw[:, 0])

    nrm = np.stack([-np.sin(yaw), np.cos(yaw)], -1)  # left normal
    offs = np.array([-p.corridor_half, 0.0, p.corridor_half])
    pts = xy[:, :, None, :] + offs[None, None, :, None] * nrm[:, :, None, :]
    on = MAP_GRID.lookup(drv, pts, outside=False).all(-1)  # (K, N+1)

    w = max(int(round(p.exit_window / p.step)), 1)
    off = (~on).astype(int)
    cs = np.concatenate([np.zeros((len(off), 1), int), np.cumsum(off, axis=1)], axis=1)
    exited = (cs[:, w:] - cs[:, :-w]) >= w  # window [j, j+w) all off
    first = np.where(exited.any(1), exited.argmax(1), xy.shape[1])
    frac_valid = first * p.step / p.lookahead

    dist = distance_transform_edt(drv) * MAP_GRID.res
    dvals = np.minimum(MAP_GRID.lookup(dist, xy, outside=0.0), p.dt_cap) / p.dt_cap
    chit = LANE_GRID.lookup(contour, xy, outside=False).astype(float)
    valid = np.arange(xy.shape[1])[None] < np.maximum(first, 1)[:, None]
    nval = valid.sum(1)
    score = (
        frac_valid
        + p.w_dt * (dvals * valid).sum(1) / nval
        - p.w_contour * (chit * valid).sum(1) / nval
        - p.w_kappa * np.abs(meta[:, 1])
    )

    if p.cmd_rule == "lateral3s":
        v0 = float(frame.ego_speed) if np.isfinite(frame.ego_speed) else 0.0
        a0 = float(np.clip(frame.ego_accel if np.isfinite(frame.ego_accel) else 0.0, p.cmd_a_min, p.cmd_a_max))
        t_stop = v0 / -a0 if a0 < 0 and v0 > 0 else np.inf
        t = min(p.cmd_t, t_stop)
        s3 = float(np.clip(max(v0, 0.0) * t + 0.5 * a0 * t**2, p.cmd_s_min, p.lookahead))
        lat = xy[:, min(int(round(s3 / p.step)), xy.shape[1] - 1), 0]  # x: + right
        info.update(cmd_s3=s3)
        if command == LEFT:
            cls = lat <= -p.cmd_lat
        elif command == RIGHT:
            cls = lat >= p.cmd_lat
        else:
            cls = np.abs(lat) < p.cmd_lat
    elif command == LEFT:
        cls = turn > p.turn_deg
    elif command == RIGHT:
        cls = turn < -p.turn_deg
    else:
        cls = np.abs(turn) <= p.straight_max_deg
    best = int(np.argmax(score))
    cmd_ok = bool(cls.any() and score[cls].max() >= p.min_cmd_score)
    if cmd_ok:
        best = int(np.flatnonzero(cls)[np.argmax(score[cls])])
    info.update(
        onset=float(meta[best, 0]),
        kappa=float(meta[best, 1]),
        kappa0=kappa0,
        score=float(score[best]),
        s_exit=float(first[best] * p.step),
        turn_deg=float(turn[best]),
        command_class_used=cmd_ok,
    )
    if frac_valid[best] < p.min_score:
        info.update(method="fallback", reason=f"best candidate leaves drivable after {first[best] * p.step:.1f} m")
        return yaw_rate_line(frame, p), info

    line = xy[best]
    if p.follow_road in ("near_edge", "centre"):
        line, sh, nv = _follow_road(line, yaw[best], drv, p, int(first[best]))
        info.update(shift_max=float(np.abs(sh).max()), shift_valid=nv)
    return _extend(line, p.total_length), info


def _follow_road(line, yaw, drv, p, n_valid):
    """Shift the line so the ego keeps its lateral relation to the road (lateral rays on drivable).

    near_edge: keep the distance to the drivable edge that is nearer at the ego (robust to the far
    side opening up at junctions); centre: keep the offset from the road centre. Returns (line,
    shift (N,), fraction of points with a valid edge reading).
    """
    nrm = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
    o = np.arange(-p.ray_half, p.ray_half + 1e-9, p.ray_step)
    free = MAP_GRID.lookup(drv, line[:, None, :] + o[None, :, None] * nrm[:, None, :], outside=False)
    i0 = int(np.argmin(np.abs(o)))
    n = len(line)
    left_e, right_e = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(min(n, max(n_valid, 1))):
        f = free[i]
        if not f[i0]:
            continue
        nf = np.flatnonzero(~f)
        lo = nf[nf < i0].max() + 1 if (nf < i0).any() else 0
        hi = nf[nf > i0].min() - 1 if (nf > i0).any() else len(o) - 1
        if lo == 0 or hi == len(o) - 1:
            continue  # edge not seen
        left, right = o[hi] + p.ray_step / 2, o[lo] - p.ray_step / 2
        if p.road_min_width <= left - right <= p.road_max_width:
            left_e[i], right_e[i] = left, right
    head = slice(0, max(int(5.0 / p.step), 1))
    if p.follow_road == "centre":
        ref = 0.5 * (left_e + right_e)
    elif np.isfinite(left_e[head]).any():
        use_left = np.nanmedian(left_e[head]) < -np.nanmedian(right_e[head])
        ref = left_e if use_left else right_e
    else:
        ref = left_e
    ok = np.isfinite(ref)
    nv = float(ok.mean())
    if ok.sum() < 3 or not ok[head].any():
        return line, np.zeros(n), nv
    # robust quadratic fit of the edge offset over arclength (mask edges are ragged): two passes,
    # the second without points more than 0.5 m off the first fit; the shift is fit(s) - fit(0)
    s = np.arange(n) * p.step
    ss, rr = s[ok], ref[ok]
    keep = np.ones(len(ss), bool)
    for _ in range(2):
        coef = np.polyfit(ss[keep], rr[keep], deg=2 if keep.sum() >= 8 else 1)
        res = np.abs(np.polyval(coef, ss) - rr)
        keep = res <= max(0.5, np.median(res))
        if keep.sum() < 3:
            return line, np.zeros(n), nv
    s_end = ss[keep].max()  # no extrapolation of the fit
    fit = np.polyval(coef, np.minimum(s, s_end)) + np.polyval(np.polyder(coef), s_end) * np.maximum(s - s_end, 0)
    shift = np.clip(fit - fit[0], -p.max_shift, p.max_shift)
    # the line must start at the ego with its heading: quadratic fade-in over smooth_len
    shift *= np.clip(s / max(p.smooth_len, 1e-6), 0, 1) ** 2
    return line + shift[:, None] * nrm, shift, nv


class Frenet:
    """Frenet frame along a polyline: (x, y) = r(s) + d n(s), n = left unit normal.

    The polyline is de-duplicated, resampled at `ds` and extended straight backwards by `back`
    metres (s < 0) so points slightly behind the start still project; s = 0 is the first point of
    the given polyline. Curvature is computed on the forward part only, smoothed with a moving
    average over `kappa_smooth` metres, held constant over the first `kappa_smooth` metres and 0 on
    the backward extension.

    Attributes:
        s: (Q,) float array of sample arclengths in metres (starting at -back).
        xy: (Q, 2) float array of sample points in metres.
        yaw: (Q,) float array of unwrapped headings in rad from +x.
        kappa: (Q,) float array of signed smoothed curvatures in 1/m (+ = turning left).
    """

    def __init__(self, polyline, ds=0.25, back=10.0, kappa_smooth=2.0):
        """Build the frame.

        Args:
            polyline: (P, 2) float array of points in metres; with fewer than 2 distinct points a
                1 m line straight ahead from the origin is used.
            ds: Resampling step in metres.
            back: Length in metres of the straight backward extension.
            kappa_smooth: Moving-average window in metres of the curvature.
        """
        pl = np.asarray(polyline, float)
        if len(pl) >= 2:
            pl = pl[np.concatenate([[True], np.linalg.norm(np.diff(pl, axis=0), axis=1) > 1e-6])]
        if len(pl) < 2:
            pl = np.array([[0.0, 0.0], [0.0, 1.0]])
        d0 = (pl[1] - pl[0]) / np.linalg.norm(pl[1] - pl[0])
        pl = np.concatenate([[pl[0] - back * d0], pl], 0)
        s_raw = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]) - back
        self.s = np.arange(s_raw[0], s_raw[-1] + 1e-9, ds)
        self.xy = np.stack([np.interp(self.s, s_raw, pl[:, 0]), np.interp(self.s, s_raw, pl[:, 1])], -1)
        g = np.gradient(self.xy, self.s, axis=0)
        self.yaw = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
        # curvature: filter only the real path (s >= 0) so the straight back extension and the joint
        # do not pull the start curvature towards 0 (it was ~1/3 of the true value on an arc)
        raw = np.gradient(self.yaw, self.s)
        k = np.zeros_like(raw)
        fwd = self.s >= -1e-9
        if fwd.sum() >= 2:
            gf = np.gradient(self.xy[fwd], self.s[fwd], axis=0)  # forward points only
            yaw_f = np.unwrap(np.arctan2(gf[:, 1], gf[:, 0]))
            raw_f = np.gradient(yaw_f, self.s[fwd]) if fwd.sum() > 2 else np.zeros(fwd.sum())
            k[fwd] = uniform_filter1d(raw_f, size=max(int(round(kappa_smooth / ds)), 1), mode="nearest")
            # the first window is biased (one-sided differences + padding): hold the value at s = h
            h = kappa_smooth
            near = fwd & (self.s < h)
            j = int(np.searchsorted(self.s, h))
            if near.any() and j < len(k):
                k[near] = k[j]
        k[~fwd] = 0.0
        self.kappa = k

    @property
    def length(self) -> float:
        """Arclength in metres from s = 0 (the given polyline's start) to the last resampled point."""
        return float(self.s[-1])

    def point(self, s):
        """Return points on the line at the given arclengths.

        Args:
            s: Scalar or (...) float array of arclengths in metres; clamped to the line's ends.

        Returns:
            (..., 2) float array of points in metres.
        """
        s = np.asarray(s, float)
        return np.stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])], -1)

    def heading(self, s):
        """Return the heading at the given arclengths.

        Args:
            s: Scalar or (...) float array of arclengths in metres; clamped to the line's ends.

        Returns:
            (...) float array of unwrapped headings in rad from +x.
        """
        return np.interp(np.asarray(s, float), self.s, self.yaw)

    def curvature(self, s):
        """Return the smoothed signed curvature at the given arclengths.

        Args:
            s: Scalar or (...) float array of arclengths in metres; clamped to the line's ends.

        Returns:
            (...) float array of curvatures in 1/m, positive when turning left.
        """
        return np.interp(np.asarray(s, float), self.s, self.kappa)

    def to_xy(self, s, d):
        """Convert Frenet coordinates to Cartesian points.

        Args:
            s: (...) float array of arclengths in metres.
            d: (...) float array of lateral offsets in metres, positive left of the line
                (broadcast against `s`).

        Returns:
            (..., 2) float array of points in metres.
        """
        s, d = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float))
        th = self.heading(s)
        return self.point(s) + d[..., None] * np.stack([-np.sin(th), np.cos(th)], -1)

    def to_sd(self, xy):
        """Project Cartesian points onto the line.

        Each point is projected onto the nearest segment of the resampled line (points beyond the
        ends project onto the end points).

        Args:
            xy: (..., 2) float array of points in metres.

        Returns:
            Tuple (s, d) of (...) float arrays: arclength and signed lateral offset in metres
            (positive left of the line).
        """
        xy = np.asarray(xy, float)
        flat = xy.reshape(-1, 2)
        a, b = self.xy[:-1], self.xy[1:]
        ab = b - a
        L2 = np.maximum((ab**2).sum(-1), 1e-12)
        out_s, out_d = np.empty(len(flat)), np.empty(len(flat))
        for j0 in range(0, len(flat), 128):
            q = flat[j0 : j0 + 128]
            t = np.clip(((q[:, None] - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
            dist2 = ((q[:, None] - (a[None] + t[..., None] * ab[None])) ** 2).sum(-1)
            i = dist2.argmin(1)
            k = np.arange(len(q))
            out_s[j0 : j0 + 128] = self.s[i] + t[k, i] * (self.s[i + 1] - self.s[i])
            cross = ab[i, 0] * (q[:, 1] - a[i, 1]) - ab[i, 1] * (q[:, 0] - a[i, 0])
            out_d[j0 : j0 + 128] = np.sign(cross) * np.sqrt(dist2[k, i])
        return out_s.reshape(xy.shape[:-1]), out_d.reshape(xy.shape[:-1])
