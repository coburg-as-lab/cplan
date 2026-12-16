"""Regenerate the documentation figures in docs/assets/ from a synthetic scene (no dataset needed).

    pip install -e ".[docs]"   # matplotlib is in the docs extra
    python docs/figures/make_figures.py [--out docs/assets]

The scene is built here with cplan's public API only: a two-lane road curving left, a car parked
half on the shoulder of the ego lane and an oncoming car whose forecast follows its lane. Every line
in the figures is an actual planner output on that frame (nothing is drawn by hand); the run is
deterministic, so the PNGs only change when the planners do. A summary of every plan is printed.

Axes are the planning frame of cplan.interface: x right, y forward, metres, ego at the origin.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from cplan.collision import headings_from_traj  # noqa: E402
from cplan.compose import shared_goal  # noqa: E402
from cplan.interface import DT, LANE_GRID, MAP_GRID, N_STEPS, OCC_GRID, Agents, PerceptionFrame  # noqa: E402
from cplan.planners import get_planner  # noqa: E402
from cplan.predict import rasterise_boxes  # noqa: E402
from cplan.refline import Frenet  # noqa: E402
from cplan.vehicle import ego_vehicle  # noqa: E402

# ----------------------------------------------------------------------------- scene

LANE_W = 3.5  # m
R_CURVE = 120.0  # m, radius of the ego lane centre in the curve
Y_CURVE = 8.0  # m, the road starts curving left here
EGO_SPEED = 8.0  # m/s
PARK_AHEAD, PARK_D = 22.0, -0.7  # m: parked car ahead along the ego lane, lateral offset (- = right)
ONC_AHEAD, ONC_SPEED = 70.0, 8.0  # m, m/s: oncoming car ahead along the ego lane, its speed
ROAD_D = (-LANE_W / 2 - 0.25, 1.5 * LANE_W)  # lateral offsets of the road edges from the ego lane centre
DIVIDER_D = LANE_W / 2  # lateral offset of the lane divider

# Reference palette (light mode, fixed order); text stays in the text inks below.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2 = "#191919", "#666666"
LABEL_BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ["#a9cdf5", "#257de0", "#0b2f5e"])


def lane_centre() -> np.ndarray:
    """Centreline of the ego lane: straight up to Y_CURVE, then a left arc of radius R_CURVE, then straight."""
    straight = np.stack([np.zeros(40), np.linspace(-60.0, Y_CURVE, 40, endpoint=False)], -1)
    phi = np.linspace(0.0, np.deg2rad(80.0), 300)
    arc = np.stack([-R_CURVE + R_CURVE * np.cos(phi), Y_CURVE + R_CURVE * np.sin(phi)], -1)
    head = arc[-1] - arc[-2]
    tail = arc[-1] + np.linspace(1.0, 60.0, 30)[:, None] * head / np.linalg.norm(head)
    return np.concatenate([straight, arc, tail])


def _grid_xy(grid) -> np.ndarray:
    r, c = np.mgrid[0 : grid.size, 0 : grid.size]
    return grid.cell_centres(r, c)


def _box(fr: Frenet, s: float, d: float, size=(4.5, 1.9), backwards=False):
    xy = fr.to_xy(s, d)
    yaw = float(fr.heading(s)) + (np.pi if backwards else 0.0)
    return xy, yaw, size


def make_scene() -> tuple[PerceptionFrame, Frenet]:
    """The synthetic frame used by every figure, and the Frenet frame of the ego lane centre."""
    centre = lane_centre()
    fr = Frenet(centre)
    (s_ego,), _ = fr.to_sd(np.zeros((1, 2)))

    # Masks: road from 2 m right of the ego lane centre to the far edge of the oncoming lane.
    _, d_map = fr.to_sd(_grid_xy(MAP_GRID))
    drivable = (d_map > ROAD_D[0]) & (d_map < ROAD_D[1])
    _, d_lane = fr.to_sd(_grid_xy(LANE_GRID))
    lanes = np.zeros((3, 200, 200), bool)
    lanes[0] = np.abs(d_lane - DIVIDER_D) < 0.3  # divider between the two lanes
    lanes[2] = (np.abs(d_lane - ROAD_D[0]) < 0.3) | (np.abs(d_lane - ROAD_D[1]) < 0.3)  # road edges

    # Agents: a car parked half on the shoulder of the ego lane, an oncoming car in the other lane.
    t = DT * np.arange(1, 13)  # forecast times 0.5 ... 6 s
    s_park, s_onc, v_onc = s_ego + PARK_AHEAD, s_ego + ONC_AHEAD, ONC_SPEED
    p_xy, p_yaw, p_size = _box(fr, s_park, PARK_D)
    o_xy, o_yaw, o_size = _box(fr, s_onc, LANE_W, backwards=True)
    o_fc = fr.to_xy(s_onc - v_onc * t, np.full_like(t, LANE_W))  # follows its lane through the curve
    o_vel = v_onc * np.array([np.cos(o_yaw), np.sin(o_yaw)])
    agents = Agents(
        xy=np.stack([p_xy, o_xy]),
        size=np.array([p_size, o_size]),
        yaw=np.array([p_yaw, o_yaw]),
        vel=np.stack([np.zeros(2), o_vel]),
        labels=np.array([0, 0]),  # car (cplan.interface.CLASSES)
        scores=np.array([0.95, 0.9]),
        forecasts=np.stack([np.tile(p_xy, (1, 12, 1)), o_fc[None]]),  # (N, 1 mode, 12, 2)
        mode_probs=np.ones((2, 1)),
    )

    # Predicted vehicle occupancy at t = 0, 0.5, ..., 2 s from the forecasts.
    occ = np.zeros((5, 200, 200), bool)
    for k in range(5):
        xy = agents.xy if k == 0 else agents.forecasts[:, 0, k - 1]
        occ[k] = rasterise_boxes(xy, agents.yaw, agents.size, OCC_GRID)

    route = centre[fr.to_sd(centre)[0] >= s_ego]  # the ego lane ahead, for the "route" source
    frame = PerceptionFrame(
        token="docs-figure",
        scene="synthetic",
        index=0,
        command=1,  # left: the road bends left within the 3 s horizon
        ego_speed=EGO_SPEED,
        ego_accel=0.0,
        ego_yaw_rate=0.0,
        agents=agents,
        occupancy=occ,
        drivable=drivable,
        lanes=lanes,
        uniad_plan=np.full((N_STEPS, 2), np.nan),  # no model plan
        uniad_plan_pre_optim=np.full((N_STEPS, 2), np.nan),
        extra={"route_centerline": route},
    )
    return frame, fr


# ----------------------------------------------------------------------------- planning


def run(name: str, frame: PerceptionFrame) -> dict:
    """Plan with `name`; for composites also return the path source's path and the shared goal.

    The composite's two stages are re-run step by step with a second, fresh instance (the same calls
    as Composite.plan) and checked against planner.plan, so the plotted path is the one the
    trajectory planner actually received.
    """
    planner = get_planner(name)
    planner.reset()
    out = planner.plan(frame)
    res = dict(name=name, traj=out.traj, info=out.info, path=None, goal=None)
    if "+" in name and not name.startswith("cv:"):
        p2 = get_planner(name)
        p2.reset()
        goal = shared_goal(frame, p2.goal_params) if p2.p.goal_mode == "shared" else None
        ref = p2.source.plan_path(frame, goal)
        traj = p2.traj.plan_traj(frame, ref).traj
        if not np.allclose(traj, out.traj, atol=1e-6):
            raise RuntimeError(f"{name}: step-by-step plan differs from planner.plan")
        res.update(path=ref.path, goal=goal, src_ok=ref.ok)
    res["fallback"] = out.info.get("fallback") or out.info.get("traj_info", {}).get("fallback")
    return res


def note_for(r: dict) -> str:
    """Short flag for a plan that did not come from the planner's regular branch (shown in the gallery)."""
    if r["fallback"]:
        return " (fallback)"
    if r.get("src_ok") is False:
        return " (path fallback)"
    tier = r["info"].get("traj_info", {}).get("tier")
    if tier not in (None, "feasible"):
        return f"\n(lattice tier: {tier.replace('_', ' ')})"
    return ""


def describe(r: dict) -> str:
    """One summary line per plan: end point, mean speeds per second, minimum gap to the parked car."""
    full = np.vstack([[0.0, 0.0], r["traj"]])
    v = np.linalg.norm(np.diff(full, axis=0), axis=1) / DT
    flags = []
    if r.get("src_ok") is False:
        flags.append("path source fell back")
    if r["fallback"]:
        flags.append(f"fallback: {r['fallback']}")
    ti = r["info"].get("traj_info", r["info"])
    modes = {k: ti[k] for k in ("tier", "mode", "out_mode") if k in ti}
    return (
        f"{r['name']:<22} {modes} end ({r['traj'][-1, 0]:6.2f}, {r['traj'][-1, 1]:6.2f}) m, "
        f"speeds {np.round(v, 1).tolist()} m/s {'; '.join(flags)}"
    )


# ----------------------------------------------------------------------------- drawing


def _corners(xy, yaw, length, width) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    f, l_ = np.array([c, s]) * length / 2, np.array([-s, c]) * width / 2
    return np.array([xy + f + l_, xy + f - l_, xy - f - l_, xy - f + l_])


def _road_curve(fr: Frenet, d: float) -> np.ndarray:
    """Points of the curve at lateral offset `d` from the ego lane centre (the masks are rasterised from these)."""
    s = np.linspace(fr.s[0], fr.s[-1], 1500)
    return fr.to_xy(s, np.full_like(s, d))


def _draw_road(ax, fr: Frenet, line_scale: float) -> None:
    """Road surface, edges and lane divider, drawn from the curves `make_scene` rasterises into the masks.

    The planners see these as 0.5 m BEV masks (drivable, lanes); the figures draw the underlying curves
    so the road is not shown with the grid's staircase.
    """
    left, right = _road_curve(fr, ROAD_D[1]), _road_curve(fr, ROAD_D[0])
    ax.add_patch(Polygon(np.vstack([right, left[::-1]]), facecolor="#e4e4e4", edgecolor="none", zorder=0))
    for xy in (left, right):
        ax.plot(xy[:, 0], xy[:, 1], "-", color="#a9a9a9", lw=1.6 * line_scale, zorder=1)
    div = _road_curve(fr, DIVIDER_D)
    ax.plot(div[:, 0], div[:, 1], "-", color="white", lw=2.0 * line_scale, zorder=1)


def ego_box(xy, yaw) -> np.ndarray:
    """Corners of the active ego footprint for the planned point at `xy` with heading `yaw`."""
    ev = ego_vehicle()
    centre = np.asarray(xy, float) + ev.centre_offset * np.array([np.cos(yaw), np.sin(yaw)])
    return _corners(centre, yaw, ev.length, ev.width)


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test of two convex quadrilaterals given by their corners."""
    for poly in (a, b):
        for k in range(4):
            edge = poly[(k + 1) % 4] - poly[k]
            n = np.array([-edge[1], edge[0]])
            pa, pb = a @ n, b @ n
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def first_box_overlap(traj: np.ndarray, frame: PerceptionFrame):
    """First waypoint (index, agent index) at which the ego box overlaps an agent box at its forecast position."""
    yaws = headings_from_traj(traj)
    a = frame.agents
    for k in range(N_STEPS):
        ego = ego_box(traj[k], yaws[k])
        for i in range(len(a)):
            fc = a.forecasts[i, 0]  # step k = t (k + 1) * 0.5 s, like the waypoint
            prev = a.xy[i] if k == 0 else fc[k - 1]
            d = fc[k] - prev
            yaw = np.arctan2(d[1], d[0]) if np.hypot(*d) > 0.05 else a.yaw[i]  # heading along the forecast
            if _overlap(ego, _corners(fc[k], yaw, *a.size[i])):
                return k, i
    return None


def draw_scene(ax, frame: PerceptionFrame, xlim, ylim, labels=True, forecasts=True, fontsize=9, line_scale=1.0):
    """Road, agents (with forecasts) and the ego footprint, in the planning frame."""
    ax.set_facecolor("white")
    _draw_road(ax, Frenet(lane_centre()), line_scale)
    a = frame.agents
    for i in range(len(a)):
        ax.add_patch(
            Polygon(_corners(a.xy[i], a.yaw[i], *a.size[i]), facecolor="#cfcfcf", edgecolor="#3d3d3d", lw=1.0, zorder=4)
        )
        if forecasts and np.linalg.norm(a.vel[i]) > 0.1:
            fc = np.vstack([a.xy[i], a.forecasts[i, 0]])
            ax.plot(fc[:, 0], fc[:, 1], ls=(0, (1.5, 2)), color="#3d3d3d", lw=1.2, zorder=3)
            ax.plot(fc[2::2, 0], fc[2::2, 1], "o", ms=3, color="#3d3d3d", zorder=3)  # every 1 s
    ax.add_patch(Polygon(ego_box((0.0, 0.0), np.pi / 2), facecolor="white", edgecolor=INK, lw=1.4, zorder=6))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    if labels:
        ax.set_xlabel("x (m), right", color=INK2, fontsize=fontsize)
        ax.set_ylabel("y (m), forward", color=INK2, fontsize=fontsize)
        ax.tick_params(colors=INK2, labelsize=fontsize - 1)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#bbbbbb")


def speeds(traj) -> np.ndarray:
    """Mean speed over each 0.5 s step, from the ego (0, 0) through the six waypoints."""
    full = np.vstack([[0.0, 0.0], traj])
    return np.linalg.norm(np.diff(full, axis=0), axis=1) / DT


def plot_traj(ax, traj, colour, lw=2.8, ms=7.0, zorder=8):
    """The plan as drawn everywhere: a line from the ego through the six waypoints, a dot per waypoint."""
    full = np.vstack([[0.0, 0.0], traj])
    ax.plot(full[:, 0], full[:, 1], "-", color=colour, lw=lw, zorder=zorder, solid_capstyle="round")
    ax.plot(traj[:, 0], traj[:, 1], "o", color=colour, ms=ms, mec="white", mew=1.0, zorder=zorder + 0.1)


def plot_speed_traj(ax, traj, norm, ms=7.0, lw=2.8, zorder=9, segments=True):
    """Waypoints coloured by the mean speed over the preceding 0.5 s (segments too, or one plain line)."""
    full = np.vstack([[0.0, 0.0], traj])
    v = speeds(traj)
    if segments:
        for k in range(N_STEPS):
            ax.plot(full[k : k + 2, 0], full[k : k + 2, 1], "-", color=SPEED_CMAP(norm(v[k])), lw=lw, zorder=zorder)
    else:
        ax.plot(full[:, 0], full[:, 1], "-", color=PALETTE[0], lw=lw, zorder=zorder)
    return ax.scatter(
        traj[:, 0], traj[:, 1], c=v, cmap=SPEED_CMAP, norm=norm, s=ms**2, edgecolors="white", lw=0.8, zorder=zorder + 1
    )


def save(fig, path: Path, dpi: int):
    """Save as PNG on a white background, reduced to a 256-colour palette (Pillow, a matplotlib dependency)."""
    from PIL import Image

    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    img = (
        Image.open(path).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    )
    img.save(path, optimize=True)
    print(f"wrote {path} ({img.width} x {img.height} px, {path.stat().st_size / 1024:.0f} KB)")


# ----------------------------------------------------------------------------- figures

# constant velocity (naive baseline), stops (s-t), brakes (lattice on the route), slows and swerves (optim),
# overtakes (lattice on the A* path)
HERO = ["constant_velocity", "refline+st", "route+dwa", "route+optim", "astar+lattice"]
SOURCES = ["refline", "route", "astar", "hybrid_astar", "rrt_star"]
TRAJS = ["speed", "st", "lattice", "optim", "dwa"]
COMPOSITION = ["refline+st", "astar+lattice", "hybrid_astar+optim"]
CROP = dict(xlim=(-15, 6), ylim=(-3, 43))  # the action region of the scene


def fig_overview(frame, results, out: Path):
    """One scene with several planners' plans (left) and their speed over time (right)."""
    fs = 11
    fig = plt.figure(figsize=(10.5, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.3], wspace=0.2)
    ax, axv = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    draw_scene(ax, frame, **CROP, fontsize=fs)
    handles = []
    t = DT * np.arange(1, N_STEPS + 1)
    for colour, name in zip(PALETTE, HERO):
        traj = results[name]["traj"]
        plot_traj(ax, traj, colour)
        axv.plot(t, speeds(traj), "-o", color=colour, lw=2.8, ms=7, mec="white", mew=1.0, zorder=5)
        label = name
        hit = first_box_overlap(traj, frame)
        print(f"{name}: first ego box overlap with an agent's forecast box (step, agent): {hit}")
        if hit is not None:
            k, i = hit
            ax.plot(*traj[k], marker="X", ms=14, color=colour, mec=INK, mew=1.3, zorder=12)
            label += f"  (X: box overlaps the {'parked' if i == 0 else 'oncoming'} car at {(k + 1) * DT:.1f} s)"
        handles.append(Line2D([], [], color=colour, lw=2.8, marker="o", ms=7, mec="white", label=label))
    small = dict(textcoords="offset points", fontsize=fs - 1, color=INK, bbox=LABEL_BOX, zorder=13)
    ax.annotate("parked car", frame.agents.xy[0], xytext=(22, 10), **small)
    ax.annotate(
        f"oncoming car's forecast\n(car {ONC_AHEAD:.0f} m ahead; dots: 1 s)",
        frame.agents.forecasts[1, 0, 7],
        xytext=(-10, 0),
        ha="right",
        **small,
    )
    ax.annotate("ego", (0.0, -1.0), xytext=(18, -4), **small)
    ax.set_title("Plans on one PerceptionFrame", fontsize=fs + 1, color=INK)

    axv.plot([0.0], [frame.ego_speed], "o", ms=8, mfc="white", mec=INK, mew=1.4, zorder=6)
    axv.annotate(
        "current speed (input)",
        (0.0, frame.ego_speed),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=fs - 1,
        color=INK2,
    )
    axv.set_xlim(-0.1, 3.15)
    axv.set_ylim(-0.3, 10.0)
    axv.set_xticks(np.arange(0.0, 3.01, 0.5))
    axv.set_xlabel("time (s)", color=INK2, fontsize=fs)
    axv.set_ylabel("speed (m/s)", color=INK2, fontsize=fs)
    axv.tick_params(colors=INK2, labelsize=fs - 1)
    axv.grid(color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        axv.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        axv.spines[sp].set_color("#bbbbbb")
    axv.set_title("Speed along each plan (mean over each 0.5 s step)", fontsize=fs + 1, color=INK)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save(fig, out / "overview.png", dpi=160)


def fig_composition(frame, results, out: Path):
    """Path source output (geometry) vs trajectory planner output (timed waypoints)."""
    norm = plt.Normalize(0.0, 10.0)
    fs = 10
    fig, axes = plt.subplots(1, len(COMPOSITION), figsize=(10.0, 6.4), sharey=True)
    for ax, name in zip(axes, COMPOSITION):
        r = results[name]
        src, trj = name.split("+")
        draw_scene(ax, frame, xlim=(-14, 5), ylim=(-3, 41), forecasts=False, fontsize=fs)
        ax.plot(r["path"][:, 0], r["path"][:, 1], "--", color=INK, lw=1.5, zorder=7)
        ax.plot(*r["goal"].xy, marker="*", ms=15, color=INK, mec="white", zorder=7)
        sc = plot_speed_traj(ax, r["traj"], norm)
        ax.set_title(f"{src} + {trj}", fontsize=fs + 1, color=INK)
        if ax is not axes[0]:
            ax.set_ylabel("")
    handles = [
        Line2D([], [], ls="--", color=INK, lw=1.5, label="path from the path source"),
        Line2D([], [], ls="", marker="*", ms=13, color=INK, label="shared goal"),
        Line2D([], [], color=PALETTE[0], lw=2.8, marker="o", ms=7, mec="white", label="trajectory (6 waypoints)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=fs, frameon=False, bbox_to_anchor=(0.45, -0.01))
    cb = fig.colorbar(sc, ax=list(axes), shrink=0.75, pad=0.015)
    cb.set_label("speed (m/s)", color=INK2, fontsize=fs)
    cb.ax.tick_params(labelsize=fs - 1, colors=INK2)
    save(fig, out / "composition.png", dpi=150)


def fig_gallery(frame, results, out: Path):
    """Every path source x trajectory planner combination on the same frame."""
    norm = plt.Normalize(0.0, 10.0)
    fig, axes = plt.subplots(len(SOURCES), len(TRAJS), figsize=(12.0, 20.5))
    for i, src in enumerate(SOURCES):
        for j, trj in enumerate(TRAJS):
            ax = axes[i, j]
            r = results[f"{src}+{trj}"]
            draw_scene(ax, frame, xlim=(-7, 4), ylim=(-3, 25), labels=False, forecasts=False, line_scale=0.8)
            ax.plot(r["path"][:, 0], r["path"][:, 1], "-", color=INK2, lw=1.2, zorder=7)
            sc = plot_speed_traj(ax, r["traj"], norm, ms=7.5, lw=1.4, segments=False)
            ax.set_title(f"{src}+{trj}{note_for(r)}", fontsize=10.5, color=INK, pad=4)
    fig.subplots_adjust(wspace=0.18, hspace=0.16, right=0.9, bottom=0.04, top=0.98)
    cax = fig.add_axes([0.92, 0.38, 0.015, 0.25])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("speed (m/s)", color=INK2, fontsize=11)
    cb.ax.tick_params(labelsize=10, colors=INK2)
    fig.text(
        0.5,
        0.022,
        "rows: path source (grey line: its path)    columns: trajectory planner (dots: waypoints at 0.5 ... 3 s)",
        ha="center",
        fontsize=11.5,
        color=INK2,
    )
    save(fig, out / "gallery.png", dpi=118)


def main() -> None:
    """Build the scene, run the planners and write the PNGs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "assets"), help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "savefig.facecolor": "white", "figure.facecolor": "white"})
    warnings.filterwarnings("ignore", category=UserWarning)

    frame, _ = make_scene()
    names = dict.fromkeys(HERO + COMPOSITION + [f"{s}+{t}" for s in SOURCES for t in TRAJS])
    results = {}
    for name in names:
        results[name] = run(name, frame)
        print(describe(results[name]), flush=True)
    fig_overview(frame, results, out)
    fig_composition(frame, results, out)
    fig_gallery(frame, results, out)


if __name__ == "__main__":
    main()
