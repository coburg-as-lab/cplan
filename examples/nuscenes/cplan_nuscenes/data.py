"""Load perception dumps into PerceptionFrame (planner input) and FrameGT (evaluation only).

Part of the nuScenes example (open loop on perception dumps). Dependencies: numpy and cplan.

A dump is one `.npz` per scene (compressed or not, no pickled objects): keys `"<frame:03d>/<name>"` plus
`meta/scene` and `meta/n_frames`. cplan does not produce dumps; export your perception model's outputs in this
format (the published nuScenes results used UniAD's). The format, key by key, is documented in
`examples/nuscenes/README.md`; [`FRAME_KEYS`][cplan_nuscenes.data.FRAME_KEYS] lists the planner-input keys and
[`synthetic_frame_arrays`][cplan_nuscenes.data.synthetic_frame_arrays] builds a complete example frame. Dumps live in
`<dump_dir>/<split>/<scene>.npz`; `dump_dir` comes from the `dump_dir` argument of the functions below, else from
[`cplan_nuscenes.paths`][cplan_nuscenes.paths] (environment variable `CPLAN_DUMP_DIR`, the user path config, `./dumps`).

Frame and units: everything is stored in the planning frame of the current time, cplan's ego frame (x right,
y forward, metres, yaw in radians from +x; UniAD's lidar frame on nuScenes); speeds in m/s, times in seconds. No
coordinate conversion happens here, only the reshaping described in
[`frame_from_arrays`][cplan_nuscenes.data.frame_from_arrays].

[`frame_from_arrays`][cplan_nuscenes.data.frame_from_arrays] also works without files: a closed-loop client that has the
same arrays for its current step builds the planner input with it.

The synthetic helpers ([`synthetic_frame_arrays`][cplan_nuscenes.data.synthetic_frame_arrays],
[`save_synthetic_scene`][cplan_nuscenes.data.save_synthetic_scene]) write dumps of a generated straight-road scene
for tests and examples that run without nuScenes data.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np

from cplan.interface import Agents, FrameGT, PerceptionFrame

from . import paths

DEV_SCENE = "scene-0016"
"""nuScenes val scene used in the examples and quick checks."""

FRAME_KEYS = (
    "boxes",
    "box_labels",
    "track_scores",
    "forecasts",
    "forecast_scores",
    "can_bus",
    "command",
    "occ_pred",
    "map_drivable",
    "map_lanes",
    "uniad_plan",
    "uniad_plan_pre_optim",
)
"""Per-frame keys that [`frame_from_arrays`][cplan_nuscenes.data.frame_from_arrays] reads (no ground truth)."""

GT_KEYS = ("gt_plan", "gt_plan_mask", "gt_occ")
"""Per-frame ground-truth keys [`load_scene`][cplan_nuscenes.data.load_scene] also reads (evaluation only)."""


def _dump_dir(dump_dir: Optional[Union[str, Path]]) -> Path:
    """Return `dump_dir` as a Path, or the configured dump directory if it is None."""
    return Path(dump_dir) if dump_dir is not None else paths.dump_dir()


def scene_files(split: str, dump_dir: Optional[Union[str, Path]] = None) -> list[Path]:
    """List all dumped scenes of a split, sorted by name.

    Only files named `scene-NNNN.npz` count; leftover `*.tmp.npz` files of an interrupted dump are skipped.

    Args:
        split: Dump split folder, e.g. `"val"`, `"train"` or `"mini_val"`.
        dump_dir: Dump root; None means [`cplan_nuscenes.paths.dump_dir`][cplan_nuscenes.paths.dump_dir].

    Returns:
        Sorted list of scene file paths (empty if the folder does not exist).
    """
    return sorted((_dump_dir(dump_dir) / split).glob("scene-[0-9][0-9][0-9][0-9].npz"))


def scene_path(split: str, scene: str, dump_dir: Optional[Union[str, Path]] = None) -> Path:
    """Return the path of one scene's dump (the file need not exist).

    Args:
        split: Dump split folder, e.g. `"val"`.
        scene: nuScenes scene name, e.g. `"scene-0016"`.
        dump_dir: Dump root; None means [`cplan_nuscenes.paths.dump_dir`][cplan_nuscenes.paths.dump_dir].

    Returns:
        `<dump_dir>/<split>/<scene>.npz`.
    """
    return _dump_dir(dump_dir) / split / f"{scene}.npz"


def _softmax(x, axis=-1):
    """Numerically stable softmax along `axis`."""
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def frame_from_arrays(
    g: Callable[[str], np.ndarray], scene: str, index: int, token: str, first_frame: Optional[bool] = None
) -> PerceptionFrame:
    """Build a PerceptionFrame from one frame's dump-style arrays (the per-frame conversion of `load_scene`).

    Conversion (the arrays are already in cplan's ego frame, x right, y forward, metres; no transform):

    * agents: box centres `boxes[:, :2]` become positions, `boxes[:, 3:5]` length / width, `boxes[:, 6]`
      yaw, `boxes[:, 7:9]` velocity; forecast offsets (relative to the box centre) are added to the centres;
      mode scores go through a softmax;
    * ego state: CAN bus slots [13] / [7] / [12] give speed (m/s), acceleration (m/s^2) and yaw rate (rad/s);
    * `frame.extra`: the ego forecast (last row of `forecasts`, `ego_forecast`, (M, T, 2)) with its mode
      probabilities (`ego_forecast_probs`) and `first_frame`. No planner reads them.

    Args:
        g: Accessor `g(name) -> array` for the keys in [`FRAME_KEYS`][cplan_nuscenes.data.FRAME_KEYS], e.g.
            `arrays.__getitem__` for a dict of one frame's arrays.
        scene: Scene name stored in the frame.
        index: Frame index; planners with state (optim's warm start) expect consecutive indices 0.5 s apart.
        token: Frame token.
        first_frame: Value of `frame.extra["first_frame"]`; None means `index == 0` (as load_scene).

    Returns:
        The PerceptionFrame.

    Example:
        Plan on one step of a closed-loop client that has dump-style arrays (here synthetic ones):

        ```python
        from cplan_nuscenes.data import frame_from_arrays, synthetic_frame_arrays
        from cplan.planners import get_planner

        planner = get_planner("refline+lattice")
        planner.reset()
        arr = synthetic_frame_arrays(0)
        frame = frame_from_arrays(arr.__getitem__, "synthetic", index=0, token="synthetic/0000")
        out = planner.plan(frame)  # out.traj: (6, 2) waypoints at 0.5 ... 3 s
        ```
    """
    boxes = g("boxes")
    n = len(boxes)
    fc_raw = g("forecasts")  # (N+1, M, 12, >=2), last row = ego
    fc_sc = g("forecast_scores")  # (N+1, M)
    xy = boxes[:, :2]
    agents = Agents(
        xy=xy.astype(np.float64),
        size=boxes[:, 3:5].astype(np.float64),
        yaw=boxes[:, 6].astype(np.float64),
        vel=boxes[:, 7:9].astype(np.float64),
        labels=g("box_labels").astype(int),
        scores=g("track_scores").astype(np.float64),
        forecasts=(fc_raw[:n, :, :, :2] + xy[:, None, None, :]).astype(np.float64),
        mode_probs=_softmax(fc_sc[:n].astype(np.float64)),
    )
    cb = g("can_bus")
    return PerceptionFrame(
        token=str(token),
        scene=scene,
        index=index,
        command=int(g("command")),
        ego_speed=float(cb[13]),
        ego_accel=float(cb[7]),
        ego_yaw_rate=float(cb[12]),
        agents=agents,
        occupancy=g("occ_pred"),
        drivable=g("map_drivable"),
        lanes=g("map_lanes"),
        uniad_plan=g("uniad_plan").astype(np.float64),
        uniad_plan_pre_optim=g("uniad_plan_pre_optim").astype(np.float64),
        extra=dict(
            ego_forecast=fc_raw[n, :, :, :2].astype(np.float64),
            ego_forecast_probs=_softmax(fc_sc[n].astype(np.float64)),
            first_frame=(index == 0) if first_frame is None else bool(first_frame),
        ),
    )


def load_scene(path: Union[str, Path]) -> list[tuple[PerceptionFrame, FrameGT]]:
    """Load all frames of one dumped scene, in temporal order, as (planner input, ground truth) pairs.

    Each frame goes through [`frame_from_arrays`][cplan_nuscenes.data.frame_from_arrays] (token from the `token` key,
    `first_frame` True for frame 0); ground truth: `gt_plan[:, :2]` (6, 2), its mask `gt_plan_mask[:, 0] > 0` and
    the GT occupancy `gt_occ[1:7]` at t = 0.5 ... 3 s for [`cplan_nuscenes.eval`][cplan_nuscenes.eval].

    Ground truth (`FrameGT`) is for evaluation only; planners never see it.

    Args:
        path: Scene dump file (`.npz`), e.g. from [`scene_path`][cplan_nuscenes.data.scene_path].

    Returns:
        List of `(PerceptionFrame, FrameGT)` pairs, one per frame.

    Raises:
        FileNotFoundError: If `path` does not exist.
        KeyError: If the file lacks `meta/scene`, `meta/n_frames` or one of the per-frame keys `token`,
            [`FRAME_KEYS`][cplan_nuscenes.data.FRAME_KEYS] and [`GT_KEYS`][cplan_nuscenes.data.GT_KEYS].

    Example:
        Run a planner on one dumped scene:

        ```python
        from cplan_nuscenes.data import load_scene, scene_path
        from cplan.planners import get_planner

        planner = get_planner("refline+lattice")
        planner.reset()
        for frame, gt in load_scene(scene_path("val", "scene-0016")):
            out = planner.plan(frame)  # out.traj: (6, 2) waypoints at 0.5 ... 3 s
        ```
    """
    out = []
    with np.load(path) as z:  # closes the file; every array read below is a copy
        scene = str(z["meta/scene"])
        for k in range(int(z["meta/n_frames"])):
            g = lambda n: z[f"{k:03d}/{n}"]  # noqa: B023, E731
            frame = frame_from_arrays(g, scene, k, str(g("token")))
            gt = FrameGT(
                traj=g("gt_plan")[:, :2].astype(np.float64), mask=g("gt_plan_mask")[:, 0] > 0, occ=g("gt_occ")[1:7]
            )
            out.append((frame, gt))
    return out


def iter_frames(
    split: str, scenes: Optional[Sequence[str]] = None, dump_dir: Optional[Union[str, Path]] = None
) -> Iterator[tuple[PerceptionFrame, FrameGT]]:
    """Yield the frames of several scenes, scene by scene.

    Args:
        split: Dump split folder, e.g. `"val"`.
        scenes: Scene names; None or empty means all dumped scenes of the split
            ([`scene_files`][cplan_nuscenes.data.scene_files]).
        dump_dir: Dump root; None means [`cplan_nuscenes.paths.dump_dir`][cplan_nuscenes.paths.dump_dir].

    Yields:
        `(PerceptionFrame, FrameGT)` pairs as returned by [`load_scene`][cplan_nuscenes.data.load_scene].
    """
    files = [scene_path(split, s, dump_dir) for s in scenes] if scenes else scene_files(split, dump_dir)
    for f in files:
        yield from load_scene(f)


# ----------------------------------------------------------------------------- synthetic dumps (tests, examples)


def synthetic_frame_arrays(k: int = 0, speed: float = 5.0, n_agents: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    """Build the dump-style arrays of one synthetic frame, for tests and examples without nuScenes data.

    The scene is a straight road (drivable for |x| < 7 m) with agents alternating between a lead car in the
    ego lane (x = 0, driving at `speed - 1` m/s) and an oncoming car (x = -3.5 m), 20 m + 10 m * i ahead.
    Keys, shapes and dtypes are those of the published nuScenes dumps (UniAD's outputs; examples/nuscenes/README.md),
    including keys cplan does not read and the `gt_*` keys (ground truth = the stored plan, which is constant speed
    straight ahead); no `meta/*` keys.

    Args:
        k: Frame index; also sets the token and, with `seed`, the random forecast scores.
        speed: Ego speed (m/s), written to CAN bus slot 13.
        n_agents: Number of agents.
        seed: Base seed of the random forecast mode scores.

    Returns:
        Mapping from key name (without the `"<frame:03d>/"` prefix) to array.
    """
    from cplan.interface import MAP_GRID

    rng = np.random.default_rng(seed + k)
    n = int(n_agents)
    boxes = np.zeros((n, 9), np.float32)
    for i in range(n):
        lead = i % 2 == 0
        boxes[i] = [
            0.0 if lead else -3.5,
            20.0 + 10 * i,
            -1.0,
            4.5,
            1.9,
            1.6,
            np.pi / 2 if lead else -np.pi / 2,
            0.0,
            (speed - 1.0) if lead else -speed,
        ]
    vel = boxes[:, 7:9]
    t = 0.5 * np.arange(1, 13, dtype=np.float32)
    forecasts = np.zeros((n + 1, 6, 12, 5), np.float32)
    forecasts[:n, :, :, :2] = vel[:, None, None, :] * t[None, None, :, None]
    forecasts[n, :, :, 1] = speed * t
    forecast_scores = rng.normal(size=(n + 1, 6)).astype(np.float32)
    rr, cc = np.meshgrid(np.arange(200), np.arange(200), indexing="ij")
    x_c = -MAP_GRID.half + (cc + 0.5) * MAP_GRID.res
    drivable = np.abs(x_c) < 7.0
    lanes = np.zeros((3, 200, 200), bool)
    lanes[2] = drivable & (np.abs(x_c) > 6.4)
    can_bus = np.zeros(18, np.float64)
    can_bus[13] = speed
    plan = np.stack([np.zeros(6), speed * 0.5 * np.arange(1, 7)], 1).astype(np.float32)
    return dict(
        token=np.array(f"synthetic_{k:03d}"),
        can_bus=can_bus,
        command=np.array(2),
        boxes=boxes,
        box_scores=np.full(n, 0.9, np.float32),
        box_labels=np.zeros(n, np.int16),
        track_scores=np.full(n, 0.9, np.float32),
        track_ids=np.arange(n, dtype=np.int32),
        sdc_box=np.zeros(9, np.float32),
        forecasts=forecasts,
        forecast_scores=forecast_scores,
        occ_pred=np.zeros((5, 200, 200), bool),
        map_drivable=drivable,
        map_lanes=lanes,
        uniad_plan=plan,
        uniad_plan_pre_optim=plan.copy(),
        gt_plan=np.concatenate([plan, np.zeros((6, 1), np.float32)], 1),
        gt_plan_mask=np.ones((6, 2), np.float32),
        gt_occ=np.zeros((7, 200, 200), bool),
    )


def save_synthetic_scene(path: Union[str, Path], scene: str = "scene-9999", n_frames: int = 3, **kw) -> Path:
    """Write a synthetic scene dump that [`load_scene`][cplan_nuscenes.data.load_scene] can read.

    Args:
        path: Output `.npz` file; parent directories are created.
        scene: Scene name stored under `meta/scene`.
        n_frames: Number of frames (frame k uses `synthetic_frame_arrays(k, **kw)`).
        **kw: Passed to [`synthetic_frame_arrays`][cplan_nuscenes.data.synthetic_frame_arrays] (`speed`,
            `n_agents`, `seed`).

    Returns:
        The path written.
    """
    arrays = {"meta/scene": np.array(scene), "meta/n_frames": np.array(n_frames)}
    for k in range(n_frames):
        arrays.update({f"{k:03d}/{name}": v for name, v in synthetic_frame_arrays(k, **kw).items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path
