"""Open-loop planning metrics on the nuScenes perception dumps.

Part of the nuScenes example: open loop on perception dumps (see [`cplan_nuscenes.data`][cplan_nuscenes.data]). Needs
scikit-image (extra `nuscenes`: `pip install 'cplan[nuscenes]'`), imported on first use. No environment variables.

Two L2 conventions are computed side by side by [`UniADMetric`][cplan_nuscenes.eval.UniADMetric]:

* UniAD's metric: an exact numpy replica of UniAD's PlanningMetric (planning_metrics.py, as called in
  apis/test.py): per-step L2 with the GT mask, divided by ALL frames; centre-cell and box collision
  with GT occupancy at t = 0.5 ... 3 s, skipping steps where the GT path itself collides. Reported at
  1 / 2 / 3 s = steps 2, 4, 6 (exact horizon, not averaged over earlier steps).
* STP-3 L2: L2 averaged over the steps up to each horizon, over frames with a full GT mask
  (the convention VAD / SparseDrive / DiffusionDrive tables use).

Frame and units: plans and GT trajectories in UniAD's lidar frame = cplan's ego frame (x right, y forward,
metres). GT occupancy is UniAD's 200 x 200 BEV grid of 0.5 m cells (row = +y, col = +x); the ego box is
UniAD's (4.084 m x 1.85 m, centre 0.5 m ahead of the planned point).

Module constants: `H` / `W` ego box length / width (m), `DX` cell size (m), `BX` grid offset (m, UniAD's
`bx`: cell index = int((coordinate - BX) / DX)), `BEV` cells per side.
"""

from typing import Optional

import numpy as np

H, W = 4.084, 1.85
DX, BX, BEV = 0.5, -49.75, 200
_RC: Optional[np.ndarray] = None


def _footprint_cells() -> np.ndarray:
    """Return the (P, 2) cell offsets of UniAD's ego box (Zoe 4.084 x 1.85 m, centre 0.5 m ahead), cached.

    Raises:
        ImportError: If scikit-image is not installed.
    """
    global _RC
    if _RC is None:
        try:
            from skimage.draw import polygon
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "cplan_nuscenes.eval needs scikit-image for UniAD's box collision metric: pip install 'cplan[nuscenes]'"
            ) from e
        pts = np.array([[-H / 2 + 0.5, W / 2], [H / 2 + 0.5, W / 2], [H / 2 + 0.5, -W / 2], [-H / 2 + 0.5, -W / 2]])
        pts = (pts - BX) / DX
        pts = pts[:, [1, 0]]
        rr, cc = polygon(pts[:, 1], pts[:, 0])
        _RC = np.stack([rr, cc], -1)
    return _RC


def _box_coll(traj, seg):
    """Replicate UniAD's evaluate_single_coll: per-step box collision of traj (6, 2) with seg (6, 200, 200)."""
    tr = traj[:, None, [1, 0]] / DX + _footprint_cells()  # (6, P, 2) rows from y, cols from x
    r = np.clip(tr[..., 0].astype(np.int32), 0, BEV - 1)
    c = np.clip(tr[..., 1].astype(np.int32), 0, BEV - 1)
    return np.array([seg[t, r[t], c[t]].any() for t in range(len(traj))])


class UniADMetric:
    """Accumulate UniAD's open-loop planning metric (and STP-3 L2) over frames.

    Call [`update`][cplan_nuscenes.eval.UniADMetric.update] once per frame, then
    [`compute`][cplan_nuscenes.eval.UniADMetric.compute] for the averages.

    Attributes:
        n: Number of plan steps evaluated (6 = 0.5 ... 3 s).
        obj_col: (n,) summed centre-cell collisions per step.
        obj_box_col: (n,) summed box collisions per step.
        l2: (n,) summed masked L2 errors per step (m).
        total: Number of frames added.
        stp3_err: Per-frame (n,) L2 errors for the STP-3 convention.
        stp3_valid: Per-frame flags: GT mask complete.

    Example:
        Evaluate a planner on one scene (`path` from
        [`cplan_nuscenes.data.scene_path`][cplan_nuscenes.data.scene_path]):

        ```python
        m = UniADMetric()
        for frame, gt in load_scene(path):
            m.update(planner.plan(frame).traj, gt.traj, gt.mask, gt.occ)
        print(format_metrics(m.compute()))
        ```
    """

    def __init__(self, n: int = 6):
        """Create an empty accumulator.

        Args:
            n: Plan steps to evaluate (0.5 s apart); the reported 1 / 2 / 3 s values need n = 6.
        """
        self.n = n
        self.obj_col = np.zeros(n)
        self.obj_box_col = np.zeros(n)
        self.l2 = np.zeros(n)
        self.total = 0
        self.stp3_err, self.stp3_valid = [], []

    def update(self, traj, gt_traj, gt_mask, gt_occ) -> None:
        """Add one frame.

        Args:
            traj: Planned waypoints, (>= n, 2) float array, metres, UniAD's lidar frame (only the first n count).
            gt_traj: GT future ego positions, (>= n, 2) float array, same frame.
            gt_mask: (n,) bool array, valid GT steps (`FrameGT.mask`).
            gt_occ: (n, 200, 200) bool GT occupancy at t = 0.5 ... 3 s (`FrameGT.occ`).

        Raises:
            ImportError: On the first call if scikit-image is not installed.
        """
        traj, gt_traj = np.asarray(traj, float)[: self.n], np.asarray(gt_traj, float)[: self.n]
        m = np.asarray(gt_mask, bool)[: self.n]
        err = np.linalg.norm(traj - gt_traj, axis=-1)
        self.l2 += np.where(m, err, 0.0)
        gt_box = _box_coll(gt_traj, gt_occ)
        yi = ((traj[:, 1] - BX) / DX).astype(np.int64)
        xi = ((traj[:, 0] - BX) / DX).astype(np.int64)
        m1 = (yi >= 0) & (yi < BEV) & (xi >= 0) & (xi < BEV) & ~gt_box
        ti = np.arange(self.n)
        self.obj_col[ti[m1]] += gt_occ[ti[m1], yi[m1], xi[m1]]
        box = _box_coll(traj, gt_occ)
        self.obj_box_col += box & ~gt_box
        self.total += 1
        self.stp3_err.append(err)
        self.stp3_valid.append(m.all())

    def compute(self) -> dict:
        """Compute the averages over all frames added so far.

        Returns:
            Dict with `frames` (count); lists of three values at 1 / 2 / 3 s: `L2` (m, UniAD convention),
            `obj_col` and `obj_box_col` (centre-cell and box collision rates, %), `L2_stp3` (m, STP-3
            convention, NaN without valid frames); and the averages `L2_avg`, `obj_box_col_avg`,
            `L2_stp3_avg` over the three horizons.
        """
        n = max(self.total, 1)
        e = np.array(self.stp3_err)[np.array(self.stp3_valid)] if self.stp3_err else np.zeros((0, self.n))
        stp3 = [e[:, :k].mean() if len(e) else np.nan for k in (2, 4, 6)]
        out = dict(
            frames=self.total,
            L2=(self.l2 / n)[[1, 3, 5]].tolist(),
            obj_col=(100 * self.obj_col / n)[[1, 3, 5]].tolist(),
            obj_box_col=(100 * self.obj_box_col / n)[[1, 3, 5]].tolist(),
            L2_stp3=stp3,
        )
        out["L2_avg"] = float(np.mean(out["L2"]))
        out["obj_box_col_avg"] = float(np.mean(out["obj_box_col"]))
        out["L2_stp3_avg"] = float(np.mean(stp3))
        return out


def format_metrics(m: dict) -> str:
    """Format the result of [`UniADMetric.compute`][cplan_nuscenes.eval.UniADMetric.compute] as one line.

    Args:
        m: Dict returned by [`UniADMetric.compute`][cplan_nuscenes.eval.UniADMetric.compute] (extra keys are ignored).

    Returns:
        A one-line summary of frames, UniAD L2, box and centre collision rates and STP-3 L2.
    """
    f = lambda v: " ".join(f"{x:.3f}" for x in v)  # noqa: E731
    return (
        f"frames {m['frames']} | UniAD L2 1/2/3 s {f(m['L2'])} (avg {m['L2_avg']:.3f}) | "
        f"box col % {f(m['obj_box_col'])} (avg {m['obj_box_col_avg']:.3f}) | centre col % {f(m['obj_col'])} | "
        f"STP-3 L2 {f(m['L2_stp3'])} (avg {m['L2_stp3_avg']:.3f})"
    )
