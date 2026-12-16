"""Constant-velocity agent predictions, as an ablation of the learned motion forecasts.

Wrapper component: `cv:<planner>` (e.g. "cv:refline+lattice", "cv:optim") runs any planner on a
copy of the frame in which the agent futures are replaced by constant-velocity extrapolation:

- forecasts: one mode per agent, centre(t) = box centre + box velocity * t, t = 0.5 ... 6 s in
  0.5 s steps (box velocity = the tracked box velocity, planning frame, m/s);
- future occupancy (t = 0.5 ... 2 s): the vehicle boxes (score >= occ_score_thresh) rasterised at
  their extrapolated positions with their current yaw; t = 0 keeps the frame's own grid.

Everything else (boxes, scores, map, CAN bus, command) is unchanged, so X vs cv:X isolates the value
of the learned motion forecasts for planning. Conventions: the planning frame of cplan.interface
(x right, y forward, metres; yaw in rad from +x).
"""

from dataclasses import replace

import cv2
import numpy as np

from .interface import DT, OCC_GRID, VEHICLE_IDS, Agents, Grid, PerceptionFrame, PlanOutput

N_FC = 12  # forecast steps (6 s), as UniAD


def _box_corners(xy, yaw, length, width):
    """Return the corners (..., 4, 2) of boxes with centres xy (..., 2), yaw (...) and length / width (...)."""
    c, s = np.cos(yaw), np.sin(yaw)
    dl = np.stack([c, s], -1) * (length / 2)[..., None]
    dw = np.stack([-s, c], -1) * (width / 2)[..., None]
    return np.stack([xy + dl + dw, xy + dl - dw, xy - dl - dw, xy - dl + dw], -2)  # (..., 4, 2)


def rasterise_boxes(xy, yaw, size, grid: Grid = OCC_GRID) -> np.ndarray:
    """Rasterise oriented boxes onto a BEV grid.

    Box corners are converted to continuous cell coordinates with 1/16-cell precision and filled
    with OpenCV (8-connected polygons). The grid's origin offset (ox, oy) is not applied, so use a
    grid centred on the planning-frame origin (such as OCC_GRID).

    Args:
        xy: (N, 2) float array of box centres in metres.
        yaw: (N,) float array of box headings in rad from +x.
        size: (N, 2) float array of (length, width) in metres.
        grid: Target grid (row = +y, col = +x).

    Returns:
        (n, n) bool array, True on cells covered by a box.
    """
    n = grid.size
    img = np.zeros((n, n), np.uint8)
    if len(xy):
        corners = _box_corners(xy, yaw, size[:, 0], size[:, 1])
        px = (corners + grid.half) / grid.res - 0.5  # continuous (col, row) of cell centres
        pts = np.round(px * 16).astype(np.int32)  # 4 fractional bits
        cv2.fillPoly(img, [p for p in pts], 1, lineType=cv2.LINE_8, shift=4)
    return img.astype(bool)


def cv_frame(frame: PerceptionFrame, occ_score_thresh: float = 0.3) -> PerceptionFrame:
    """Return a copy of a frame with constant-velocity forecasts and occupancy (see the module docstring).

    Agents get one forecast mode (probability 1) of 12 steps; occupancy steps 1.. are re-rasterised
    from the vehicle boxes (VEHICLE_IDS) with score >= occ_score_thresh, step 0 is kept.
    frame.extra gets prediction="constant_velocity". The input frame is not modified.

    Args:
        frame: The perception frame.
        occ_score_thresh: Minimum track score of the boxes rasterised into the future occupancy.

    Returns:
        The modified copy of the frame.
    """
    a = frame.agents
    t = DT * np.arange(1, N_FC + 1)
    fc = a.xy[:, None, None, :] + a.vel[:, None, None, :] * t[None, None, :, None]  # (N, 1, 12, 2)
    agents = Agents(
        xy=a.xy,
        size=a.size,
        yaw=a.yaw,
        vel=a.vel,
        labels=a.labels,
        scores=a.scores,
        forecasts=fc,
        mode_probs=np.ones((len(a), 1)),
    )
    occ = np.array(frame.occupancy, copy=True)
    veh = np.isin(a.labels, VEHICLE_IDS) & (a.scores >= occ_score_thresh)
    for k in range(1, occ.shape[0]):
        occ[k] = rasterise_boxes(a.xy[veh] + a.vel[veh] * (k * DT), a.yaw[veh], a.size[veh])
    extra = dict(frame.extra, prediction="constant_velocity")
    return replace(frame, agents=agents, occupancy=occ, extra=extra)


class CVPrediction:
    """Wrapper that plans with constant-velocity agent predictions.

    Has the Planner interface (name, params, reset, plan) without subclassing it; built by
    `get_planner("cv:<name>")`, which passes all params through to the inner planner.

    Attributes:
        inner: The wrapped planner.
        name: "cv:" + the inner planner's name.
        occ_score_thresh: Minimum track score of the boxes rasterised into the future occupancy.
    """

    def __init__(self, inner, occ_score_thresh: float = 0.3):
        """Wrap a planner.

        Args:
            inner: A Planner (or anything with name, params, reset and plan).
            occ_score_thresh: Minimum track score of the boxes rasterised into the future occupancy.
        """
        self.inner = inner
        self.name = f"cv:{inner.name}"
        self.occ_score_thresh = occ_score_thresh

    def params(self) -> dict:
        """Return the inner planner's resolved parameters as a plain dict."""
        return dict(self.inner.params())

    def reset(self):
        """Reset the inner planner."""
        self.inner.reset()

    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan with the inner planner on the constant-velocity copy of the frame.

        Args:
            frame: The perception frame.

        Returns:
            The inner planner's PlanOutput with info["prediction"] = "constant_velocity".
        """
        out = self.inner.plan(cv_frame(frame, self.occ_score_thresh))
        out.info = dict(out.info, prediction="constant_velocity")
        return out
