"""Pure-numpy helpers for the nuPlan adapter (no devkit imports, unit-testable anywhere).

Benchmark: nuPlan closed loop (through [`cplan_nuplan.adapter`][cplan_nuplan.adapter]). Dependencies:
numpy; OpenCV only for [`draw_polylines`][cplan_nuplan.frames.draw_polylines], imported on first use. No environment
variables.

Frames
------
nuPlan global: x east, y north, heading from +x counter-clockwise; ego state reference = rear axle.
cplan frame (cplan.interface): planned point at the origin, x right, y forward, yaw from +x
(straight ahead = pi/2). The adapter puts the planned point on nuPlan's rear axle, so the cplan frame
is the global frame translated to the rear axle and rotated by (pi/2 - ego heading); it is a proper
rotation (no mirroring): left of the ego is -x, counter-clockwise yaw stays counter-clockwise.

Rasters
-------
Grids are the module objects of cplan.interface (OCC_GRID, MAP_GRID, LANE_GRID, including LANE_GRID's
nuScenes-specific -0.96 m y-offset): every raster is drawn with the geometry of the grid object the
planners later use for lookups (`Grid.to_cell` / `Grid.cell_centres`), so lookups stay consistent
whatever the offsets are. Polygons: a cell is set iff its centre is inside (exact scan-line fill);
lines: cv2.polylines (1/16 px precision; OpenCV is imported on first use, only draw_polylines needs it).
"""

import numpy as np

HALF_PI = np.pi / 2


def _cv2():
    """Import OpenCV on first use, with an installation hint if it is missing."""
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("cplan_nuplan.frames.draw_polylines needs OpenCV: pip install opencv-python-headless") from e
    return cv2


def wrap(a):
    """Wrap angles (rad, scalar or array) to [-pi, pi)."""
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _rot(phi):
    """2 x 2 counter-clockwise rotation matrix by phi (rad)."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def global_to_local(xy, ego_xy, ego_yaw):
    """Transform global points into the cplan frame of an ego pose.

    Args:
        xy: (..., 2) float array, global points (m).
        ego_xy: (2,) global position of the cplan origin (the planned point, nuPlan's rear axle).
        ego_yaw: Global heading of the ego (rad, counter-clockwise from +x).

    Returns:
        (..., 2) float array in the cplan frame (x right, y forward, m).
    """
    xy = np.asarray(xy, float)
    R = _rot(HALF_PI - ego_yaw)
    return (xy - np.asarray(ego_xy, float)) @ R.T


def local_to_global(xy, ego_xy, ego_yaw):
    """Transform cplan-frame points back into the global frame.

    Inverse of [`global_to_local`][cplan_nuplan.frames.global_to_local].

    Args:
        xy: (..., 2) float array in the cplan frame of the ego (x right, y forward, m).
        ego_xy: (2,) global position of the cplan origin.
        ego_yaw: Global heading of the ego (rad).

    Returns:
        (..., 2) float array of global points (m).
    """
    xy = np.asarray(xy, float)
    R = _rot(ego_yaw - HALF_PI)
    return xy @ R.T + np.asarray(ego_xy, float)


def vec_global_to_local(v, ego_yaw):
    """Rotate free vectors (e.g. velocities) from the global frame into the cplan frame (no translation).

    Args:
        v: (..., 2) float array of global vectors.
        ego_yaw: Global heading of the ego (rad).

    Returns:
        (..., 2) float array in the cplan frame.
    """
    return np.asarray(v, float) @ _rot(HALF_PI - ego_yaw).T


def yaw_global_to_local(yaw, ego_yaw):
    """Convert global headings (rad) into cplan-frame yaw (from +x, straight ahead = pi/2), wrapped to [-pi, pi)."""
    return wrap(np.asarray(yaw, float) - ego_yaw + HALF_PI)


def yaw_local_to_global(yaw, ego_yaw):
    """Convert cplan-frame yaw (rad) into global headings, wrapped to [-pi, pi)."""
    return wrap(np.asarray(yaw, float) + ego_yaw - HALF_PI)


# ----------------------------------------------------------------------------- rasters


def to_px(grid, xy):
    """Return continuous (col, row) pixel coordinates of cplan-frame points on `grid`.

    Args:
        grid: cplan.interface.Grid (uses its half, res, ox, oy).
        xy: (..., 2) float array of points (m).

    Returns:
        (..., 2) float array (col, row); integer values are cell centres.
    """
    xy = np.asarray(xy, float)
    col = (xy[..., 0] - grid.ox + grid.half) / grid.res - 0.5
    row = (xy[..., 1] - grid.oy + grid.half) / grid.res - 0.5
    return np.stack([col, row], -1)


def _pts(grid, xy):
    """Pixel coordinates as int32 with 4 fractional bits, for cv2 drawing with shift=4."""
    return np.round(to_px(grid, xy) * 16).astype(np.int32)  # 4 fractional bits (cv2 shift=4)


def _visible(grid, xy, margin=2.0):
    """Cheap bounding-box test: does the point set's bbox touch the grid (plus margin cells)?"""
    px = to_px(grid, xy)
    lo, hi = px.min(0), px.max(0)
    return bool(hi[0] >= -margin and hi[1] >= -margin and lo[0] <= grid.n + margin and lo[1] <= grid.n + margin)


def _scanline_fill(px, n, out):
    """Set out[r, c] for the cell centres inside the closed polygon px, in place.

    px is (P, 2) in continuous pixel coordinates (col, row), where integer values are cell centres. Even-odd rule
    within this one polygon; centres exactly on an edge count as inside.
    """
    a, b = px, np.roll(px, -1, axis=0)
    y0, y1 = a[:, 1], b[:, 1]
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    r0 = np.maximum(np.ceil(lo), 0).astype(int)
    r1 = np.minimum(np.ceil(hi) - 1, n - 1).astype(int)  # half-open [lo, hi) in y
    cnt = np.maximum(r1 - r0 + 1, 0)
    cnt[hi - lo < 1e-12] = 0  # horizontal edges never cross a scan line
    if cnt.sum() == 0:
        return
    e = np.repeat(np.arange(len(a)), cnt)
    rows = np.repeat(r0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    t = (rows - y0[e]) / (y1[e] - y0[e])
    xs = a[e, 0] + t * (b[e, 0] - a[e, 0])
    o = np.lexsort((xs, rows))
    rows, xs = rows[o], xs[o]
    rows, x_in, x_out = rows[0::2], xs[0::2], xs[1::2]  # crossings pair up per row (closed polygon)
    c0 = np.maximum(np.ceil(x_in - 1e-9), 0).astype(int)
    c1 = np.minimum(np.floor(x_out + 1e-9), n - 1).astype(int)
    ok = c1 >= c0
    diff = np.zeros((n, n + 1), np.int32)
    np.add.at(diff, (rows[ok], c0[ok]), 1)
    np.add.at(diff, (rows[ok], c1[ok] + 1), -1)
    out |= np.cumsum(diff[:, :n], axis=1) > 0


def fill_polygons(grid, polygons):
    """Rasterise the union of polygons minus their holes; a cell is set iff its centre is inside.

    Exact scan-line rule, unlike cv2.fillPoly, which also sets cells touched by the outline (up to ~0.3 m of
    dilation on MAP_GRID). Overlapping polygons are united (each is filled on its own); holes are subtracted
    after all exteriors are filled (holes of the nuPlan drivable area are medians / islands that no other
    drivable polygon covers). Polygons with fewer than 3 points or off the grid are skipped.

    Args:
        grid: cplan.interface.Grid to draw on.
        polygons: Iterable of (exterior (P, 2), [interior (Q, 2), ...]) in the cplan frame (m).

    Returns:
        (n, n) bool array (row = +y, col = +x).
    """
    n = grid.n
    ext = np.zeros((n, n), bool)
    hol = np.zeros((n, n), bool)
    for exterior, interiors in polygons:
        if len(exterior) < 3 or not _visible(grid, exterior):
            continue
        _scanline_fill(to_px(grid, exterior), n, ext)
        for h in interiors:
            if len(h) >= 3:
                _scanline_fill(to_px(grid, h), n, hol)
    return ext & ~hol


def rasterise_boxes_union(grid, xy, yaw, size):
    """Rasterise the union of oriented boxes on `grid` (cell-centre rule).

    Cells are selected with the cell-centre rule of [`fill_polygons`][cplan_nuplan.frames.fill_polygons].

    Unlike cplan.predict.rasterise_boxes (one even-odd fillPoly call: overlapping boxes cancel; kept there for
    nuScenes bit-identity), overlaps stay filled.

    Args:
        grid: cplan.interface.Grid to draw on.
        xy: (N, 2) box centres in the cplan frame (m).
        yaw: (N,) box yaws (rad from +x).
        size: (N, 2) length, width (m).

    Returns:
        (n, n) bool array.
    """
    if len(xy) == 0:
        return np.zeros((grid.n, grid.n), bool)
    corners = box_corners(xy, yaw, size[:, 0], size[:, 1])
    return fill_polygons(grid, [(c, []) for c in corners])


def draw_polylines(grid, lines, thickness=1):
    """Rasterise polylines with cv2.polylines (8-connected, 1/16 px precision).

    Args:
        grid: cplan.interface.Grid to draw on.
        lines: Iterable of (P, 2) polylines in the cplan frame (m); lines with fewer than 2 points or off
            the grid are skipped.
        thickness: Line width in pixels.

    Returns:
        (n, n) bool array.

    Raises:
        ImportError: If OpenCV is missing (only when there is something to draw).
    """
    n = grid.n
    img = np.zeros((n, n), np.uint8)
    pl = [_pts(grid, l) for l in lines if len(l) >= 2 and _visible(grid, l)]
    if pl:
        cv2 = _cv2()
        cv2.polylines(img, pl, False, 1, thickness=thickness, lineType=cv2.LINE_8, shift=4)
    return img > 0


def inner_boundary(mask):
    """Return the cells of `mask` with a 4-neighbour outside the mask (grid borders do not count as outside).

    Args:
        mask: (n, m) bool array.

    Returns:
        (n, m) bool array, the mask's inner boundary.
    """
    m = np.asarray(mask, bool)
    p = np.pad(m, 1, mode="edge")
    interior = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~interior


def box_corners(xy, yaw, length, width):
    """Return the corners of oriented boxes.

    Args:
        xy: (N, 2) box centres (a single (2,) centre is accepted).
        yaw: (N,) headings (rad from +x).
        length: (N,) or scalar lengths along the heading.
        width: (N,) or scalar widths.

    Returns:
        (N, 4, 2) corners: front-left, front-right, rear-right, rear-left in box terms.
    """
    xy, yaw = np.atleast_2d(np.asarray(xy, float)), np.atleast_1d(np.asarray(yaw, float))
    length, width = np.broadcast_to(length, yaw.shape), np.broadcast_to(width, yaw.shape)
    d = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    n = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
    hl, hw = (length / 2)[:, None], (width / 2)[:, None]
    return np.stack([xy + hl * d + hw * n, xy + hl * d - hw * n, xy - hl * d - hw * n, xy - hl * d + hw * n], 1)


# ----------------------------------------------------------------------------- polylines


def arclength(pl):
    """Return the cumulative arclength (P,) of a (P, 2) polyline, starting at 0 (empty for an empty polyline)."""
    pl = np.asarray(pl, float)
    if len(pl) == 0:
        return np.zeros(0)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]


def interp_polyline(pl, s_pl, s):
    """Return points at arclengths s along a polyline (linear interpolation, s clipped to the polyline).

    Args:
        pl: (P, 2) polyline.
        s_pl: (P,) its cumulative arclength ([`arclength`][cplan_nuplan.frames.arclength]).
        s: Scalar or (K,) arclengths (m).

    Returns:
        (2,) or (K, 2) points.
    """
    s = np.clip(np.asarray(s, float), s_pl[0], s_pl[-1])
    return np.stack([np.interp(s, s_pl, pl[:, 0]), np.interp(s, s_pl, pl[:, 1])], -1)


def project_point(pl, s_pl, q, s_lo=-np.inf, s_hi=np.inf, seg_mask=None):
    """Project a point onto a polyline.

    Args:
        pl: (P, 2) polyline.
        s_pl: (P,) its cumulative arclength.
        q: (2,) point.
        s_lo: Only segments overlapping [s_lo, s_hi] are searched.
        s_hi: Upper end of the search window (m).
        seg_mask: Optional (P - 1,) bool array of allowed segments. If no segment is left, all are searched.

    Returns:
        `(s, d, i)`: arclength of the projection, signed lateral offset (left of the segment direction
        positive, m) and the segment index.
    """
    a, b = pl[:-1], pl[1:]
    ab = b - a
    L2 = np.maximum((ab**2).sum(1), 1e-12)
    seg_ok = (s_pl[1:] >= s_lo) & (s_pl[:-1] <= s_hi)
    if seg_mask is not None:
        seg_ok &= seg_mask
    if not seg_ok.any():
        seg_ok[:] = True
    t = np.clip(((q - a) * ab).sum(1) / L2, 0, 1)
    proj = a + t[:, None] * ab
    d2 = ((q - proj) ** 2).sum(1)
    d2 = np.where(seg_ok, d2, np.inf)
    i = int(np.argmin(d2))
    s = s_pl[i] + t[i] * np.sqrt(L2[i])
    cross = ab[i, 0] * (q[1] - a[i, 1]) - ab[i, 1] * (q[0] - a[i, 0])
    return float(s), float(np.sign(cross) * np.sqrt(d2[i])), i


def heading_at(pl, s_pl, s):
    """Return the segment heading (rad from +x of the polyline's frame) at arclength s (clipped to the ends)."""
    i = int(np.clip(np.searchsorted(s_pl, s, side="right") - 1, 0, len(pl) - 2))
    d = pl[i + 1] - pl[i]
    return float(np.arctan2(d[1], d[0]))


# ----------------------------------------------------------------------------- command

RIGHT, LEFT, STRAIGHT = 0, 1, 2  # UniAD command indices (cplan.refline)


def travel_3s(v0, a0, t=3.0, a_min=-4.0, a_max=2.0, s_min=3.0, s_max=40.0):
    """Return the expected travel distance in t seconds, exactly as cplan.refline's lateral3s rule.

    Constant acceleration a0 (clipped to [a_min, a_max]) from speed v0, stopping at standstill; the result is
    clipped to [s_min, s_max]. Non-finite inputs count as 0.

    Args:
        v0: Current speed (m/s).
        a0: Current acceleration (m/s^2).
        t: Horizon (s).
        a_min: Lower acceleration clip (m/s^2).
        a_max: Upper acceleration clip (m/s^2).
        s_min: Lower distance clip (m).
        s_max: Upper distance clip (m).

    Returns:
        Distance (m).
    """
    v0 = float(v0) if np.isfinite(v0) else 0.0
    a0 = float(np.clip(a0 if np.isfinite(a0) else 0.0, a_min, a_max))
    t_stop = v0 / -a0 if a0 < 0 and v0 > 0 else np.inf
    tt = min(t, t_stop)
    return float(np.clip(max(v0, 0.0) * tt + 0.5 * a0 * tt**2, s_min, s_max))


def command_from_line(line_local, v0, a0, lat=2.0):
    """Derive the UniAD-style navigation command from a route centreline (the benchmark rule).

    The lateral offset x of the line point at the expected 3 s travel distance
    ([`travel_3s`][cplan_nuplan.frames.travel_3s]) decides: x >= lat -> right (0), x <= -lat -> left (1), else
    straight (2).

    Args:
        line_local: (P, 2) centreline in the cplan frame, starting at the ego's projection.
        v0: Ego speed (m/s).
        a0: Ego acceleration (m/s^2).
        lat: Lateral threshold (m).

    Returns:
        `(command, x, s3)`: command index, lateral offset (m) and travel distance (m).
    """
    s3 = travel_3s(v0, a0)
    line_local = np.asarray(line_local, float)
    sl = arclength(line_local)
    x = float(interp_polyline(line_local, sl, s3)[0]) if len(line_local) >= 2 else 0.0
    cmd = RIGHT if x >= lat else LEFT if x <= -lat else STRAIGHT
    return cmd, x, s3
