"""The planner interface: input type, output type, grids and constants shared by all planners.

ONE frame everywhere (the "planning frame"): the ego frame at the current time with the planned point at the
origin, x right, y forward, metres, yaw in rad measured from +x (so driving straight ahead has yaw = pi/2). Times
in seconds. The conventions follow UniAD's lidar frame on nuScenes, where the package was first used; an adapter
converts its dataset or simulator into this frame (see the nuScenes and nuPlan examples).

A planner receives a [`PerceptionFrame`][cplan.interface.PerceptionFrame] (tracked boxes with forecasts, BEV occupancy
and map masks, ego CAN-bus state, navigation command) and returns a [`PlanOutput`][cplan.interface.PlanOutput] with
N_STEPS waypoints of the planned reference point at t = DT, 2 DT, ..., HORIZON. The BEV rasters use the
[`Grid`][cplan.interface.Grid] conventions below (OCC_GRID, MAP_GRID, LANE_GRID).
"""

from dataclasses import dataclass, field

import numpy as np

N_STEPS = 6  # output waypoints
DT = 0.5  # seconds between waypoints
HORIZON = N_STEPS * DT  # s, planning horizon of the output (3 s)

# Ego footprint used by UniAD's planning metric (nuScenes Renault Zoe)
EGO_LENGTH = 4.084
EGO_WIDTH = 1.85

# UniAD detection classes (index = Agents.labels value)
CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
VEHICLE_IDS = (0, 1, 2, 3, 4, 6, 7)  # classes counted as vehicles (UniAD's occupancy / metric)


@dataclass
class Grid:
    """Square BEV grid of n x n cells: row = +y, col = +x.

    Cell (r, c) centre = (-half + (c + .5) * res + ox, -half + (r + .5) * res + oy).

    Attributes:
        half: Distance in metres from the grid origin (ox, oy) to the outer cell edges.
        res: Cell size in metres.
        n: Cells per side.
        ox: x in metres of the grid origin in the planning frame.
        oy: y in metres of the grid origin in the planning frame.
    """

    half: float  # m, distance from the grid origin (ox, oy) to the outer cell edges
    res: float  # m, cell size
    n: int = 200  # cells per side
    ox: float = 0.0  # m, x of the grid origin in the planning frame
    oy: float = 0.0  # m, y of the grid origin in the planning frame

    @property
    def size(self) -> int:
        """Cells per side (alias of n)."""
        return self.n

    def to_cell(self, xy):
        """Return the cells containing the given points.

        Args:
            xy: (..., 2) float array of points in metres.

        Returns:
            Tuple (row, col) of (...) int arrays; indices may lie off the grid (see
            [`inside`][cplan.interface.Grid.inside]).
        """
        xy = np.asarray(xy, dtype=float)
        c = np.floor((xy[..., 0] - self.ox + self.half) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.oy + self.half) / self.res).astype(int)
        return r, c

    def inside(self, r, c):
        """Check which cell indices lie on the grid.

        Args:
            r: Int array of row indices.
            c: Int array of column indices (same shape).

        Returns:
            Bool array, True where (r, c) is a valid cell index.
        """
        return (r >= 0) & (r < self.size) & (c >= 0) & (c < self.size)

    def cell_centres(self, r, c):
        """Return the planning-frame centres of cells.

        Args:
            r: (...) int array of row indices.
            c: (...) int array of column indices.

        Returns:
            (..., 2) float array of cell centres (x, y) in metres.
        """
        return np.stack(
            [
                -self.half + (np.asarray(c) + 0.5) * self.res + self.ox,
                -self.half + (np.asarray(r) + 0.5) * self.res + self.oy,
            ],
            axis=-1,
        )

    def lookup(self, grid, xy, outside=False) -> np.ndarray:
        """Look up a 2-D raster at the given points (nearest cell).

        Args:
            grid: (n, n) array on this grid (index time steps of stacked rasters first).
            xy: (..., 2) float array of points in metres.
            outside: Value returned for points off the grid.

        Returns:
            (...) array of `grid`'s dtype.
        """
        grid = np.asarray(grid)
        assert grid.ndim == 2, "lookup expects a 2-D grid (index time steps first)"
        r, c = self.to_cell(xy)
        ok = self.inside(r, c)
        out = np.full(r.shape, outside, dtype=grid.dtype)
        out[ok] = grid[r[ok], c[ok]]
        return out


# Cell centres verified against UniAD's rasterisers and the nuScenes HD map :
# occupancy and drivable cells are centred at (idx - 100) * res, i.e. half a cell below the naive
# convention (UniAD's GT occupancy rasteriser rounds box corners to cell centres at (i - 100) * 0.5).
OCC_GRID = Grid(half=50.25, res=0.5)  # occupancy, 200 x 200, centres (idx - 100) * 0.5
MAP_GRID = Grid(half=51.456, res=0.512)  # drivable mask, 200 x 200, centres (idx - 100) * 0.512
# UniAD rasterises dividers / crossings / contours around the EGO origin (rear axle), not the lidar:
# in the lidar frame the lane masks sit ~0.96 m (lidar2ego x, 0.94-0.99 m) too far forward.
# Fit vs the HD map on val GT masks: dx -0.09, dy -0.99 m relative to the naive convention.
LIDAR_AHEAD_OF_EGO = 0.96
LANE_GRID = Grid(half=51.2, res=0.512, oy=-LIDAR_AHEAD_OF_EGO)  # map_lanes (divider, crossing, contour)


@dataclass
class Agents:
    """Tracked objects (ego excluded). All arrays share the first dimension N.

    Attributes:
        xy: (N, 2) float array of box centres in metres.
        size: (N, 2) float array of (length, width) in metres.
        yaw: (N,) float array of headings in rad from +x.
        vel: (N, 2) float array of velocity estimates in m/s.
        labels: (N,) int array of class ids (index into CLASSES).
        scores: (N,) float array of track scores.
        forecasts: (N, M, 12, 2) float array of absolute future box centres in metres for M modes at
            t = 0.5, 1.0, ..., 6 s.
        mode_probs: (N, M) float array of mode probabilities (softmax of the forecast scores).
    """

    xy: np.ndarray  # (N, 2) box centre, m
    size: np.ndarray  # (N, 2) length, width, m
    yaw: np.ndarray  # (N,) heading, rad from +x
    vel: np.ndarray  # (N, 2) velocity estimate, m/s
    labels: np.ndarray  # (N,) class ids, see CLASSES
    scores: np.ndarray  # (N,) track scores
    forecasts: np.ndarray  # (N, M, 12, 2) absolute future centres @0.5 s (t = 0.5 ... 6 s)
    mode_probs: np.ndarray  # (N, M) softmax of forecast scores

    def __len__(self) -> int:
        """Return the number of agents N."""
        return len(self.xy)


@dataclass
class PerceptionFrame:
    """Everything a planner may use: perception outputs plus the CAN-bus ego state.

    Attributes:
        token: Sample id.
        scene: Scene id.
        index: Frame index within the scene.
        command: Navigation command: 0 right, 1 left, 2 straight.
        ego_speed: Forward speed in m/s.
        ego_accel: Longitudinal acceleration in m/s^2.
        ego_yaw_rate: Yaw rate in rad/s, positive when turning left.
        agents: The tracked objects with forecasts.
        occupancy: (5, 200, 200) bool array of predicted vehicle occupancy at t = 0, 0.5, 1, 1.5,
            2 s on OCC_GRID.
        drivable: (200, 200) bool drivable-area mask on MAP_GRID.
        lanes: (3, 200, 200) bool masks (divider, crossing, contour) on LANE_GRID (not MAP_GRID).
        uniad_plan: (6, 2) float array, the perception model's own final plan, if it has one (named after
            UniAD, whose plan after its collision optimizer it held on nuScenes); only the baselines `uniad` /
            `uniad_pre_optim` read it. Fill with zeros or NaN when there is none.
        uniad_plan_pre_optim: (6, 2) float array, the perception model's plan before post-processing (UniAD:
            its learned planner alone); read only by the baseline `uniad_pre_optim`.
        extra: Adapter-specific extras, e.g. "speed_limit" (m/s) and "route_centerline" ((P, 2)
            float array) as set by the nuPlan example's adapter.
    """

    token: str  # sample id
    scene: str  # scene id
    index: int  # frame index within the scene
    command: int  # 0 right, 1 left, 2 straight
    ego_speed: float  # m/s, forward (CAN pose ~10 ms after the sample, as UniAD gets it)
    ego_accel: float  # m/s^2, longitudinal
    ego_yaw_rate: float  # rad/s, + = turning left
    agents: Agents
    occupancy: np.ndarray  # (5, 200, 200) bool, t = 0, .5, 1, 1.5, 2 s; vehicles only; OCC_GRID
    drivable: np.ndarray  # (200, 200) bool; MAP_GRID
    lanes: np.ndarray  # (3, 200, 200) bool: divider, crossing, contour; LANE_GRID (not MAP_GRID!)
    uniad_plan: np.ndarray  # (6, 2) the perception model's own final plan (baseline "uniad" only)
    uniad_plan_pre_optim: np.ndarray  # (6, 2) its plan before post-processing (baseline "uniad_pre_optim" only)
    # adapter-specific extras, e.g. "speed_limit" (m/s) and "route_centerline" ((P, 2)) from the nuPlan example
    extra: dict = field(default_factory=dict)


@dataclass
class FrameGT:
    """Ground truth for evaluation only. Planners must never see this.

    Attributes:
        traj: (6, 2) float array of ground-truth ego waypoints in metres at t = 0.5 ... 3 s.
        mask: (6,) bool array of valid steps.
        occ: (6, 200, 200) bool ground-truth occupancy at t = 0.5 ... 3 s (OCC_GRID). Steps past the
            scene end are all True, so mask with `mask` before using it.
    """

    traj: np.ndarray  # (6, 2)
    mask: np.ndarray  # (6,) bool, valid steps
    # (6, 200, 200) bool GT occupancy at t = .5 ... 3 s (UniAD metric); steps past the scene end are ALL
    # True (UniAD fills 255): mask with `mask` before any GT-perception use
    occ: np.ndarray


@dataclass
class PlanOutput:
    """A planner's result: waypoints of the planned reference point plus diagnostics.

    `traj` is converted to float64 and validated on construction.

    Attributes:
        traj: (N_STEPS, 2) float64 array of waypoints (x, y) in metres at t = 0.5, 1.0, ..., 3 s.
        info: Planner-specific diagnostics.

    Raises:
        ValueError: `traj` does not have shape (N_STEPS, 2) or contains non-finite values.
    """

    traj: np.ndarray  # (N_STEPS, 2), waypoints at t = .5 ... 3 s
    info: dict = field(default_factory=dict)  # planner-specific diagnostics

    def __post_init__(self):
        """Convert `traj` to float64 and validate its shape and values."""
        self.traj = np.asarray(self.traj, dtype=np.float64)
        if self.traj.shape != (N_STEPS, 2):
            raise ValueError(f"traj must be ({N_STEPS}, 2), got {self.traj.shape}")
        if not np.all(np.isfinite(self.traj)):
            raise ValueError("traj contains non-finite values")
