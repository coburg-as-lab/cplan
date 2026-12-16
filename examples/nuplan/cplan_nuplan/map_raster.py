"""nuPlan HD map -> the BEV masks of cplan.interface.PerceptionFrame (drivable, lanes).

Benchmark: nuPlan closed loop. Needs shapely at import and nuplan-devkit's map API at run time
(both from the devkit environment, examples/nuplan/README.md). No environment variables (the map itself comes from
the devkit). Masks are drawn in cplan's ego frame (origin = planned point, x right, y forward, metres); map geometry
is in nuPlan's global frame.

The masks:

- drivable (MAP_GRID): nuPlan's DRIVABLE_AREA layer (road segments + intersections + generic drivable areas + car
  parks), the layer nuPlan's drivable_area_compliance metric checks;
- `lanes[0]`, divider (LANE_GRID): lane boundaries shared by two lanes (left boundary of one lane = right boundary
  of another), i.e. painted lane dividers, not road edges; 1 px lines;
- `lanes[1]`, crossing: crosswalk polygons, filled;
- `lanes[2]`, contour: road boundary = inner edge of the drivable area rasterised on LANE_GRID.

Each mask is drawn on the grid object the planners use for its lookups (frames.fill_polygons etc. use
the grid's own half/res/ox/oy), so LANE_GRID's nuScenes -0.96 m y-offset is honoured, not baked in.

Map geometry is fetched around the ego with a square query of `query_radius` m and cached in global
coordinates until the ego has moved `refresh_dist` m (query_radius - refresh_dist must exceed the grid
half-diagonal, 72.4 m). Per step only the cached coordinates are transformed and rasterised.
Fast path: the map's GeoDataFrames (NuPlanMap._get_vector_map_layer, devkit v1.2.2) with their spatial
index; fallback for other AbstractMap implementations: the public get_proximal_map_objects API.
"""

import logging

import numpy as np

try:
    from shapely.geometry import box as shapely_box
except ImportError as _e:  # pragma: no cover - depends on the environment
    raise ImportError(
        "cplan_nuplan.map_raster needs shapely (installed with nuplan-devkit's requirements, "
        "see examples/nuplan/README.md)"
    ) from _e

from cplan.interface import LANE_GRID, MAP_GRID

from .frames import draw_polylines, fill_polygons, global_to_local, inner_boundary

logger = logging.getLogger(__name__)


def _polys(geom):
    """Convert a shapely (Multi)Polygon to a list of (exterior (P, 2), [interiors]); other types are skipped."""
    if geom is None or geom.is_empty:
        return []
    gs = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    out = []
    for g in gs:
        if g.geom_type != "Polygon":
            continue
        out.append(
            (np.asarray(g.exterior.coords, float)[:, :2], [np.asarray(h.coords, float)[:, :2] for h in g.interiors])
        )
    return out


def _lines(geom):
    """Convert a shapely (Multi)LineString to a list of (P, 2) coordinate arrays."""
    if geom is None or geom.is_empty:
        return []
    gs = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    return [np.asarray(g.coords, float)[:, :2] for g in gs if g.geom_type == "LineString"]


class MapRasterizer:
    """Rasterise the drivable area, lane dividers, crosswalks and road contour around the ego.

    Attributes:
        n_refresh: Number of map queries so far (cache refreshes).
    """

    def __init__(
        self,
        map_api,
        query_radius: float = 120.0,
        refresh_dist: float = 40.0,
        divider_px: int = 1,
        drivable_margin: float = 0.0,
        drivable_layers: str = "drivable_area",
    ):
        """Set up the rasteriser.

        No map query happens before the first [`rasterize`][cplan_nuplan.map_raster.MapRasterizer.rasterize].

        Args:
            map_api: nuPlan AbstractMap (NuPlanMap for the fast path).
            query_radius: Half side (m) of the square map query around the ego.
            refresh_dist: Ego displacement (m) after which the map is queried again.
            divider_px: Line width of the lane dividers (pixels).
            drivable_margin: Erosion (m) of the drivable area (drivable mask and road contour), 0 = off. The
                queried polygons are united and eroded by this margin, so footprint checks against the raster
                (cell centre rule, up to half a cell = 0.26 m / 0.36 m diagonal of slack) keep a margin to the
                road edge. Fast path only.
            drivable_layers: `"drivable_area"` (nuPlan's DRIVABLE_AREA layer) or `"navsim"` (ROADBLOCK +
                INTERSECTION + CARPARK_AREA, the polygons NAVSIM's PDM scorer counts). Fast path only.

        Raises:
            AssertionError: If query_radius - refresh_dist does not exceed the grid half-diagonal + 1 m.
            ValueError: If drivable_layers is unknown.
        """
        assert query_radius - refresh_dist > np.hypot(MAP_GRID.half, MAP_GRID.half) + 1.0, (
            "cache too small for the grid"
        )
        self.map_api = map_api
        self.query_radius = query_radius
        self.refresh_dist = refresh_dist
        self.divider_px = divider_px
        self.drivable_margin = float(drivable_margin)
        # "drivable_area": nuPlan's DRIVABLE_AREA layer (drivable_area_compliance). "navsim": the union NAVSIM's
        # PDMScorer counts as drivable (PDMDrivableMap.from_simulation + pdm_scorer drivable_area_idcs: ROADBLOCK,
        # INTERSECTION, CARPARK_AREA; no ROADBLOCK_CONNECTOR outside intersections, no generic drivable areas).
        if drivable_layers not in ("drivable_area", "navsim"):
            raise ValueError(f"unknown drivable_layers {drivable_layers!r}")
        self.drivable_layers = drivable_layers
        self._centre = None
        self._drv, self._div, self._xw = [], [], []
        self._divider_fids = None
        self.n_refresh = 0

    # ------------------------------------------------------------------ queries (global coordinates)
    def _layer(self, layer):
        """GeoDataFrame of a map layer (NuPlanMap private API; AttributeError for other maps)."""
        return self.map_api._get_vector_map_layer(layer)

    def _refresh(self, xy):
        """Query and cache the map geometry around global position xy (fast path, else the public API)."""
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L

        r = self.query_radius
        q = shapely_box(xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r)
        try:
            if self.drivable_layers == "navsim":
                geoms = []
                for lay in (L.ROADBLOCK, L.INTERSECTION, L.CARPARK_AREA):
                    g = self._layer(lay)
                    geoms.extend(list(g.geometry.values[g.sindex.query(q)]))
                geoms = np.array(geoms, dtype=object)
            else:
                drv = self._layer(L.DRIVABLE_AREA)
                geoms = drv.geometry.values[drv.sindex.query(q)]
            if self.drivable_margin > 0:
                from shapely.ops import unary_union

                # close the mm-cm gaps between adjacent DRIVABLE_AREA polygons first: eroding the union directly widened
                # them into ~2 m wide false non-drivable strips across lanes
                eps = 0.05
                self._drv = _polys(unary_union(list(geoms)).buffer(eps).buffer(-(self.drivable_margin + eps)))
            else:
                self._drv = [p for g in geoms for p in _polys(g)]
            if self._divider_fids is None:
                lanes = self._layer(L.LANE)
                ref = np.r_[lanes.left_boundary_fid.astype(str).values, lanes.right_boundary_fid.astype(str).values]
                u, c = np.unique(ref, return_counts=True)
                self._divider_fids = set(u[c >= 2])
            bnd = self._layer(L.BOUNDARIES)
            sel = bnd.iloc[bnd.sindex.query(q)]
            sel = sel[sel.fid.astype(str).isin(self._divider_fids)]
            self._div = [l for g in sel.geometry.values for l in _lines(g)]
            xw = self._layer(L.CROSSWALK)
            self._xw = [p for g in xw.geometry.values[xw.sindex.query(q)] for p in _polys(g)]
        except AttributeError:  # not a NuPlanMap: public API (slower)
            self._refresh_public(xy)
        self._centre = np.asarray(xy, float)
        self.n_refresh += 1

    def _refresh_public(self, xy):
        """Query the map through get_proximal_map_objects (drivable = roadblocks, connectors and car parks)."""
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L

        objs = self.map_api.get_proximal_map_objects(
            Point2D(*xy), self.query_radius, [L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.CARPARK_AREA, L.LANE, L.CROSSWALK]
        )
        self._drv = [
            p for k in (L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.CARPARK_AREA) for o in objs[k] for p in _polys(o.polygon)
        ]
        seen = {}
        for lane in objs[L.LANE]:
            for b in (lane.left_boundary, lane.right_boundary):
                seen.setdefault(b.id, [0, b])[0] += 1
        self._div = [np.array([[s.x, s.y] for s in b.discrete_path]) for n, b in seen.values() if n >= 2]
        self._xw = [p for o in objs[L.CROSSWALK] for p in _polys(o.polygon)]

    # ------------------------------------------------------------------ rasters (cplan frame)
    def rasterize(self, ego_xy, ego_yaw):
        """Rasterise the cached map around the ego, refreshing the cache when the ego has moved far enough.

        Args:
            ego_xy: (2,) global position of the planned point (nuPlan's rear axle), m.
            ego_yaw: Global heading of the ego (rad).

        Returns:
            `(drivable, lanes)`: (200, 200) bool on MAP_GRID and (3, 200, 200) bool on LANE_GRID (divider,
            crossing, contour), both in the cplan frame of the ego.
        """
        ego_xy = np.asarray(ego_xy, float)
        if self._centre is None or np.linalg.norm(ego_xy - self._centre) > self.refresh_dist:
            self._refresh(ego_xy)
        tf = lambda a: global_to_local(a, ego_xy, ego_yaw)  # noqa: E731
        drv_local = [(tf(e), [tf(h) for h in hs]) for e, hs in self._drv]
        drivable = fill_polygons(MAP_GRID, drv_local)
        drv_lane = fill_polygons(LANE_GRID, drv_local)
        lanes = np.zeros((3, LANE_GRID.n, LANE_GRID.n), bool)
        contour = inner_boundary(drv_lane)
        lanes[0] = draw_polylines(LANE_GRID, [tf(l) for l in self._div], self.divider_px) & ~contour
        lanes[1] = fill_polygons(LANE_GRID, [(tf(e), [tf(h) for h in hs]) for e, hs in self._xw])
        lanes[2] = contour
        return drivable, lanes
