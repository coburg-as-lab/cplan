"""Devkit-free parts of the nuPlan adapter: frame transforms, rasters, command rule, dense trajectories."""

import numpy as np
import pytest

from cplan.interface import MAP_GRID, OCC_GRID
from cplan_nuplan import frames as F
from cplan_nuplan.trajectory import dense_from_native, dense_states


def test_global_local_roundtrip():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(10, 2)) * 30
    ego, yaw = np.array([100.0, -50.0]), 0.7
    loc = F.global_to_local(pts, ego, yaw)
    np.testing.assert_allclose(F.local_to_global(loc, ego, yaw), pts, atol=1e-9)
    # a point straight ahead of the ego is on +y; to its left is -x
    ahead = ego + 5 * np.array([np.cos(yaw), np.sin(yaw)])
    left = ego + 2 * np.array([-np.sin(yaw), np.cos(yaw)])
    np.testing.assert_allclose(F.global_to_local(ahead, ego, yaw), [0, 5], atol=1e-9)
    np.testing.assert_allclose(F.global_to_local(left, ego, yaw), [-2, 0], atol=1e-9)
    assert F.yaw_global_to_local(yaw, yaw) == pytest.approx(np.pi / 2)
    assert F.yaw_local_to_global(np.pi / 2, yaw) == pytest.approx(yaw)


def test_fill_polygons_centre_rule():
    sq = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    m = F.fill_polygons(OCC_GRID, [(sq, [])])
    # OCC_GRID: 0.5 m cells, centres at (idx - 100) * 0.5; rows half-open in y [-1, 1), columns closed in x
    rows, cols = np.nonzero(m)
    assert rows.min() == 98 and rows.max() == 101 and cols.min() == 98 and cols.max() == 102
    hole = 0.3 * sq
    m2 = F.fill_polygons(OCC_GRID, [(sq, [hole])])
    assert not m2[100, 100] and m2.sum() == m.sum() - 1


def test_rasterise_boxes_union_keeps_overlaps():
    xy = np.array([[0.0, 0.0], [0.5, 0.0]])
    m = F.rasterise_boxes_union(OCC_GRID, xy, np.array([np.pi / 2, np.pi / 2]), np.array([[4.0, 2.0], [4.0, 2.0]]))
    assert m[100, 100]  # inside both boxes
    assert F.rasterise_boxes_union(OCC_GRID, np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2))).sum() == 0


def test_draw_polylines():
    pytest.importorskip("cv2")
    m = F.draw_polylines(MAP_GRID, [np.array([[0.0, -10.0], [0.0, 10.0]])])
    assert m.any() and m[:, 100].sum() + m[:, 99].sum() >= 30


def test_inner_boundary():
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    b = F.inner_boundary(mask)
    assert b.sum() == 20 and not b[4, 4]


def test_command_rule():
    straight = np.stack([np.zeros(100), np.arange(100.0)], 1)
    assert F.command_from_line(straight, 5.0, 0.0)[0] == F.STRAIGHT
    right = straight + np.stack([0.01 * np.arange(100.0) ** 2, np.zeros(100)], 1)
    assert F.command_from_line(right, 10.0, 0.0)[0] == F.RIGHT
    assert F.command_from_line(right * [-1, 1], 10.0, 0.0)[0] == F.LEFT


def test_polyline_helpers():
    pl = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    s = F.arclength(pl)
    np.testing.assert_allclose(s, [0, 10, 20])
    np.testing.assert_allclose(F.interp_polyline(pl, s, 15.0), [10, 5])
    s_q, d, i = F.project_point(pl, s, np.array([5.0, 1.0]))
    assert s_q == pytest.approx(5.0) and d == pytest.approx(1.0) and i == 0
    assert F.heading_at(pl, s, 15.0) == pytest.approx(np.pi / 2)


def test_dense_states_straight_plan():
    plan = np.stack([np.zeros(6), 2.5 * np.arange(1, 7)], 1)  # 5 m/s straight ahead
    D = dense_states(plan, 5.0, horizon=8.0, dt=0.1)
    assert len(D["t"]) == 81
    np.testing.assert_allclose(D["xy"][5::5][:6], plan, atol=1e-9)  # waypoints reproduced at t_k
    np.testing.assert_allclose(D["v"][:31], 5.0, atol=1e-6)
    np.testing.assert_allclose(D["yaw"], np.pi / 2, atol=1e-9)
    np.testing.assert_allclose(D["kappa"], 0.0, atol=1e-9)
    assert D["xy"][-1, 1] == pytest.approx(40.0)  # constant final speed beyond 3 s


def test_dense_states_standing_and_robust():
    D = dense_states(np.zeros((6, 2)), 0.0)
    assert np.allclose(D["xy"], 0) and np.allclose(D["v"], 0)
    plan = np.array([[0, 1.0], [0, 2.0], [0, 1.95], [0, 3.0], [0, 4.0], [0, 5.0]])
    R = dense_states(plan, 2.0, robust=True)
    assert np.all(np.diff(R["xy"][:, 1]) >= -1e-9) and np.allclose(R["yaw"], np.pi / 2, atol=1e-6)


def test_dense_from_native_resamples():
    t = np.arange(0, 3.01, 0.05)
    native = dict(
        t=t,
        xy=np.stack([np.zeros_like(t), 4.0 * t], 1),
        yaw=np.full_like(t, np.pi / 2),
        v=np.full_like(t, 4.0),
        a=np.zeros_like(t),
        kappa=np.zeros_like(t),
    )
    D = dense_from_native(native, 8.0, 0.1)
    assert D["t"][1] == pytest.approx(0.1)
    np.testing.assert_allclose(D["xy"][:31, 1], 4.0 * D["t"][:31], atol=1e-9)


def test_brake_straight():
    from cplan_nuplan.trajectory import brake_straight

    p = brake_straight(4.0, 4.0)
    assert p.shape == (6, 2) and np.allclose(p[:, 0], 0)
    np.testing.assert_allclose(p[1:, 1], 2.0)  # stopped after 1 s and 2 m
