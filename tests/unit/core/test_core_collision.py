"""cplan.collision and cplan.vehicle on hand-made boxes."""

import numpy as np
import pytest
from core_frames import STOPPED_CAR_Y, make_frame

from cplan.collision import (
    CollisionChecker,
    CollisionParams,
    circles,
    ego_circles,
    footprint_corners,
    footprint_points,
    headings_from_traj,
)
from cplan.interface import EGO_LENGTH, EGO_WIDTH
from cplan.vehicle import (
    NUSCENES_EGO,
    EgoVehicle,
    ego_vehicle,
    is_vehicle_aware,
    kinematic,
    use_ego_vehicle,
)


def test_headings_from_traj():
    traj = np.array([[0.0, 1.0], [1.0, 2.0], [1.0, 2.01], [1.0, 3.0]])
    yaw = headings_from_traj(traj)
    assert yaw[0] == pytest.approx(np.pi / 2)
    assert yaw[1] == pytest.approx(np.pi / 4)
    assert yaw[2] == yaw[1]  # < 5 cm step: holds the previous yaw
    assert yaw[3] == pytest.approx(np.pi / 2)
    assert headings_from_traj(np.zeros((3, 2)))[0] == pytest.approx(np.pi / 2)  # standing: start yaw
    batch = headings_from_traj(np.stack([traj, traj]))
    assert batch.shape == (2, 4) and np.array_equal(batch[0], yaw)


@pytest.mark.parametrize("n", [1, 3, 5])
def test_circles_cover_the_box(n):
    length, width, yaw = 4.0, 2.0, 0.3
    c, r = circles(np.array([1.0, 2.0]), yaw, length, width, n)
    assert c.shape == (n, 2) and float(r) == pytest.approx(np.hypot(length / (2 * n), width / 2))
    # every point of the box lies in some circle
    u = np.linspace(-0.5, 0.5, 21)
    lv, wv = np.meshgrid(u * length, u * width)
    d = np.array([np.cos(yaw), np.sin(yaw)])
    nrm = np.array([-np.sin(yaw), np.cos(yaw)])
    pts = np.array([1.0, 2.0]) + lv.reshape(-1, 1) * d + wv.reshape(-1, 1) * nrm
    dist = np.linalg.norm(pts[:, None] - c[None], axis=-1).min(1)
    assert (dist <= r + 1e-9).all()


def test_ego_footprint_geometry():
    traj = np.array([[0.0, 0.0]])
    corners = footprint_corners(traj, np.array([np.pi / 2]))[0]
    v = ego_vehicle()
    assert v is NUSCENES_EGO
    assert corners[:, 1].max() == pytest.approx(v.front) and corners[:, 1].min() == pytest.approx(-v.rear)
    assert corners[:, 0].max() == pytest.approx(EGO_WIDTH / 2)
    assert v.front + v.rear == pytest.approx(EGO_LENGTH)
    pts = footprint_points(traj, np.array([np.pi / 2]))
    assert pts.shape == (1, 15, 2)
    ec, er = ego_circles(traj, np.array([np.pi / 2]), 3)
    assert ec.shape == (1, 3, 2) and np.allclose(er, v.circle_radius(3))  # radius has yaw's shape
    assert ec[0, :, 1].mean() == pytest.approx(v.centre_offset)  # circles centred on the box centre


def test_use_ego_vehicle_is_scoped():
    big = EgoVehicle(length=5.0, width=2.0, centre_offset=1.5, name="test", wheel_base=3.0)
    with use_ego_vehicle(big):
        assert ego_vehicle() is big
        assert big.front == pytest.approx(4.0) and big.rear == pytest.approx(1.0)
        assert kinematic(None, "wheel_base", 2.6) == 3.0
        assert kinematic(None, "turn_radius", 5.0) == 5.0  # vehicle leaves it None: nominal
        assert footprint_corners(np.zeros((1, 2)), np.array([np.pi / 2]))[0, :, 1].max() == pytest.approx(4.0)
    assert ego_vehicle() is NUSCENES_EGO
    assert kinematic(2.0, "wheel_base", 2.6) == 2.0
    assert kinematic(None, "wheel_base", 2.6) == 2.6


def test_is_vehicle_aware():
    assert is_vehicle_aware("lattice") and is_vehicle_aware("cv:astar+st")
    assert not is_vehicle_aware("uniad") and not is_vehicle_aware("refline+foo")


def _straight(speed, n=6):
    t = 0.5 * np.arange(1, n + 1)
    return np.stack([np.zeros(n), speed * t], -1)


def test_clearance_stopped_car():
    frame = make_frame(speed=10.0, boxes=[dict(xy=(0.0, STOPPED_CAR_Y))])
    cc = CollisionChecker(frame)
    far = cc.clearance(_straight(1.0))  # ends at y = 3 m
    assert far.shape == (6,) and (far > 10).all()
    drive_through = cc.clearance(_straight(10.0))  # passes y = 25 m at 2.5 s
    assert drive_through.min() < 0
    assert cc.occupancy_hits(_straight(10.0)).any() and not cc.occupancy_hits(_straight(1.0)).any()
    # batched trajectories give the same per-trajectory values
    both = cc.clearance(np.stack([_straight(1.0), _straight(10.0)]))
    assert both.shape == (2, 6) and np.allclose(both[0], far) and np.allclose(both[1], drive_through)


def test_clearance_is_box_gap_for_aligned_boxes():
    # agent box 10 m to the right of the ego box, same heading: gap = 10 - widths / 2 minus the cover bulge
    frame = make_frame(speed=0.0, boxes=[dict(xy=(10.0, 0.5), size=(EGO_LENGTH, EGO_WIDTH))])
    d = CollisionChecker(frame).clearance(np.zeros((1, 2)), t=np.array([0.0]), yaw=np.array([np.pi / 2]))[0]
    r = ego_vehicle().circle_radius(5)
    assert d == pytest.approx(10.0 - 2 * r)


def test_low_score_and_keep_filter():
    frame = make_frame(speed=0.0, boxes=[dict(xy=(0.0, 3.0), score=0.1), dict(xy=(0.0, 30.0))])
    assert len(CollisionChecker(frame).xy0) == 1
    assert len(CollisionChecker(frame, CollisionParams(score_thresh=0.0)).xy0) == 2
    assert len(CollisionChecker(frame, CollisionParams(score_thresh=0.0), keep=[True, False]).xy0) == 1


def test_wide_boxes_are_turned():
    frame = make_frame(speed=0.0, boxes=[dict(xy=(0.0, 10.0), size=(0.5, 2.0), yaw=0.0, label=5)])
    cc = CollisionChecker(frame)
    assert cc.size[0].tolist() == [2.0, 0.5] and cc.yaw0[0] == pytest.approx(np.pi / 2)
    assert cc.raw_size[0].tolist() == [0.5, 2.0]


def test_drivable_checks():
    frame = make_frame(speed=0.0)  # straight road |x| < 5.25 m
    cc = CollisionChecker(frame)
    on = np.array([[0.0, 5.0]])
    off = np.array([[12.0, 5.0]])
    yaw = np.array([np.pi / 2])
    assert cc.off_drivable(on, yaw)[0] == 0.0 and cc.off_drivable(off, yaw)[0] == 1.0
    d_on = cc.drivable_distance(on, yaw)[0]
    assert d_on == pytest.approx(5.25 - EGO_WIDTH / 2, abs=0.3)
    assert cc.drivable_distance(off, yaw)[0] < 0
