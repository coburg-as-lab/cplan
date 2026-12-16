"""cplan.refline (reference line, Frenet frame), cplan.speed and cplan.predict utilities."""

import numpy as np
import pytest
from core_frames import STOPPED_CAR_Y, make_frame

from cplan.collision import CollisionChecker
from cplan.predict import cv_frame, rasterise_boxes
from cplan.refline import LEFT, STRAIGHT, Frenet, RefLineParams, reference_line, yaw_rate_line
from cplan.speed import (
    SpeedParams,
    arclength,
    curvature,
    extend_path,
    plan_along_path,
    resample,
    speed_profile,
    time_parametrize,
)


def _arc(radius, length, step=0.25, left=True):
    th = np.arange(0.0, length + 1e-9, step) / radius
    sgn = -1.0 if left else 1.0
    return np.stack([sgn * radius * (1 - np.cos(th)), radius * np.sin(th)], -1)


# ----------------------------------------------------------------------------- Frenet


def test_frenet_straight_round_trip():
    F = Frenet(np.array([[0.0, 0.0], [0.0, 50.0]]))
    assert F.length == pytest.approx(50.0)
    s, d = F.to_sd(np.array([[1.0, 10.0], [-2.0, 20.0]]))
    assert s == pytest.approx([10.0, 20.0]) and d == pytest.approx([-1.0, 2.0])  # d > 0 = left = -x
    xy = F.to_xy(s, d)
    assert xy == pytest.approx(np.array([[1.0, 10.0], [-2.0, 20.0]]))
    assert F.heading(5.0) == pytest.approx(np.pi / 2)
    assert F.to_sd(np.array([0.0, -3.0]))[0] == pytest.approx(-3.0)  # behind the start: back extension


def test_frenet_curvature_of_arc():
    F = Frenet(_arc(20.0, 40.0, left=True))
    assert F.curvature(np.array([5.0, 20.0, 30.0])) == pytest.approx([0.05] * 3, rel=0.05)
    F = Frenet(_arc(20.0, 40.0, left=False))
    assert F.curvature(20.0) == pytest.approx(-0.05, rel=0.05)


def test_frenet_degenerate_input():
    F = Frenet(np.zeros((1, 2)))  # falls back to a unit line straight ahead
    assert F.heading(0.0) == pytest.approx(np.pi / 2)


# ----------------------------------------------------------------------------- reference line


def test_reference_line_straight_road():
    line, info = reference_line(make_frame(speed=8.0), STRAIGHT)
    assert info["method"] == "mask"
    assert np.allclose(line[0], 0.0)
    s = arclength(line)
    assert s[-1] >= RefLineParams().total_length - 1e-6
    assert np.abs(line[s < 40, 0]).max() < 0.5  # stays on the lane centre


def test_reference_line_follows_left_curve():
    frame = make_frame(speed=7.0, road="curve_left", command=LEFT, yaw_rate=7.0 / 30.0)
    line, info = reference_line(frame)
    assert info["method"] == "mask"
    p = line[np.searchsorted(arclength(line), 20.0)]
    assert p[0] < -3.0  # bends to the left (-x)


def test_reference_line_fallback_without_road():
    frame = make_frame(speed=5.0)
    frame.drivable[:] = False
    line, info = reference_line(frame)
    assert info["method"] == "fallback"
    assert np.allclose(line, yaw_rate_line(frame))


def test_yaw_rate_line_turns_with_yaw_rate():
    left = yaw_rate_line(make_frame(speed=5.0, yaw_rate=0.25))
    right = yaw_rate_line(make_frame(speed=5.0, yaw_rate=-0.25))
    assert left[20, 0] < 0 < right[20, 0]
    assert np.allclose(left[:, 0], -right[:, 0])


# ----------------------------------------------------------------------------- speed


def test_arclength_resample_extend():
    path = np.array([[0.0, 0.0], [0.0, 3.0], [4.0, 3.0]])
    assert arclength(path).tolist() == [0.0, 3.0, 7.0]
    pts, s = resample(path, 0.5)
    assert s[-1] == pytest.approx(7.0) and np.allclose(np.diff(s), 0.5)
    ext = extend_path(path, 20.0)
    assert arclength(ext)[-1] == pytest.approx(20.0)
    assert np.allclose(ext[-1], [17.0, 3.0])  # straight along the last direction
    assert len(extend_path(path, 5.0)) == 3  # long enough: unchanged


def test_curvature_of_circle():
    pts, _ = resample(_arc(10.0, 20.0), 0.25)
    assert curvature(pts)[5:-5] == pytest.approx(0.1, rel=0.02)


def test_speed_profile_limits():
    p = SpeedParams()
    s = np.arange(0.0, 100.0, 0.25)
    v = speed_profile(s, np.zeros_like(s), 0.0, p, v_cap=10.0)
    assert v[0] == 0.0 and v.max() == pytest.approx(10.0)
    assert np.all(np.diff(v**2) <= 2 * p.a_max * 0.25 + 1e-9)  # acceleration bound
    v = speed_profile(s, np.zeros_like(s), 10.0, p, stop_s=40.0, brake=p.b_max)
    assert np.all(v[s >= 40.0] < 1e-6)
    v = speed_profile(s, np.full_like(s, 0.1), 10.0, p, v_cap=10.0)  # curve limit sqrt(2 / 0.1)
    assert v[-1] == pytest.approx(np.sqrt(20.0))


def test_time_parametrize_constant_speed():
    pts, s = resample(np.array([[0.0, 0.0], [0.0, 100.0]]), 0.25)
    xy = time_parametrize(pts, s, np.full(len(s), 4.0), [0.5, 1.0, 3.0])
    assert xy[:, 1] == pytest.approx([2.0, 4.0, 12.0])


def test_plan_along_path_free_and_blocked():
    path = np.array([[0.0, 0.0], [0.0, 100.0]])
    traj, info = plan_along_path(path, 8.0)
    assert traj.shape == (6, 2) and info["mode"] == "cap"
    assert traj[:, 1] == pytest.approx(8.0 * 0.5 * np.arange(1, 7))
    frame = make_frame(speed=10.0, boxes=[dict(xy=(0.0, STOPPED_CAR_Y))])
    cc = CollisionChecker(frame)
    traj, info = plan_along_path(path, 10.0, cc)
    assert info["mode"] in ("cap", "stop")
    assert (cc.clearance(traj) > SpeedParams().min_clearance).all()


# ----------------------------------------------------------------------------- constant-velocity prediction


def test_rasterise_boxes():
    img = rasterise_boxes(np.array([[0.0, 10.0]]), np.array([np.pi / 2]), np.array([[4.0, 2.0]]))
    assert img.shape == (200, 200) and 20 <= img.sum() <= 50  # 4 m x 2 m on 0.5 m cells = 32
    assert not rasterise_boxes(np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2))).any()


def test_cv_frame():
    frame = make_frame(speed=8.0, boxes=[dict(xy=(4.0, 15.0), vel=(0.0, 8.0))])
    cv = cv_frame(frame)
    assert cv.agents.forecasts.shape == (1, 1, 12, 2)
    assert cv.agents.forecasts[0, 0, -1] == pytest.approx([4.0, 15.0 + 8.0 * 6.0])
    assert cv.extra["prediction"] == "constant_velocity" and "prediction" not in frame.extra
    assert np.array_equal(cv.occupancy[0], frame.occupancy[0])
    assert cv.occupancy.shape == frame.occupancy.shape
