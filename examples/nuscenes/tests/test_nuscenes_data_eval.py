"""cplan_nuscenes.data (dump loading) and cplan_nuscenes.eval (UniAD metric) on synthetic data."""

import numpy as np
import pytest

from cplan.interface import FrameGT, PerceptionFrame
from cplan_nuscenes.data import (
    FRAME_KEYS,
    GT_KEYS,
    frame_from_arrays,
    iter_frames,
    load_scene,
    save_synthetic_scene,
    scene_files,
    scene_path,
    synthetic_frame_arrays,
)


@pytest.fixture
def dump_root(tmp_path):
    for name in ("scene-0001", "scene-0002"):
        save_synthetic_scene(tmp_path / "val" / f"{name}.npz", scene=name, n_frames=3)
    (tmp_path / "val" / "scene-0003.tmp.npz").write_bytes(b"")  # leftover of an interrupted dump: ignored
    return tmp_path


def test_scene_files_and_paths(dump_root):
    files = scene_files("val", dump_root)
    assert [f.stem for f in files] == ["scene-0001", "scene-0002"]
    assert scene_path("val", "scene-0002", dump_root) == files[1]


def test_scene_path_uses_env(dump_root, monkeypatch):
    monkeypatch.setenv("CPLAN_DUMP_DIR", str(dump_root))
    assert scene_path("val", "scene-0001") == dump_root.resolve() / "val" / "scene-0001.npz"


def test_load_scene_conversion(dump_root):
    frames = load_scene(scene_path("val", "scene-0001", dump_root))
    assert len(frames) == 3
    arr = synthetic_frame_arrays(1)
    frame, gt = frames[1]
    assert isinstance(frame, PerceptionFrame) and isinstance(gt, FrameGT)
    assert frame.scene == "scene-0001" and frame.index == 1 and frame.token == "synthetic_001"
    assert frame.ego_speed == 5.0 and frame.command == 2
    n = len(arr["boxes"])
    np.testing.assert_array_equal(frame.agents.xy, arr["boxes"][:, :2].astype(np.float64))
    np.testing.assert_array_equal(
        frame.agents.forecasts, (arr["forecasts"][:n, :, :, :2] + arr["boxes"][:, None, None, :2]).astype(np.float64)
    )
    np.testing.assert_allclose(frame.agents.mode_probs.sum(1), 1.0)
    assert frame.agents.forecasts.dtype == np.float64 and frame.agents.labels.dtype == int
    assert gt.occ.shape == (6, 200, 200) and gt.mask.all()
    assert frame.extra["first_frame"] is False and frames[0][0].extra["first_frame"] is True


def test_frame_from_arrays_without_files():
    """A client that has one frame's arrays in memory gets the same frame as load_scene (only FRAME_KEYS needed)."""
    arr = synthetic_frame_arrays(2, n_agents=3)
    assert set(FRAME_KEYS) | set(GT_KEYS) | {"token"} <= set(arr)
    planner_input = {k: arr[k] for k in FRAME_KEYS}
    frame = frame_from_arrays(planner_input.__getitem__, "s", index=2, token="s/2", first_frame=True)
    assert frame.token == "s/2" and frame.index == 2 and frame.extra["first_frame"] is True
    assert frame.agents.forecasts.shape == (3, 6, 12, 2) and frame.extra["ego_forecast"].shape == (6, 12, 2)
    assert frame_from_arrays(planner_input.__getitem__, "s", index=0, token="t").extra["first_frame"] is True


def test_iter_frames(dump_root):
    assert len(list(iter_frames("val", dump_dir=dump_root))) == 6
    assert len(list(iter_frames("val", ["scene-0002"], dump_dir=dump_root))) == 3


def test_uniad_metric_toy_plans():
    pytest.importorskip("skimage")
    from cplan_nuscenes.eval import UniADMetric, format_metrics

    gt = np.stack([np.zeros(6), 2.5 * np.arange(1, 7)], 1)
    occ = np.zeros((6, 200, 200), bool)
    m = UniADMetric()
    m.update(gt, gt, np.ones(6), occ)  # perfect plan
    r = m.compute()
    assert r["frames"] == 1 and r["L2"] == [0.0, 0.0, 0.0] and r["obj_box_col"] == [0.0, 0.0, 0.0]

    m = UniADMetric()
    plan = gt + np.array([1.0, 0.0])  # 1 m to the side at every step
    # Obstacle inside the plan's 3 s box but outside the GT's (cell = int((coordinate - BX) / DX), BX = -49.75,
    # DX = 0.5; row = y, col = x): y 14.25 ... 16.25 m, x 1.25 ... 2.25 m. The GT box (|x| <= 0.925 m) reaches
    # col 101 only, so the step is not skipped as a GT collision.
    occ[5, 128:132, 102:104] = True
    m.update(plan, gt, np.ones(6), occ)
    m.update(gt, gt, np.ones(6), np.zeros((6, 200, 200), bool))
    r = m.compute()
    np.testing.assert_allclose(r["L2"], [0.5, 0.5, 0.5])  # divided by all frames
    assert r["obj_box_col"][2] == 50.0 and r["obj_box_col"][0] == 0.0
    assert "UniAD L2" in format_metrics(r)


def test_uniad_metric_masked_steps():
    pytest.importorskip("skimage")
    from cplan_nuscenes.eval import UniADMetric

    gt = np.stack([np.zeros(6), 2.5 * np.arange(1, 7)], 1)
    m = UniADMetric()
    mask = np.array([1, 1, 1, 1, 0, 0])
    m.update(gt + 1.0, gt, mask, np.zeros((6, 200, 200), bool))
    r = m.compute()
    assert r["L2"][2] == 0.0 and r["L2"][0] == pytest.approx(np.sqrt(2))
    assert np.isnan(r["L2_stp3_avg"])  # no frame with a full GT mask
