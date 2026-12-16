"""The nuScenes example's scripts and presets (no nuScenes data: synthetic dumps)."""

import json
import subprocess
import sys

import pytest

from cplan_nuscenes.paths import EXAMPLE_DIR


def _run(*args, timeout=600):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=timeout)


def _runs():
    return json.loads((EXAMPLE_DIR / "nuscenes_presets.json").read_text())["runs"]


def test_nuscenes_presets():
    runs = _runs()
    tags = [r["tag"] for r in runs]
    assert len(runs) == 90 and len(set(tags)) == 90
    assert sum(r["main"] for r in runs) == 16
    kinds = {r["kind"] for r in runs}
    assert kinds == {"lambda1", "lambda4", "default", "cv_ablation"}
    for r in runs:
        assert r["planner"].startswith("cv:") == (r["kind"] == "cv_ablation")
    by_tag = {r["tag"]: r for r in runs}
    for r in runs:  # every cv ablation repeats a main-table entry with identical params
        if r["kind"] == "cv_ablation":
            twin = by_tag[r["tag"].replace("final_cv_", "final_")]
            assert twin["params"] == r["params"] and "cv:" + twin["planner"] == r["planner"]


@pytest.mark.slow
@pytest.mark.parametrize("entry", _runs(), ids=lambda e: e["tag"])
def test_json_presets_build(entry):
    """Every preset names an existing planner and only known params (optim presets build an NLP: needs casadi)."""
    if "optim" in entry["planner"]:
        pytest.importorskip("casadi")
    from cplan.planners import get_planner

    planner = get_planner(entry["planner"], **entry["params"])
    assert hasattr(planner, "plan")


@pytest.mark.parametrize("script", ["run_planner.py", "open_loop.py"])
def test_scripts_help(script):
    out = _run(EXAMPLE_DIR / script, "--help", timeout=120)
    assert out.returncode == 0, out.stderr
    assert "usage" in out.stdout


def test_open_loop_synthetic():
    pytest.importorskip("skimage")
    out = _run(EXAMPLE_DIR / "open_loop.py", "--synthetic", "--preset", "final_refline_dwa_lambda1")
    assert out.returncode == 0, out.stderr
    assert "UniAD L2" in out.stdout


def test_run_planner_synthetic(tmp_path):
    """End to end on a synthetic dump: CLI -> plans + metrics on disk (needs scikit-image for the metric)."""
    pytest.importorskip("skimage")
    from cplan_nuscenes.data import save_synthetic_scene

    save_synthetic_scene(tmp_path / "dumps" / "val" / "scene-0001.npz", scene="scene-0001")
    out = _run(
        EXAMPLE_DIR / "run_planner.py",
        "constant_velocity",
        "--dump-dir",
        tmp_path / "dumps",
        "--results-dir",
        tmp_path / "res",
        "--tag",
        "t",
        "--quiet",
        timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "res" / "constant_velocity" / "val" / "t.json").is_file()


def test_open_loop_bad_arguments(tmp_path):
    """An unknown preset or a missing dump gives a usage error, not a traceback."""
    out = _run(EXAMPLE_DIR / "open_loop.py", "--synthetic", "--preset", "no_such_tag", timeout=120)
    assert out.returncode == 2 and "unknown preset 'no_such_tag'" in out.stderr
    assert "Traceback" not in out.stderr
    out = _run(EXAMPLE_DIR / "open_loop.py", "--dump-dir", tmp_path, "--scenes", "scene-0001", timeout=120)
    assert out.returncode == 2 and "no perception dump" in out.stderr
    assert "Traceback" not in out.stderr
