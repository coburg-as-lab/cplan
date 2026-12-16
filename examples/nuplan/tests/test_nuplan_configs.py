"""The nuPlan example's planner yamls load; the frozen presets have the expected names, targets and parameters."""

import subprocess
import sys
from pathlib import Path

import pytest

from cplan_nuplan import presets

EXAMPLE_DIR = Path(presets.__file__).resolve().parents[1]
TARGET = "cplan_nuplan.adapter.ClassicalNuPlanPlanner"


def test_preset_dir_and_names():
    assert presets.preset_dir() == EXAMPLE_DIR / "configs" / "planner"
    names = presets.final_preset_names()
    assert len(names) == 16 and len(set(names)) == 16
    available = set(presets.list_presets())
    assert set(names) <= available
    assert available - set(names) == {"classical_route_lattice"}  # the annotated untuned example


@pytest.mark.parametrize("name", presets.final_preset_names() + ["classical_route_lattice"])
def test_planner_yaml_loads(name):
    cfg = presets.load_preset(name)
    assert cfg["_target_"] == TARGET
    assert cfg["_convert_"] == "all"
    src_traj = cfg["planner_name"].split("+")
    if name == "classical_optim_final":
        assert src_traj == ["route", "optim"]
    else:
        assert "_".join(src_traj) == name[len("classical_") :].replace("_final", "")
    assert isinstance(cfg["planner_params"], dict)


@pytest.mark.parametrize("name", presets.final_preset_names())
def test_final_yaml_loaders_agree(name):
    """PyYAML and OmegaConf (what hydra uses) read the same values (no YAML 1.1 float pitfalls)."""
    yaml = pytest.importorskip("yaml")
    omegaconf = pytest.importorskip("omegaconf")
    path = presets.preset_path(name)
    a = yaml.safe_load(path.read_text())
    b = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.load(path))
    assert a == b


def test_preset_override_merge():
    cfg = presets._deep_update(
        presets.load_preset("classical_route_lattice_final"),
        {"native_dense": False, "planner_params": {"traj": {"k_d": 1.0}}},
    )
    assert cfg["native_dense"] is False and cfg["planner_params"]["traj"]["k_d"] == 1.0
    assert cfg["planner_params"]["traj"]["a_max"] == 2.0  # untouched siblings stay


def test_preset_env_override(tmp_path, monkeypatch):
    (tmp_path / "planner").mkdir()
    monkeypatch.setenv("CPLAN_NUPLAN_CONFIGS", str(tmp_path))
    assert presets.preset_dir() == tmp_path / "planner"
    with pytest.raises(FileNotFoundError):
        presets.preset_path("classical_route_lattice_final")


@pytest.mark.parametrize("script", ["run_nuplan.py", "build_preset.py"])
def test_example_scripts_help(script):
    out = subprocess.run(
        [sys.executable, str(EXAMPLE_DIR / script), "--help"], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert "usage" in out.stdout


def test_run_nuplan_dry_run(tmp_path):
    out = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "run_nuplan.py"),
            "classical_route_lattice_final",
            "--devkit",
            str(tmp_path),
            "--dry-run",
            "worker=sequential",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "planner=classical_route_lattice_final" in out.stdout and "worker=sequential" in out.stdout
    assert f"file://{EXAMPLE_DIR / 'configs'}" in out.stdout
