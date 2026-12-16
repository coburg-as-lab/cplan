"""cplan_nuscenes.paths: argument > environment > user config > cwd defaults."""

from pathlib import Path

import pytest

from cplan_nuscenes import paths


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for v in ("CPLAN_DUMP_DIR", "CPLAN_RESULTS_DIR", "CPLAN_PATHS_CONFIG"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no ~/.config/cplan/paths.yaml
    monkeypatch.chdir(tmp_path)


def test_defaults_relative_to_cwd(tmp_path):
    assert paths.dump_dir() == (tmp_path / "dumps").resolve()
    assert paths.results_dir() == (tmp_path / "results").resolve()


def test_env_overrides_config_and_argument_overrides_env(tmp_path, monkeypatch):
    cfg = tmp_path / "p.yaml"
    cfg.write_text("dump_dir: from_cfg   # comment\nresults_dir: /abs/results\nunknown_key: ignored\n")
    monkeypatch.setenv("CPLAN_PATHS_CONFIG", str(cfg))
    assert paths.dump_dir() == (tmp_path / "from_cfg").resolve()  # relative to the config file
    assert paths.results_dir() == Path("/abs/results")
    monkeypatch.setenv("CPLAN_DUMP_DIR", str(tmp_path / "env_dumps"))
    assert paths.dump_dir() == (tmp_path / "env_dumps").resolve()
    assert paths.dump_dir("arg") == (tmp_path / "arg").resolve()


def test_user_config_in_home(tmp_path):
    cfg = tmp_path / "home" / ".config" / "cplan" / "paths.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("results_dir: out\n")
    assert paths.results_dir() == (cfg.parent / "out").resolve()


def test_missing_config_file_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CPLAN_PATHS_CONFIG", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        paths.dump_dir()


def test_example_config_parses():
    cfg = paths.load_config(paths.EXAMPLE_DIR / "paths.example.yaml")
    assert set(cfg) == {"dump_dir", "results_dir"}


def test_import_survives_broken_config(tmp_path):
    """A CPLAN_PATHS_CONFIG naming no file must not break `import cplan_nuscenes.data` (the scripts' --dump-dir
    would then be unusable); the constants raise only when read."""
    import os
    import subprocess
    import sys

    code = (
        "import cplan_nuscenes.data, cplan_nuscenes.paths as p\n"
        "print(p.dump_dir('explicit').name)\n"
        "try:\n    p.DUMP_DIR\nexcept FileNotFoundError:\n    print('raised')\n"
    )
    env = dict(
        os.environ,
        CPLAN_PATHS_CONFIG=str(tmp_path / "nope.yaml"),
        PYTHONPATH=os.pathsep.join([str(paths.EXAMPLE_DIR), str(paths.EXAMPLE_DIR.parents[1])]),
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["explicit", "raised"]


def test_lazy_constants_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("CPLAN_RESULTS_DIR", str(tmp_path / "r"))
    saved = vars(paths).pop("RESULTS_DIR", None)  # a value cached by an earlier access
    try:
        assert (tmp_path / "r").resolve() == paths.RESULTS_DIR
        assert "RESULTS_DIR" in vars(paths)  # cached after the first access
    finally:
        vars(paths).pop("RESULTS_DIR", None)
        if saved is not None:
            vars(paths)["RESULTS_DIR"] = saved
    with pytest.raises(AttributeError):
        paths.NO_SUCH_CONSTANT  # noqa: B018
