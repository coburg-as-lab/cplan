# Contributing

Bug reports, fixes and new planners are welcome. Please open an issue first for larger changes.

## Setup

```bash
pip install -e ".[dev]"
pre-commit install        # ruff on every commit
```

## Checks

```bash
ruff check .
ruff format --check .     # CI pins ruff 0.17.7
pytest -q                 # tests marked `nuplan` are skipped without nuplan-devkit
```

CI runs `ruff check .`, `ruff format --check .` (also on Python code blocks in Markdown) and
`pytest -m "not nuplan and not slow"` on Python 3.9, 3.10 and 3.11 with the core dependencies plus the
`nuscenes` extra. Core tests live in `tests/` (planners in `tests/unit/core`); the examples' tests in
`examples/nuscenes/tests` and `examples/nuplan/tests` (pytest finds all three and puts the example
packages on the path, see `pyproject.toml`). Tests that need the nuPlan stack carry the `nuplan`
marker (everything in `examples/nuplan/tests/integration/` gets it automatically; it needs
nuplan-devkit, tuPlan garage and the nuPlan maps, `NUPLAN_MAPS_ROOT`) or use `pytest.importorskip`,
and must skip cleanly when it is missing; tests that take more than a few seconds are marked `slow`.
`tests/conftest.py` provides `make_frame`, a synthetic straight-road `PerceptionFrame` for planner tests.

## Conventions

- **One frame**: x right, y forward, metres, yaw from +x, 0.5 s waypoints (`cplan/interface.py`). Do
  not mirror axes in planners; adapters convert into this frame.
- **Core vs examples**: `cplan/` holds no benchmark-specific code and never imports from `examples/`.
- **Parameters**: every tunable number goes into the planner's `Params` dataclass with a physically
  sensible default. New behaviour that changes existing results goes behind an option whose default
  keeps the previous behaviour, so frozen presets keep reproducing their numbers.
- **Failures**: planners return a flagged fallback plan (`info["fallback"]`) instead of raising;
  raise `cplan.planners.base.ConfigurationError` only for misconfiguration.
- **Ego vehicle**: read footprint and kinematics from `cplan.vehicle.ego_vehicle()`, never from
  hard-coded nuScenes constants, so the planner works in every adapter.
- **Evaluation hygiene**: tune on training data only; validation and benchmark splits are for frozen
  configurations. Frozen presets (`examples/nuplan/configs/planner/*_final.yaml`, the entries of
  `examples/nuscenes/nuscenes_presets.json`) are not edited; add new ones instead.
- Line length 120, imports sorted (ruff `I`).

## Documentation

```bash
pip install -e ".[docs]"
mkdocs serve              # live preview; CI runs `mkdocs build --strict`
```

The user guide is in `docs/`; the API reference is generated from the docstrings by mkdocstrings.
Docstrings follow the Google style (enforced by ruff `D`) and are rendered as **Markdown**:

- put code, identifiers and anything with angle brackets in backticks (`` `"<source>+<traj>"` ``);
  bare `<name>` is swallowed as an HTML tag;
- use fenced code blocks (```` ```python ````) for examples, not reStructuredText `::` blocks;
- refer to other objects with backticks or mkdocstrings cross-references (`` [Composite][cplan.compose.Composite] ``),
  not Sphinx roles such as `:class:`.

## Adding a planner

1. Implement a `Planner` (stand-alone, `plan(frame) -> PlanOutput`), a `PathSource`
   (`plan_path(frame, goal) -> PathResult`) or a `TrajPlanner` (`plan_traj(frame, ref) -> PlanOutput`)
   with its own `Params` dataclass.
2. Register it in `cplan.planners.REGISTRY` or `cplan.compose.PATH_SOURCES` / `TRAJ_PLANNERS`
   (`"module:Class"`, imported lazily).
3. If it reads the ego footprint from `ego_vehicle()`, add it to `cplan.vehicle.VEHICLE_AWARE` so the
   nuPlan example's adapter accepts it.
4. Add a test on `make_frame` and document the idea and key parameters in `docs/planners.md`.

## Commits and pull requests

Small, focused commits with a message that says what changed and why. Add an entry to
`CHANGELOG.md` under "Unreleased" for user-visible changes.
