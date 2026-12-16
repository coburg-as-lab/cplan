# nuPlan example: closed-loop simulation

This example runs cplan planners in nuPlan's closed-loop simulation (Val14, Test14-hard / -random,
interPlan) through an adapter that implements nuPlan's `AbstractPlanner`. The planners see what
PDM-Closed sees: ground-truth tracks with constant-velocity forecasts, the HD map and the route.

| file | what |
|---|---|
| `cplan_nuplan/adapter.py` | `ClassicalNuPlanPlanner`: any cplan planner as a nuPlan planner |
| `cplan_nuplan/presets.py` | list, load and build the frozen presets |
| `cplan_nuplan/map_raster.py`, `frames.py`, `trajectory.py` | HD map rasters, frame transforms, 6 waypoints -> dense nuPlan states |
| `cplan_nuplan/oracle.py` | diagnostic oracle planners inside the adapter (never a benchmark entry) |
| `configs/planner/*.yaml` | Hydra planner configs: 16 frozen tuned presets `classical_*_final.yaml` and the annotated untuned base `classical_route_lattice.yaml` |
| `run_nuplan.py` | runs the devkit's `run_simulation.py` with these configs |
| `build_preset.py` | builds a preset as a nuPlan planner (no data, no simulation) |
| `tests/` | tests of this example (`integration/` needs the devkit and the maps) |

The path source `route` that follows the route centreline is part of the cplan package
(`cplan.route`); the adapter provides the centreline in `frame.extra["route_centerline"]`.

## Requirements

- [nuplan-devkit](https://github.com/motional/nuplan-devkit) v1.2 and its dataset (maps + the log
  splits you evaluate on), with nuPlan's environment variables `NUPLAN_DATA_ROOT`,
  `NUPLAN_MAPS_ROOT`, `NUPLAN_EXP_ROOT`, `NUPLAN_MAP_VERSION=nuplan-maps-v1.0`, and
  `NUPLAN_DEVKIT_ROOT` pointing to the devkit checkout (for its `run_simulation.py`).
- [tuPlan garage](https://github.com/autonomousvision/tuplan_garage) (PDM-Closed). The adapter uses
  its route and drivable-area utilities, so the route centreline is the same one PDM-Closed follows.
  Its Hydra configs also provide the `val14_split` and `test14-hard` scenario filters.
- One Python 3.9 environment with the devkit (an editable checkout), its requirements, tuPlan garage
  and cplan. With [uv](https://docs.astral.sh/uv/), from a working directory that contains (or will
  contain) the cplan checkout `cplan/`:

  ```bash
  uv venv --python 3.9 nuplan-venv && source nuplan-venv/bin/activate
  # nuplan-devkit v1.2: its requirements resolved as of its release (see below), then the devkit itself
  git clone https://github.com/motional/nuplan-devkit.git && git -C nuplan-devkit checkout nuplan-devkit-v1.2
  uv pip install --exclude-newer 2023-05-31 --prerelease if-necessary-or-explicit \
      -r nuplan-devkit/requirements_torch.txt -r nuplan-devkit/requirements.txt omegaconf==2.1.0rc1
  uv pip install --no-deps -e nuplan-devkit
  export NUPLAN_DEVKIT_ROOT=$PWD/nuplan-devkit
  # tuPlan garage and cplan without dependencies, plus numba (the only cplan dependency the devkit lacks)
  git clone https://github.com/autonomousvision/tuplan_garage.git && git -C tuplan_garage checkout b51d5d0
  uv pip install --no-deps -e tuplan_garage -e cplan
  uv pip install --exclude-newer 2023-05-31 numba==0.56.4
  cd cplan   # the commands below run from the cplan checkout
  ```

  This reproduces the environment the nuPlan reference runs were made with (numpy 1.23.4, scipy
  1.10.1, casadi 3.6.3, shapely 2.0.1, opencv-python 4.5.1.48, numba 0.56.4, hydra-core 1.1.0rc1,
  ray 2.4.0). Why each step:

    - The devkit's own guide (`pip install -r requirements_torch.txt` and `-r requirements.txt`)
      no longer works as written: pip 24.1 and later reject the metadata of omegaconf 2.1.0rc1, which
      hydra-core 1.1.0rc1 pins, so `requirements.txt` fails as a whole; and its many unpinned
      requirements now resolve to releases it was not written for (with `pip<24.1`, `run_simulation.py`
      fails at import because the newest tensorboard needs protobuf 6 while grpcio-tools 1.43 pins
      protobuf 3.20). `--exclude-newer` resolves them as of the v1.2 release; uv accepts the
      pre-release omegaconf only when it is named directly.
    - The devkit must be an editable checkout (or on `PYTHONPATH`): `run_simulation.py` loads its Hydra
      configs through `pkg://nuplan.planning.script.config...`, and a non-editable install of the devkit
      contains no yaml files (its setup.py only ships `*.json` package data).
    - tuPlan garage requires `nuplan-devkit==1.2.2`, but the v1.2 tag reports version 1.2.0, so no
      resolver can install it with its dependencies, and a non-editable install of it ships only its
      top-level package (`packages=["tuplan_garage"]`): install an editable clone with `--no-deps`.
    - cplan with `--no-deps`: the devkit requirements already contain numpy, scipy, casadi, shapely,
      OpenCV, hydra-core and omegaconf. Installing cplan with its dependencies adds
      opencv-python-headless next to the devkit's opencv-python; both write the same `cv2` package and
      the mix fails at import ("partially initialized module 'cv2'"). numba 0.56.4 supports the
      devkit's numpy 1.23.4.

  With this environment, the frozen presets reproduce the reference runs exactly (98 Val14
  scenarios, 3 presets, non-reactive and reactive: identical scores and ego trajectories).
- Optional: [interPlan](https://github.com/mh0797/interPlan) for the interPlan benchmarks.

`cplan_nuplan` is not installed with cplan: `run_nuplan.py` and `build_preset.py` put
`examples/nuplan` on the path themselves (`run_nuplan.py` also on the simulation's `PYTHONPATH`, so
Hydra can instantiate `_target_: cplan_nuplan.adapter.ClassicalNuPlanPlanner`). When you call nuPlan
or the module yourself, add `examples/nuplan` to `PYTHONPATH`.

## How the adapter works

`cplan_nuplan.adapter.ClassicalNuPlanPlanner` is a nuPlan `AbstractPlanner`. Every simulation step
it builds a `PerceptionFrame` from what PDM-Closed also sees (`PlannerInitialization` and
`PlannerInput`: map, route roadblocks, ego history, tracked objects, traffic lights; never the expert
or log future):

- frame: origin at the rear axle, x right, y forward; ego footprint = nuPlan's Chrysler Pacifica
  (`cplan.vehicle.use_ego_vehicle`);
- agents: ground-truth tracks within `agent_radius`, constant-velocity forecasts and occupancy
  (`cplan.predict`);
- maps: drivable area and lane masks rasterised from the HD map (`cplan_nuplan/map_raster.py`) on
  the grids of `cplan.interface`;
- route: PDM-Closed's centreline (`frame.extra["route_centerline"]`) and the command derived from it;
- speed limit of the route lane (`frame.extra["speed_limit"]`), red lights as virtual stopped boxes
  at the stop line.

`uniad_plan` / `uniad_pre_optim` are NaN (there is no perception model with its own plan). The 6
output waypoints become a dense 0.1 s trajectory of rear-axle states up to `horizon` (8 s) that
nuPlan's two-stage controller (LQR + kinematic bicycle) tracks. Options and defaults are documented
in the constructor of `ClassicalNuPlanPlanner`; the configuration page of the documentation explains
the ones the presets set.

## Presets

Each yaml in `configs/planner/` is a Hydra planner config with one top-level key (the file stem):

```yaml
classical_route_lattice_final:            # = the Hydra config name (planner=classical_route_lattice_final)
  _target_: cplan_nuplan.adapter.ClassicalNuPlanPlanner
  _convert_: all
  planner_name: route+lattice             # any name cplan.planners.get_planner accepts
  planner_params:                         # nested groups become "<group>.<param>"
    goal_mode: own
    src: {blend_mode: pose5, blend_dist: 13.4, blend_time: 1.44}
    traj: {v_des_mode: speed_limit, a_max: 2.0, ...}
  native_dense: true                      # everything else: adapter options
  time_advance: 0.2
  ...
```

From Python:

```python
import sys

sys.path.insert(0, "examples/nuplan")  # or PYTHONPATH=examples/nuplan
from cplan_nuplan.presets import build_planner, list_presets, load_preset

print(list_presets())  # classical_*_final, ...
cfg = load_preset("classical_route_lattice_final")  # the yaml as a dict
planner = build_planner("classical_route_lattice_final", {"time_advance": 0.3})  # a nuPlan AbstractPlanner
```

The preset directory is `$CPLAN_NUPLAN_CONFIGS/planner` if that variable is set, else
`examples/nuplan/configs/planner`.

How the `_final` presets were made: the parameters of an untuned base config were tuned with the
official nuPlan closed-loop score (non-reactive agents) on 84 scenarios from nuPlan **train** logs,
the top configurations were re-run on a disjoint set of 77 train-log scenarios, and the best of those
was frozen. Each file's header records the selection and both scores next to the untuned defaults.
No benchmark split was used for tuning.

## Running

```bash
python examples/nuplan/run_nuplan.py classical_route_lattice_final --scenario-filter val14_split
python examples/nuplan/run_nuplan.py classical_optim_final --challenge closed_loop_reactive_agents \
    --scenario-filter test14-hard --scenario-builder nuplan_challenge
python examples/nuplan/run_nuplan.py classical_route_lattice_final --dry-run      # only print the command
python examples/nuplan/run_nuplan.py classical_route_lattice_final -- worker=sequential \
    ++planner.classical_route_lattice_final.time_advance=0.0                      # extra Hydra overrides after --
```

- Options: `--challenge` (default `closed_loop_nonreactive_agents`), `--scenario-filter` (default
  `val14_split`), `--scenario-builder` (`nuplan`, `nuplan_challenge` for the Test14 splits on the test
  logs), `--experiment`, `--devkit` (else `NUPLAN_DEVKIT_ROOT`), `--configs`, `--searchpath`.
- `--controller perfect` replaces nuPlan's LQR controller by perfect tracking (a diagnostic; the
  official numbers use the default controller) and sets `yaw_rate_from_steering`, because perfect
  tracking reports zero angular velocity.
- interPlan: use interPlan's own `run_simulation.py`, `scenario_builder=interplan`, its
  `default_interplan_benchmark` simulation, and interPlan's config packages on the search path (pass
  them with `--searchpath`, or call its runner directly with the same overrides and
  `examples/nuplan` on `PYTHONPATH`).
- Do not set `job_name`: nuPlan's aggregator only picks up metric files whose path contains the
  challenge name.
- The planners are CPU-only. Limit BLAS / OpenMP threads per worker
  (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`); `optim` solves several NLPs per step
  and is the slowest planner (a few hundred ms per plan).

Scores are written by nuPlan's aggregator to
`$NUPLAN_EXP_ROOT/exp/<experiment_name>/<challenge>/<date>/aggregator_metric/*.parquet`.

## Tests

`pytest examples/nuplan/tests` (from the repository root) runs the devkit-free tests anywhere; the
tests marked `nuplan` (`tests/integration/`: Hydra instantiation of every preset and one planning
step on the real Las Vegas map) need the devkit, tuPlan garage and `NUPLAN_MAPS_ROOT`, and are
skipped without the devkit.
