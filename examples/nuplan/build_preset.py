#!/usr/bin/env python
"""nuPlan: build a frozen planner preset as a nuPlan planner.

The 16 presets configs/planner/classical_*_final.yaml instantiate cplan_nuplan.adapter.ClassicalNuPlanPlanner, a
nuPlan AbstractPlanner. In nuPlan, run them with run_nuplan.py (official run_simulation.py, e.g. --scenario-filter
val14_split). From Python, build the planner from the yaml (hydra instantiate) and call initialize() /
compute_planner_trajectory(); extra options are adapter keyword arguments or planner_params overrides:

    python examples/nuplan/build_preset.py classical_route_lattice_final
    python examples/nuplan/build_preset.py classical_hybrid_astar_optim_final --override '{"native_dense": true}'

Needs nuplan-devkit and tuplan_garage (examples/nuplan/README.md); builds the planner only (no data, no
simulation). Set CPLAN_NUPLAN_CONFIGS to use presets outside this example.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # cplan_nuplan, and cplan when it is not installed

from cplan_nuplan.presets import build_planner, final_preset_names, load_preset  # noqa: E402


def main() -> None:
    """Load the chosen preset, print its adapter options and build the planner."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "preset",
        nargs="?",
        default="classical_route_lattice_final",
        choices=final_preset_names(),
        help="frozen preset name (default: %(default)s)",
    )
    ap.add_argument(
        "--override", default=None, help="JSON merged into the preset, e.g. adapter options or planner_params"
    )
    args = ap.parse_args()

    cfg = load_preset(args.preset)
    print(
        f"{args.preset}: planner_name {cfg['planner_name']}, adapter options "
        f"{sorted(k for k in cfg if k not in ('_target_', '_convert_', 'planner_name', 'planner_params'))}"
    )
    planner = build_planner(args.preset, json.loads(args.override) if args.override else None)
    print(f"built {planner.name()} ({type(planner).__name__}); observation type {planner.observation_type().__name__}")


if __name__ == "__main__":
    main()
