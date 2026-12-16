#!/usr/bin/env python
r"""Run nuPlan closed-loop simulation with a cplan planner preset (examples/nuplan/configs/planner/*.yaml).

Benchmark: nuPlan closed loop. Extra hydra overrides go after `--`.

Builds and runs the devkit's run_simulation.py command with this example's planner configs on
hydra.searchpath (and tuplan_garage's configs, which provide e.g. the val14_split scenario filter):

    python examples/nuplan/run_nuplan.py classical_route_lattice_final --scenario-filter val14_split
    python examples/nuplan/run_nuplan.py classical_optim_final --challenge closed_loop_reactive_agents \
        --scenario-filter test14-hard --scenario-builder nuplan_challenge --dry-run
    python examples/nuplan/run_nuplan.py classical_route_lattice_final -- worker=sequential \
        ++planner.classical_route_lattice_final.time_advance=0.0

Needs nuplan-devkit and tuplan_garage installed and nuPlan's environment variables (NUPLAN_DATA_ROOT,
NUPLAN_MAPS_ROOT, NUPLAN_EXP_ROOT); the devkit checkout is --devkit or NUPLAN_DEVKIT_ROOT. Do not set
job_name: nuPlan's scorer only reads metric files whose path contains the challenge name. The simulation
runs with examples/nuplan (the cplan_nuplan package) and the repository root prepended to PYTHONPATH.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent  # examples/nuplan: cplan_nuplan and configs/
REPO = HERE.parents[1]  # repository root: cplan (when it is not installed)
SEARCHPATH_PKGS = (
    "pkg://tuplan_garage.planning.script.config.common",
    "pkg://tuplan_garage.planning.script.config.simulation",
    "pkg://nuplan.planning.script.config.common",
    "pkg://nuplan.planning.script.experiments",
)


def build_command(args: argparse.Namespace) -> list[str]:
    """Build the run_simulation.py command line for the parsed arguments.

    Args:
        args: Parsed arguments of `main`.

    Returns:
        The command as an argument list (current Python interpreter first).

    Raises:
        SystemExit: If no devkit checkout is given or the planner config does not exist.
    """
    devkit = args.devkit or os.environ.get("NUPLAN_DEVKIT_ROOT")
    if not devkit:
        raise SystemExit("set NUPLAN_DEVKIT_ROOT or pass --devkit (nuplan-devkit checkout)")
    runner = Path(devkit).expanduser() / "nuplan" / "planning" / "script" / "run_simulation.py"
    configs = Path(args.configs).expanduser().resolve() if args.configs else HERE / "configs"
    if not (configs / "planner" / f"{args.planner}.yaml").is_file():
        raise SystemExit(f"no planner config {args.planner}.yaml in {configs / 'planner'}")
    searchpath = ", ".join([f"file://{configs}", *args.searchpath, *SEARCHPATH_PKGS])
    cmd = [
        sys.executable,
        str(runner),
        f"experiment_name={args.experiment or 'cplan_' + args.planner}",
        f"+simulation={args.challenge}",
        f"planner={args.planner}",
        f"scenario_filter={args.scenario_filter}",
        f"scenario_builder={args.scenario_builder}",
    ]
    if args.controller == "perfect":
        cmd += ["ego_controller=perfect_tracking_controller", f"++planner.{args.planner}.yaw_rate_from_steering=true"]
    cmd += list(args.overrides)
    cmd.append(f"hydra.searchpath=[{searchpath}]")
    return cmd


def main(argv: Optional[list[str]] = None) -> int:
    """Parse the arguments, print the command and run it (unless --dry-run).

    Args:
        argv: Arguments without the program name; None means `sys.argv[1:]`.

    Returns:
        The simulation's exit code (0 for --dry-run).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("planner", help="planner config name, e.g. classical_route_lattice_final")
    ap.add_argument("overrides", nargs="*", help="extra hydra overrides, e.g. worker=sequential (put them after --)")
    ap.add_argument(
        "--challenge", default="closed_loop_nonreactive_agents", help="nuPlan simulation config (default: %(default)s)"
    )
    ap.add_argument(
        "--scenario-filter",
        default="val14_split",
        help="scenario filter config, e.g. val14_split, test14-hard, test14-random (default: %(default)s)",
    )
    ap.add_argument(
        "--scenario-builder",
        default="nuplan",
        help="scenario builder config: nuplan | nuplan_challenge | nuplan_mini ... (default: %(default)s)",
    )
    ap.add_argument(
        "--controller",
        choices=["lqr", "perfect"],
        default="lqr",
        help="lqr = nuPlan default two-stage controller (LQR + kinematic bicycle); perfect = perfect tracking "
        "(diagnostics; also sets the planner's yaw_rate_from_steering)",
    )
    ap.add_argument("--experiment", help="experiment_name (default: cplan_<planner>)")
    ap.add_argument("--devkit", help="nuplan-devkit checkout (default: $NUPLAN_DEVKIT_ROOT)")
    ap.add_argument("--configs", help="config root with planner/ (default: examples/nuplan/configs)")
    ap.add_argument("--searchpath", action="append", default=[], help="additional hydra search path entry (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print the command, do not run it")
    args = ap.parse_intermixed_args(argv)
    cmd = build_command(args)
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return 0
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(REPO), *filter(None, [env.get("PYTHONPATH")])])
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
