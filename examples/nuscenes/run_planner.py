#!/usr/bin/env python
"""Run a cplan planner open loop on nuScenes perception dumps and report UniAD's planning metric.

Part of the nuScenes example (examples/nuscenes). Needs perception dumps in the format of
examples/nuscenes/README.md (`<dump_dir>/<split>/<scene>.npz`, exported from your perception model) and
scikit-image for the metric (`pip install 'cplan[nuscenes]'`). Planners are given by name with JSON params, or by a
tag of examples/nuscenes/nuscenes_presets.json. Examples:

    python examples/nuscenes/run_planner.py dwa --split val --scenes scene-0016
    python examples/nuscenes/run_planner.py refline+lattice --params '{"traj.k_d": 0.3}' --split train --n-scenes 50
    python examples/nuscenes/run_planner.py --preset final_refline_lattice_lambda1_r4 --split val

Locations: --dump-dir / --results-dir, else CPLAN_DUMP_DIR / CPLAN_RESULTS_DIR, else the user config of
cplan_nuscenes.paths, else ./dumps and ./results. Plans are saved as <results_dir>/<planner>/<split>/<tag>.npz (+ .json
with the metrics) unless --no-save. Environment variables: CPLAN_DUMP_DIR, CPLAN_RESULTS_DIR,
CPLAN_PATHS_CONFIG; OMP / MKL / OpenBLAS / Numba thread counts default to 1.
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per process (BLAS oversubscription when many run in parallel)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent  # examples/nuscenes: cplan_nuscenes and the presets
REPO = HERE.parents[1]  # repository root: cplan (when it is not installed), git state
DEFAULT_PRESETS = HERE / "nuscenes_presets.json"


def load_preset(tag: str, preset_file: Path = DEFAULT_PRESETS) -> tuple[str, dict]:
    """Look up a planner preset by tag.

    Args:
        tag: Value of the entry's `"tag"`.
        preset_file: JSON file `{"runs": [{"tag", "planner", "params"}, ...]}`.

    Returns:
        `(planner name, params)`.

    Raises:
        SystemExit: If the tag does not match exactly one entry.
    """
    runs = json.loads(Path(preset_file).read_text())["runs"]
    hits = [r for r in runs if r["tag"] == tag]
    if len(hits) != 1:
        raise SystemExit(f"{preset_file}: {len(hits)} entries with tag {tag!r}; tags: {[r['tag'] for r in runs]}")
    return hits[0]["planner"], dict(hits[0].get("params", {}))


def _git(*args: str) -> str:
    """Run git in the checkout and return its stripped output ('' if git cannot be run)."""
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse the command line (see the module docstring); exactly one of a planner name and --preset is required.

    Args:
        argv: Arguments without the program name; None means `sys.argv[1:]`.

    Returns:
        The parsed arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("planner", nargs="?", help="planner name (cplan.planners.get_planner), e.g. dwa, refline+lattice")
    ap.add_argument("--preset", help="take planner and params from this tag of --preset-file")
    ap.add_argument(
        "--preset-file", type=Path, default=DEFAULT_PRESETS, help="JSON preset file for --preset (default: %(default)s)"
    )
    ap.add_argument("--params", default="{}", help="JSON overrides of the planner's params (applied after --preset)")
    ap.add_argument("--split", default="val", help="dump split folder (val, train, mini_val, ...); default val")
    ap.add_argument("--scenes", nargs="+", help="scene names (default: all dumped scenes of the split)")
    ap.add_argument("--n-scenes", type=int, default=0, help="only the first N scenes (default 0 = all)")
    ap.add_argument("--dump-dir", help="perception dump root (default: cplan_nuscenes.paths)")
    ap.add_argument("--results-dir", help="output root (default: cplan_nuscenes.paths)")
    ap.add_argument(
        "--tag", default=None, help="file name of the saved plans (default: preset tag, else <n>sc_<params hash>)"
    )
    ap.add_argument("--no-save", action="store_true", help="only print the metrics, save nothing")
    ap.add_argument("--quiet", action="store_true", help="no per-scene progress")
    args = ap.parse_args(argv)
    if bool(args.planner) == bool(args.preset):
        ap.error("give a planner name or --preset TAG (not both)")
    return args


def main(argv: Optional[list[str]] = None) -> dict:
    """Run the planner on the selected scenes, print and save the metrics.

    Args:
        argv: Arguments without the program name; None means `sys.argv[1:]`.

    Returns:
        The metrics dict of `cplan_nuscenes.eval.UniADMetric.compute` plus run information (planner, params, split,
        timing, git state).
    """
    args = parse_args(argv)
    sys.path[:0] = [str(HERE), str(REPO)]
    from cplan.planners import get_planner
    from cplan_nuscenes import paths
    from cplan_nuscenes.data import load_scene, scene_files, scene_path
    from cplan_nuscenes.eval import UniADMetric, format_metrics

    if args.preset:
        planner_name, params = load_preset(args.preset, args.preset_file)
    else:
        planner_name, params = args.planner, {}
    params.update(json.loads(args.params))

    dump_dir = paths.dump_dir(args.dump_dir)
    if args.scenes:
        files = [scene_path(args.split, s, dump_dir) for s in args.scenes]
    else:
        files = scene_files(args.split, dump_dir)
    if args.n_scenes:
        files = files[: args.n_scenes]
    missing = [f for f in files if not f.exists()]
    if missing or not files:
        sys.exit(f"missing dumps in {dump_dir / args.split}: {[m.name for m in missing][:5] or 'no scenes'}")

    planner = get_planner(planner_name, **params)
    metric = UniADMetric()
    plans, tokens, infos, times = [], [], [], []
    for f in files:
        planner.reset()
        for frame, gt in load_scene(f):
            t0 = time.perf_counter()
            out = planner.plan(frame)
            times.append(time.perf_counter() - t0)
            metric.update(out.traj, gt.traj, gt.mask, gt.occ)
            plans.append(out.traj)
            tokens.append(frame.token)
            infos.append(json.dumps(out.info, default=str))
        if not args.quiet:
            print(f"{f.stem}: {len(tokens)} frames so far", flush=True)

    m = metric.compute()
    m.update(
        planner=planner_name,
        params=planner.params(),
        split=args.split,
        scenes=len(files),
        preset=args.preset,
        ms_per_frame=1000 * float(np.mean(times)),
        ms_p95=1000 * float(np.percentile(times, 95)),
        git=_git("rev-parse", "--short", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain", "--", "cplan", "examples/nuscenes")),
    )
    print(format_metrics(m))
    print(f"time per frame: mean {m['ms_per_frame']:.1f} ms, p95 {m['ms_p95']:.1f} ms")

    if not args.no_save:
        digest = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6]
        tag = args.tag or args.preset or f"{len(files)}sc_{digest}"
        out_dir = paths.results_dir(args.results_dir) / planner_name / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / f"{tag}.npz", plans=np.array(plans), tokens=np.array(tokens), info=np.array(infos)
        )
        (out_dir / f"{tag}.json").write_text(json.dumps(m, indent=1))
        print(f"saved {out_dir / tag}.npz/.json")
    return m


if __name__ == "__main__":
    main()
