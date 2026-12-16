#!/usr/bin/env python
"""nuScenes open loop: run a preset planner on perception dumps and print UniAD's planning metric.

    python examples/nuscenes/open_loop.py --dump-dir ~/data/cplan/dumps --split val --scenes scene-0016
    python examples/nuscenes/open_loop.py --synthetic          # no data needed: a generated straight-road scene

Needs perception dumps in the format of examples/nuscenes/README.md (--dump-dir, else CPLAN_DUMP_DIR / the
cplan_nuscenes.paths user config / ./dumps) unless --synthetic, and scikit-image (`pip install 'cplan[nuscenes]'`)
for the metric. The full CLI (saving plans, all scenes, any planner) is examples/nuscenes/run_planner.py.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]  # cplan_nuscenes, and cplan when it is not installed

from cplan.planners import get_planner  # noqa: E402
from cplan_nuscenes.data import load_scene, save_synthetic_scene, scene_path  # noqa: E402
from cplan_nuscenes.eval import UniADMetric, format_metrics  # noqa: E402


def main() -> None:
    """Run the preset planner on the chosen scenes and print the last plan per scene and the metric."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--preset",
        default="final_refline_lattice_lambda1_r4",
        help="tag in nuscenes_presets.json (default: %(default)s)",
    )
    ap.add_argument("--dump-dir", help="perception dump root (default: cplan_nuscenes.paths)")
    ap.add_argument("--split", default="val", help="dump split folder (default: %(default)s)")
    ap.add_argument("--scenes", nargs="+", default=["scene-0016"], help="scene names (default: scene-0016)")
    ap.add_argument("--synthetic", action="store_true", help="use a generated scene instead of dumps")
    args = ap.parse_args()

    runs = json.loads((HERE / "nuscenes_presets.json").read_text())["runs"]
    entry = next((r for r in runs if r["tag"] == args.preset), None)
    if entry is None:
        ap.error(f"unknown preset {args.preset!r}; tags in nuscenes_presets.json: {[r['tag'] for r in runs]}")
    planner = get_planner(entry["planner"], **entry["params"])
    print(f"planner {entry['planner']} ({args.preset}), {len(entry['params'])} tuned params")

    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            files = [save_synthetic_scene(Path(tmp) / "scene-9999.npz", n_frames=4)]
        else:
            files = [scene_path(args.split, s, args.dump_dir) for s in args.scenes]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            ap.error(f"no perception dump {missing} (format: examples/nuscenes/README.md; --synthetic needs none)")
        metric = UniADMetric()
        for f in files:
            planner.reset()  # planners may keep state within a scene (e.g. optim's warm start)
            for frame, gt in load_scene(f):
                out = planner.plan(frame)  # (6, 2) waypoints at 0.5 ... 3 s, lidar frame (x right, y forward)
                metric.update(out.traj, gt.traj, gt.mask, gt.occ)
            print(f"{f.stem}: last plan {out.traj.round(2).tolist()}")
    print(format_metrics(metric.compute()))


if __name__ == "__main__":
    main()
