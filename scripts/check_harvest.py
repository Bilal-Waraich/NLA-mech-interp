"""Integrity check of a finished UMedPT harvest (build spec WP2a acceptance; ``medinterp.harvest_check``).

Takes one or more harvest roots (the clean harvest ran as two runs because of Kaggle's output limit) and writes
``<out>/harvest_check.json``: per dataset the structural result and the measured agreements, the stray files of each
root, and the stage-4 identity on the first ``--identity-rows`` stored stage-3 grids of each dataset. Exit code 1 if
any structural check fails.

Run (Kaggle CPU):  python scripts/check_harvest.py --find-roots /kaggle/input --ids-dir .../harvest_ids \
                     --label-dir .../labels --stage3-native-ids .../stage3_native_ids.csv --release --out /kaggle/working
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from medinterp.data.image_table import manifests_from_ids, read_harvest_ids
from medinterp.encoders.umedpt import build_swin
from medinterp.harvest_check import check_dataset, stage_identity, stray_files

sys.path.insert(0, str(_Path(__file__).resolve().parent))
from export_umedpt_state import fetch_release  # noqa: E402  (sibling script: release download and export)
from harvest import RELEASE_ENCODER_SHA256, RELEASE_SQUEEZER_SHA256, RELEASE_URL  # noqa: E402


def harvest_ids_of(manifests: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Image ids in harvest order, in the format of ``stage3_native_ids.csv`` (as ``scripts/harvest.py`` builds them)."""
    return {d: (("chexpert/" + m["path"]) if d == "chexpert" else (f"{d}/" + m["stem"])).tolist()
            for d, m in manifests.items()}


def find_roots(top: Path, max_depth: int = 6, max_entries: int = 1000) -> list[Path]:
    """Folders under ``top`` that hold a ``STATE.json`` (harvest roots). Like the run script's search, the walk does
    not enter folders with more than ``max_entries`` entries (image mounts) and stops at ``max_depth``."""
    roots = []
    for current, dirs, files in os.walk(top):
        depth = len(Path(current).relative_to(top).parts)
        if "STATE.json" in files:
            roots.append(Path(current))
        dirs[:] = [] if depth >= max_depth or len(dirs) + len(files) > max_entries else sorted(dirs)
    return sorted(roots)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", type=Path, action="append", default=[], help="a harvest root (repeatable)")
    ap.add_argument("--find-roots", type=Path, help="also use every folder under this one that holds STATE.json")
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--stage3-native-ids", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--identity-rows", type=int, default=20, help="stage-3 grids per dataset for the stage-4 identity")
    ap.add_argument("--release", action="store_true", help="download the release for the identity check")
    ap.add_argument("--weights", type=Path, help="exported encoder safetensors instead of --release")
    ap.add_argument("--weights-dir", type=Path, default=Path("/tmp/medinterp_umedpt"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.find_roots:
        args.harvest += find_roots(args.find_roots)
    if not args.harvest:
        sys.exit("no harvest root given or found")
    print("harvest roots:", [str(r) for r in args.harvest], flush=True)
    ids = harvest_ids_of(manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir))
    wanted = set(pd.read_csv(args.stage3_native_ids, dtype=str)["image_id"])
    weights = args.weights
    if args.release:
        weights, _ = fetch_release(RELEASE_URL, args.weights_dir, RELEASE_ENCODER_SHA256, RELEASE_SQUEEZER_SHA256)
    features = build_swin(weights).features.eval() if weights else None

    report: dict = {"datasets": {}, "stray_files": {}, "passed": True}
    seen = set()
    for root in args.harvest:
        report["stray_files"][str(root)] = stray_files(root)
        report["passed"] &= not report["stray_files"][str(root)]
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name in ids):
            dataset = folder.name
            if dataset in seen:
                sys.exit(f"{dataset} appears in more than one harvest root")
            seen.add(dataset)
            stage3_rows = {r for r, image_id in enumerate(ids[dataset]) if image_id in wanted}
            result = check_dataset(folder, len(ids[dataset]), stage3_rows, seed=args.seed)
            if features is not None and stage3_rows:
                result["stage4_identity"] = stage_identity(features, folder, sorted(stage3_rows)[:args.identity_rows])
            result["n_images"] = len(ids[dataset])
            report["datasets"][dataset] = result
            report["passed"] &= result["passed"]
            print(dataset, json.dumps(result), flush=True)
    missing = sorted(set(ids) - seen)
    report["missing_datasets"] = missing
    report["passed"] &= not missing
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "harvest_check.json").write_text(json.dumps(report, indent=1))
    print(f"passed={report['passed']}", flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
