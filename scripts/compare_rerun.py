"""Rerun check of the clean harvest (build spec WP2a acceptance: a rerun of the first images gives identical files).

Finds the harvest roots (folders holding ``STATE.json``) under ``--rerun`` and under each ``--reference``, and for every
dataset of the rerun compares it with the reference root that holds that dataset (``medinterp.harvest_check.
compare_rerun``). Writes ``<out>/rerun_check.json``; exit code 1 if any file differs or a dataset has no reference.

Run (Kaggle CPU):  python scripts/compare_rerun.py --rerun /kaggle/input/<rerun run> \
                     --reference /kaggle/input/<harvest run A> --reference /kaggle/input/<harvest run B> --out /kaggle/working
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

from medinterp.harvest_check import compare_rerun

sys.path.insert(0, str(_Path(__file__).resolve().parent))
from check_harvest import find_roots  # noqa: E402  (sibling script: the same root search as the integrity check)


def datasets_of(root: Path) -> dict[str, Path]:
    """Dataset folders of a harvest root: subfolders that hold a ``rows.npy``."""
    return {p.name: p for p in sorted(root.iterdir()) if (p / "rows.npy").exists()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", type=Path, required=True, help="folder holding the rerun harvest root")
    ap.add_argument("--reference", type=Path, action="append", required=True,
                    help="folder holding a full harvest root (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rerun_roots = find_roots(args.rerun)
    if len(rerun_roots) != 1:
        sys.exit(f"expected one harvest root under {args.rerun}, found {rerun_roots}")
    reference = {}
    for top in args.reference:
        for root in find_roots(top):
            reference.update(datasets_of(root))

    result, ok = {}, True
    for dataset, folder in datasets_of(rerun_roots[0]).items():
        if dataset not in reference:
            result[dataset] = {"identical": False, "problem": "no reference harvest holds this dataset"}
            ok = False
            continue
        result[dataset] = compare_rerun(folder, reference[dataset])
        ok &= result[dataset]["identical"]
        print(f"{dataset}: {result[dataset]['n_rows']} rows, identical={result[dataset]['identical']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rerun_check.json").write_text(json.dumps({"identical": ok, "datasets": result}, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
