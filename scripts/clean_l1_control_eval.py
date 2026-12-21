"""Read the L1 control of the clean-harvest SAEs (``c-l1ctl`` rows of ``configs/clean_v1.csv``) against the finished
c-btk SAEs of the same settings, on the val tokens (``medinterp.eval.l1_control``; track A notes, 2026-12-20).

``--compare NAME CONTROL_PHASE CONTROL_RECIPE REFERENCE_PHASE REFERENCE_RECIPE`` (repeatable; ``-`` for any recipe)
reads any arm against any other, e.g. the recipe check (``c-recipe``): ``ref-lrw`` against ``ref``. Default: the L1
control against the finished c-btk SAEs. ``--at-steps`` reads earlier checkpoints as well (training-length
convergence). For each comparison and step, writes ``<out>/<NAME>/step_<s>/per_sae.csv`` (mean L0, FVE, dead
latents on val), ``pairs.csv`` (S per seed pair) and ``summary.csv`` (the reference arm's seed-to-seed range, the
control's values, ``outside_range``). A comparison with a run not finished under ``--runs``, or without its rows in the table, is skipped and listed.
The test split is never read.

Run (Kaggle CPU):
  python scripts/clean_l1_control_eval.py --runs <run roots> --harvest <root> ... --ids-dir <ids> \
    --label-dir <labels> --split <v1.csv> --out /kaggle/working/l1_control
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import time
from pathlib import Path

import pandas as pd

from medinterp.data.harvest_reader import HarvestActivations, merged_root
from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids
from medinterp.data.splits import split_masks
from medinterp.eval.l1_control import control_runs, control_summary, evaluate_setting
from medinterp.sweep import find_run
from sweep_eval import S_THRESHOLD

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs/clean_v1.csv")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--harvest", type=Path, action="append", default=[])
    ap.add_argument("--merge-dir", type=Path, default=Path("/tmp/medinterp_merged"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compare", nargs=5, action="append", metavar=("NAME", "CTL_PHASE", "CTL_RECIPE", "REF_PHASE",
                                                                    "REF_RECIPE"))
    ap.add_argument("--at-steps", nargs="+", default=["final"], help="'final' and/or checkpoint steps")
    args = ap.parse_args()
    compares = args.compare or [["l1ctl", "c-l1ctl", "-", "c-btk", "-"]]
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    table = pd.read_csv(args.config)
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    masks = split_masks(pd.read_csv(args.split, dtype=str), {d: manifests[d] for d in args.datasets})
    readers, cache, skipped = {}, {}, []
    for name, ctl_phase, ctl_recipe, ref_phase, ref_recipe in compares:
        try:
            runs = control_runs(table, ctl_phase, None if ctl_recipe == "-" else ctl_recipe,
                                ref_phase, None if ref_recipe == "-" else ref_recipe)
        except ValueError as exc:  # rows absent from the table: skip this comparison, keep the others
            skipped.append(name)
            log(f"{name}: {exc}; skipped")
            continue
        run_dirs = {r: find_run(args.runs, r) for r in runs.run_id}
        missing = sorted(r for r, p in run_dirs.items() if p is None)
        if missing:
            skipped.append(name)
            log(f"{name}: {len(missing)} runs not finished under --runs, skipped: {missing}")
            continue
        for at in args.at_steps:
            step = None if at == "final" else int(at)
            out = args.out / name / f"step_{at}"
            out.mkdir(parents=True, exist_ok=True)
            per_sae, pairs = [], []
            for (encoder, normalisation), enc_runs in runs.groupby(["encoder", "normalisation"], sort=False):
                if (encoder, normalisation) not in readers:
                    readers[(encoder, normalisation)] = HarvestActivations(
                        merged_root(encoder, args.harvest, args.datasets, args.merge_dir), masks, str(normalisation),
                        datasets=args.datasets)
                for _, setting_runs in enc_runs.groupby(["d_sae", "k"], sort=True):
                    s_, p_ = evaluate_setting(setting_runs, run_dirs, readers[(encoder, normalisation)], masks,
                                              args.device, S_THRESHOLD, log, step=step, cache=cache)
                    per_sae += s_
                    pairs += p_
                    # Written after every setting, so a run cut off by Kaggle keeps what it finished.
                    pd.DataFrame(per_sae).to_csv(out / "per_sae.csv", index=False)
                    pd.DataFrame(pairs).to_csv(out / "pairs.csv", index=False)
            summary = control_summary(pd.DataFrame(per_sae), pd.DataFrame(pairs))
            summary.to_csv(out / "summary.csv", index=False)
            log(f"{name} step {at}:")
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(summary.to_string(index=False), flush=True)
    if skipped:
        log(f"skipped comparisons: {skipped}")
    log("done")


if __name__ == "__main__":
    main()
