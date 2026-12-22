"""P2.2 classes of the latents of clean-harvest SAEs on the val images (``medinterp.eval.cross_model``; protocol section
6, operational details): "dataset or view", "finding" or "neither", per SAE.

Writes ``<out>/<run_id>.csv`` (one row per latent: scores, nulls, class) and ``<out>/summary.csv`` (share of each class
per SAE). Labels and views come from ``--image-table``; ``--chexpert-labels`` states which CheXpert labels that table
holds and is written into every row, because the protocol's primary labels and the original ones give different classes.
A run not finished under ``--runs`` is listed and skipped. Only val images are read, besides the train statistics.

Run (Kaggle CPU):
  python scripts/latent_classes.py --runs <run roots> --harvest <root> ... --image-table <images.parquet> \
    --chexpert-labels original --phase c-recipe --recipe ref --out /kaggle/working/latent_classes
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from medinterp.data.harvest_reader import HarvestActivations, merged_root
from medinterp.data.image_table import DATASETS
from medinterp.dictionaries.sae import TopKSAE
from medinterp.eval.cross_model import CLASSES, contrasts_from_table, latent_associations
from medinterp.eval.image_codes import image_max_codes_of_rows
from medinterp.sweep import find_run

REPO = Path(__file__).resolve().parents[1]
# Protocol section 6, operational details of P2.2 (2026-12-22).
N_PERMUTATIONS, NULL_QUANTILE, SEED = 1000, 0.95, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs/clean_v1.csv")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--harvest", type=Path, action="append", required=True)
    ap.add_argument("--merge-dir", type=Path, default=Path("/tmp/medinterp_merged"))
    ap.add_argument("--image-table", type=Path, required=True)
    ap.add_argument("--chexpert-labels", choices=("original", "chexbert"), required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    runs = pd.read_csv(args.config)
    runs = runs[(runs.phase == args.phase) & (runs.recipe == args.recipe)]
    if runs.empty:
        sys.exit(f"no rows of phase {args.phase!r} with recipe {args.recipe!r}")
    images = pd.read_parquet(args.image_table)
    images = pd.concat([images[images.dataset == d].sort_values("row") for d in DATASETS])
    masks = {d: {s: (part.split == s).to_numpy() for s in ("train", "val")} for d, part in images.groupby("dataset")}
    rows = {d: np.flatnonzero(masks[d]["val"]) for d in DATASETS}
    finding, dataset_view = contrasts_from_table(images[images.split == "val"])
    log(f"{sum(map(len, rows.values()))} val images; finding: {list(finding)}; dataset or view: {list(dataset_view)}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary, skipped = [], []
    for (encoder, normalisation), part in runs.groupby(["encoder", "normalisation"], sort=False):
        folders = {r.run_id: find_run(args.runs, r.run_id) for r in part.itertuples()}
        skipped += [r for r, folder in folders.items() if folder is None]
        if all(folder is None for folder in folders.values()):
            continue
        acts = HarvestActivations(merged_root(encoder, args.harvest, list(DATASETS), args.merge_dir), masks,
                                  normalisation, datasets=list(DATASETS))
        for r in part.itertuples():
            if folders[r.run_id] is None:
                continue
            sae = TopKSAE.from_checkpoint(folders[r.run_id] / f"step_{int(r.steps)}")
            classes = latent_associations(image_max_codes_of_rows(acts, sae, rows), finding, dataset_view,
                                          N_PERMUTATIONS, NULL_QUANTILE, SEED)
            classes.insert(0, "chexpert_labels", args.chexpert_labels)
            classes.to_csv(args.out / f"{r.run_id}.csv", index=False)
            shares = classes["class"].value_counts(normalize=True)
            summary.append({"run_id": r.run_id, "encoder": encoder, "normalisation": normalisation,
                            "d_sae": int(r.d_sae), "k": int(r.k), "seed": int(r.init_seed),
                            "chexpert_labels": args.chexpert_labels, "share_dead_on_val": float((classes.fires == 0).mean()),
                            **{c: float(shares.get(c, 0.0)) for c in CLASSES}})
            pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)
            log(f"{r.run_id}: " + ", ".join(f"{c} {summary[-1][c]:.3f}" for c in CLASSES))
    if skipped:
        log(f"not finished under --runs, skipped: {skipped}")
    log("done")


if __name__ == "__main__":
    main()
