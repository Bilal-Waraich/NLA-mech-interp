"""S of the clean-harvest SAEs with the random copy, the registered null and the chance level
(``medinterp.eval.seed_overlap``; protocol section 5, "Additions of 2026-12-22").

For every setting of ``--phase`` / ``--recipe`` in the run table whose SAEs are finished for a trained encoder and for at
least one random-weight copy, writes one row per copy to ``<out>/seed_overlap.csv`` and the values per pair to
``<out>/seed_overlap_pairs.csv``. ``--copy ENCODER INIT NAME`` (repeatable) names the copy of ``ENCODER`` with
initialisation seed ``INIT``; default: ``<encoder>_random`` as initialisation 0. Decoders and train tokens only: val and
test are never read. A setting without a finished copy is listed and not reported.

Run (Kaggle CPU):
  python scripts/seed_overlap_report.py --runs <run roots> --harvest <root> ... --ids-dir <ids> --label-dir <labels> \
    --split <v1.csv> --phase c-recipe --recipe ref --out /kaggle/working/seed_overlap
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
from medinterp.dictionaries.sae import TopKSAE
from medinterp.eval.seed_overlap import chance_overlap, measure_overlap, overlap_report
from medinterp.sweep import find_run, train_token_covariance
from sweep_eval import NULL_SEEDS, S_THRESHOLD

REPO = Path(__file__).resolve().parents[1]
CHANCE_SEEDS = (0, 1, 2, 3, 4)      # protocol section 5: five independent sets, ten pairs
SETTING = ["normalisation", "d_sae", "k", "architecture"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs/clean_v1.csv")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--harvest", type=Path, action="append", required=True)
    ap.add_argument("--merge-dir", type=Path, default=Path("/tmp/medinterp_merged"))
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--copy", nargs=3, action="append", metavar=("ENCODER", "INIT", "NAME"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:6.1f} min] {msg}", flush=True)

    table = pd.read_csv(args.config)
    table = table[(table.phase == args.phase) & (table.recipe == args.recipe)]
    if table.empty:
        sys.exit(f"no rows of phase {args.phase!r} with recipe {args.recipe!r}")
    trained = [e for e in table.encoder.unique() if "_random" not in e]
    copies = {e: {} for e in trained}
    for encoder, init, name in args.copy or [(e, 0, f"{e}_random") for e in trained]:
        copies[encoder][int(init)] = name

    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    masks = split_masks(pd.read_csv(args.split, dtype=str), manifests)
    covariances, chance = {}, {}

    def measured(encoder: str, setting: tuple) -> dict | None:
        """``measure_overlap`` of one encoder and setting, or None if a run of it is missing."""
        rows = table[(table.encoder == encoder) & (table[SETTING] == list(setting)).all(axis=1)]
        folders = {int(r.init_seed): (find_run(args.runs, r.run_id), int(r.steps)) for r in rows.itertuples()}
        if len(folders) < 2 or any(folder is None for folder, _ in folders.values()):
            return None
        normalisation, d_sae = setting[0], int(setting[1])
        key = (encoder, normalisation)
        if key not in covariances:
            acts = HarvestActivations(merged_root(encoder, args.harvest, list(DATASETS), args.merge_dir), masks,
                                      normalisation, datasets=list(DATASETS))
            covariances[key] = train_token_covariance(acts, masks)
            log(f"{encoder} {normalisation}: train covariance")
        if (*key, d_sae) not in chance:
            chance[(*key, d_sae)] = chance_overlap(covariances[key], d_sae, CHANCE_SEEDS, S_THRESHOLD)
            log(f"{encoder} {normalisation} d{d_sae}: chance level")
        decoders = {s: TopKSAE.from_checkpoint(folder / f"step_{steps}").W_dec for s, (folder, steps) in folders.items()}
        return measure_overlap(decoders, covariances[key], S_THRESHOLD, NULL_SEEDS, CHANCE_SEEDS,
                               chance[(*key, d_sae)])

    args.out.mkdir(parents=True, exist_ok=True)
    reports, pairs, skipped = [], [], []
    for encoder in trained:
        for setting in table[table.encoder == encoder][SETTING].drop_duplicates().itertuples(index=False, name=None):
            label = {"encoder": encoder, **dict(zip(SETTING, setting))}
            own = measured(encoder, setting)
            references = {} if own is None else {i: m for i, name in copies[encoder].items()
                                                 if (m := measured(name, setting)) is not None}
            if not references:
                skipped.append(" ".join(str(v) for v in label.values()))
                continue
            report = overlap_report(own, references)
            reports.append(report.assign(**label)[[*label, *report.columns]])
            for who, m in [(encoder, own)] + [(copies[encoder][i], m) for i, m in references.items()]:
                pairs += [{**label, "measured_on": who, "kind": kind, "a": a, "b": b, "S": value}
                          for kind in ("pairs", "chance") for (a, b), value in m[kind].items()]
            # Written after every setting, so a run cut off by Kaggle keeps what it finished.
            pd.concat(reports).to_csv(args.out / "seed_overlap.csv", index=False)
            pd.DataFrame(pairs).to_csv(args.out / "seed_overlap_pairs.csv", index=False)
            log(" ".join(str(v) for v in label.values()) + ":\n" + report.T.to_string(header=False))
    if skipped:
        log(f"not reported, runs of the encoder or of every copy missing: {skipped}")
    log("done")


if __name__ == "__main__":
    main()
