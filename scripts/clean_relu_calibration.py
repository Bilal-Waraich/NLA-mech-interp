"""Read the ReLU+L1 calibration of the clean-harvest SAEs (``c-rcal`` rows of ``configs/clean_v1.csv``; protocol
section 5, "Phase 3", applied per encoder by the symmetry rule of section 6).

For every encoder whose calibration runs have all finished, the final checkpoint of each run encodes the encoder's
val tokens (same normalisation as training) and the mean L0 per token is recorded, with FVE and latents dead on val
for context; ``sweep.pick_l1_coefficients`` then picks one coefficient per core setting. Writes
``<out>/<encoder>/relu_calibration.csv`` and ``<out>/<encoder>/relu_coefficients.json``. Encoders with unfinished
runs are listed and skipped.

Run (Kaggle CPU):
  python scripts/clean_relu_calibration.py --runs <run roots> --harvest <root> ... --ids-dir <ids> \
    --label-dir <labels> --split <v1.csv> --out /kaggle/working/relu_calibration
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import pandas as pd

from medinterp.data.harvest_reader import HarvestActivations, merged_root
from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids
from medinterp.data.splits import split_masks
from medinterp.dictionaries.sae import TopKSAE
from medinterp.sweep import pick_l1_coefficients, val_statistics

REPO = Path(__file__).resolve().parents[1]


def find_run(roots: list[Path], run_id: str) -> Path | None:
    """The finished run folder ``run_id`` under any of ``roots`` (searched one level deep as well)."""
    for r in roots:
        for cand in (r / run_id, *r.glob(f"*/{run_id}")):
            if (cand / "DONE.json").exists():
                return cand
    return None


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
    args = ap.parse_args()

    table = pd.read_csv(args.config)
    cal_rows = table[table.phase == "c-rcal"]
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    masks = split_masks(pd.read_csv(args.split, dtype=str), {d: manifests[d] for d in args.datasets})
    for encoder, rows in cal_rows.groupby("encoder", sort=False):
        runs = {r.run_id: find_run(args.runs, r.run_id) for r in rows.itertuples()}
        missing = [k for k, v in runs.items() if v is None]
        if missing:
            print(f"{encoder}: {len(missing)} calibration runs not finished, skipped", flush=True)
            continue
        reader = HarvestActivations(merged_root(encoder, args.harvest, args.datasets, args.merge_dir), masks,
                                    str(rows.normalisation.iloc[0]), datasets=args.datasets)
        records = []
        for row in rows.itertuples():
            sae = TopKSAE.from_checkpoint(runs[row.run_id] / f"step_{int(row.steps)}")
            stats = val_statistics(sae, reader, masks, args.device)
            records.append({"encoder": encoder, "run_id": row.run_id, "d_sae": int(row.d_sae),
                            "l1_coeff": float(row.l1_coeff), **stats})
            print(f"{row.run_id}: L0 {stats['mean_l0']:.2f}, FVE {stats['fve']:.4f}, dead {stats['n_dead_on_val']}",
                  flush=True)
        cal = pd.DataFrame(records)
        picked = pick_l1_coefficients(cal)
        out = args.out / encoder
        out.mkdir(parents=True, exist_ok=True)
        cal.to_csv(out / "relu_calibration.csv", index=False)
        (out / "relu_coefficients.json").write_text(
            json.dumps({f"d{d}_k{k}": c for (d, k), c in picked.items()}, indent=2))
        print(f"{encoder}: {json.dumps({f'd{d}_k{k}': c for (d, k), c in picked.items()})}", flush=True)


if __name__ == "__main__":
    main()
