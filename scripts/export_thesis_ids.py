"""Write ``data/harvest_ids/<dataset>.txt``: the harvested images of the thesis harvest, one id per line, in row order
(build spec WP2a item 2).

RSNA, SIIM and Shenzhen ids are the ``image_stems`` stored in the archived ``_partials/`` files. CheXpert stems
(``view1_frontal``) are not unique, so its file holds the ``Path`` column of ``train.csv`` from the replayed harvest
selection (``manifests.chexpert_manifest``), after checking that the replay gives the archived stems in the same
order. Every id is checked against its label file.

Run:  ~/.venvs/nla-mech-interp/bin/python scripts/export_thesis_ids.py
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Package import without relying on the editable-install .pth (see stage0_metrics.py).
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from safetensors import safe_open

from medinterp.data.archive import DEFAULT_RUN_DIR
from medinterp.data.image_table import DATASETS, EXPECTED_IMAGES
from medinterp.data.manifests import DEFAULT_LABEL_DIR, chexpert_manifest

ROOT = Path(os.environ.get("MEDINTERP_DATA", Path(__file__).resolve().parents[1]))


def archived_stems(run_dir: Path, dataset: str) -> list[str]:
    with safe_open(str(run_dir / "_partials" / f"activations.{dataset}.partial.safetensors"), framework="pt") as f:
        return json.loads(f.metadata()["image_stems"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "data/harvest_ids")
    args = ap.parse_args()

    ids: dict[str, list[str]] = {}
    for dataset in DATASETS:
        stems = archived_stems(args.run_dir, dataset)
        if dataset == "chexpert":
            manifest = chexpert_manifest(args.label_dir)
            if manifest["stem"].tolist() != stems:
                sys.exit("replayed CheXpert selection does not match the archived stems")
            ids[dataset] = manifest["path"].tolist()
        else:
            ids[dataset] = stems
        if len(ids[dataset]) != EXPECTED_IMAGES[dataset] or len(set(ids[dataset])) != len(ids[dataset]):
            sys.exit(f"{dataset}: {len(ids[dataset])} ids ({len(set(ids[dataset]))} distinct), "
                     f"expected {EXPECTED_IMAGES[dataset]}")

    # Every id must exist in its label file (the image files themselves are checked by the header pass on Kaggle).
    rsna = set(pd.read_csv(args.label_dir / "rsna/stage_2_train_labels.csv", usecols=["patientId"]).patientId)
    siim = set(pd.read_csv(args.label_dir / "siim-covid/train_image_level.csv", usecols=["id"]).id
               .str.replace("_image", "", regex=False))
    missing = {"rsna": [i for i in ids["rsna"] if i not in rsna],
               "siim_covid": [i for i in ids["siim_covid"] if i not in siim],
               "tb": [i for i in ids["tb"] if not (i.startswith("CHNCXR_") and i[-2:] in ("_0", "_1"))]}
    for dataset, bad in missing.items():
        if bad:
            sys.exit(f"{dataset}: {len(bad)} ids not in the label file, e.g. {bad[:3]}")

    args.out.mkdir(parents=True, exist_ok=True)
    for dataset, values in ids.items():
        (args.out / f"{dataset}.txt").write_text("\n".join(values) + "\n")
        print(f"{dataset}: {len(values)} ids -> {args.out / f'{dataset}.txt'}")


if __name__ == "__main__":
    main()
