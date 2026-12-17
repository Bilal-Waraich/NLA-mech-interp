"""Write the training-only extension image list (protocol section 2; build spec WP2a, "Extension harvest").

Reads CheXpert's ``train.csv``, NIH's ``Data_Entry_2017.csv``, RSNA's NIH mapping and the core split, and writes
``--out`` (CSV) with one row per extension image and its shard (``medinterp.data.extension``). Prints the counts per
source and shard and the file's SHA-256, which the notes record.

Run:  ~/.venvs/nla-mech-interp/bin/python scripts/build_extension_list.py --out data/splits/extension_v1.csv
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from medinterp.data.extension import SHARD_SIZE, build_extension_list


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chexpert-train", type=Path, default=Path("data/labels/chexpert/train.csv"))
    ap.add_argument("--nih-entries", type=Path, default=Path("data/labels/nih/Data_Entry_2017.csv"))
    ap.add_argument("--rsna-to-nih", type=Path, default=Path("data/labels/rsna/rsna_to_nih.csv"))
    ap.add_argument("--split", type=Path, default=Path("data/splits/v1.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = build_extension_list(pd.read_csv(args.chexpert_train), pd.read_csv(args.nih_entries),
                               pd.read_csv(args.rsna_to_nih), pd.read_csv(args.split),
                               seed=args.seed, shard_size=args.shard_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.groupby("source").agg(images=("image_id", "size"), patients=("group_id", "nunique")).to_string())
    print(out["shard"].value_counts().sort_index().to_string())
    print("sha256", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
