"""Write the clean-harvest run table ``configs/clean_v1.csv`` (``medinterp.clean``; build spec WP2b).

Existing rows keep their row numbers: newly defined rows are appended, and a table whose rows differ from the
regenerated ones is refused, as is adding newly defined rows once ReLU+L1 rows are in the table. With
``--relu <dir>``, the ReLU+L1 rows of every encoder that has ``<dir>/<encoder>/relu_coefficients.json`` (written by
``clean_relu_calibration.py``) are appended after the existing rows, once per encoder.

Run:  ~/.venvs/nla-mech-interp/bin/python scripts/make_clean_config.py
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
from pathlib import Path

import pandas as pd

import json

from medinterp.clean import clean_table, relu_rows

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "configs/clean_v1.csv")
    ap.add_argument("--relu", type=Path, help="folder of <encoder>/relu_coefficients.json")
    args = ap.parse_args()
    table = clean_table()
    if args.out.exists():
        old = pd.read_csv(args.out)
        base = old[old.phase != "c-relu"]
        if not base[["row", "run_id"]].reset_index(drop=True).equals(table.loc[:len(base) - 1, ["row", "run_id"]]):
            sys.exit(f"{args.out} has rows that the regenerated table does not keep; refusing to overwrite")
        if len(base) == len(table):
            table = old
        elif len(old) != len(base):
            sys.exit(f"{args.out} already has ReLU+L1 rows; new rows would change their numbers")
    if args.relu:
        have = set(table[table.phase == "c-relu"].encoder)
        for f in sorted(args.relu.glob("*/relu_coefficients.json")):
            enc = f.parent.name
            if enc in have:
                continue
            coef = {tuple(int(v) for v in key[1:].split("_k")): float(c) for key, c in json.loads(f.read_text()).items()}
            new = pd.DataFrame(relu_rows(enc, coef))
            new.insert(0, "row", range(len(table), len(table) + len(new)))
            table = pd.concat([table, new[table.columns]], ignore_index=True)
            print(f"appended ReLU+L1 rows of {enc}: {coef}")
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(table)} runs, {table.run_units.sum():.1f} run units")
    print(table.groupby("encoder", sort=False).row.agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
