"""Write the clean-harvest run table ``configs/clean_v1.csv`` (``medinterp.clean``; build spec WP2b).

Existing rows keep their row numbers: a table whose rows differ from the regenerated ones is refused.

Run:  ~/.venvs/nla-mech-interp/bin/python scripts/make_clean_config.py
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
from pathlib import Path

import pandas as pd

from medinterp.clean import clean_table

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "configs/clean_v1.csv")
    args = ap.parse_args()
    table = clean_table()
    if args.out.exists():
        old = pd.read_csv(args.out)
        shared = table.iloc[:len(old)].reset_index(drop=True)
        if len(old) > len(table) or not old[["row", "run_id"]].equals(shared[["row", "run_id"]]):
            sys.exit(f"{args.out} has rows that the regenerated table does not keep; refusing to overwrite")
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(table)} runs, {table.run_units.sum():.1f} run units")
    print(table.groupby("encoder", sort=False).row.agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
