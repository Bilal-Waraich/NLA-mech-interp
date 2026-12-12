"""Tap check (build spec WP2a acceptance): compare a ``--preprocess thesis`` harvest with the archived activations.

Reads ``<harvest>/<dataset>/tokens.npy`` and ``rows.npy`` and the archived tokens of the same rows, uncentred.
Passes when every image's mean per-token cosine and lowest token cosine reach the spec's bounds. Shenzhen is not
checked: the thesis harvested it with random augmentation.

Run:  python scripts/tap_check.py --harvest <out of harvest.py> --run-dir <archived xray_v2> --datasets chexpert rsna siim_covid [--out <folder>]
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Package import without relying on the editable-install .pth (see stage0_metrics.py).
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import numpy as np

from medinterp.data.archive import DEFAULT_RUN_DIR, ArchivedActivations
from medinterp.harvest import tap_agreement

# Bounds of the acceptance check in build spec WP2a.
MIN_MEAN_COS, MIN_TOKEN_COS = 0.999, 0.99


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--datasets", nargs="+", default=["chexpert", "rsna", "siim_covid"])
    ap.add_argument("--out", type=Path, help="folder of tap_check.json (default --harvest; on Kaggle the harvest of an "
                    "earlier run is read-only)")
    args = ap.parse_args()

    archive = ArchivedActivations(args.run_dir, centred=False)
    report, passed = {}, True
    for dataset in args.datasets:
        if dataset == "tb":
            sys.exit("Shenzhen cannot be tap-checked (augmented thesis harvest)")
        rows = np.load(args.harvest / dataset / "rows.npy")
        harvested = np.load(args.harvest / dataset / "tokens.npy")
        block = archive.blocks[dataset]
        archived = np.stack([
            archive._acts[block.token_start + r * archive.n_patches:
                          block.token_start + (r + 1) * archive.n_patches].float().numpy()
            + archive.dataset_means[block.index] for r in rows])
        agree = tap_agreement(harvested, archived)
        ok = bool((agree["mean_cos"] >= MIN_MEAN_COS).all() and (agree["min_cos"] >= MIN_TOKEN_COS).all())
        passed &= ok
        report[dataset] = {"n": int(rows.size), "passed": ok,
                           "mean_cos_min": float(agree["mean_cos"].min()),
                           "mean_cos_mean": float(agree["mean_cos"].mean()),
                           "token_cos_min": float(agree["min_cos"].min())}
    report["passed"] = passed
    print(json.dumps(report, indent=2))
    out = args.out or args.harvest
    out.mkdir(parents=True, exist_ok=True)
    (out / "tap_check.json").write_text(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
