"""Harvest UMedPT activations (build spec WP2a items 6-8; files in ``medinterp.harvest``).

``--preprocess clean`` is the clean harvest: decoded with the VOI LUT, the common view of ``--view`` at 512 px.
``--preprocess thesis`` reproduces the thesis pipeline (224 px squash) for the tap check against the archived
activations. ``--encoder umedpt_random`` uses randomly initialised weights from ``--init-seed`` (random-weight floor).
``--mlp-ids`` records the stage-4 MLP hidden activations of the listed images (WP11 option; the main harvest leaves
it out). Resumable; stops inside ``--time-budget-hours`` with ``STATE.json`` ``{"finished": false}`` and exit 0.

Run (tap check):  python scripts/harvest.py --encoder umedpt --weights <encoder.safetensors> --preprocess thesis \
                    --ids-dir .../harvest_ids --label-dir .../labels --source rsna=<root> --datasets rsna \
                    --limit 100 --no-native --stage3-tokens 0 --out /kaggle/working/tap
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Package import without relying on the editable-install .pth (see stage0_metrics.py).
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids, source_path
from medinterp.data.images import CLEAN_SIZE, VIEWS, clean_input, thesis_input
from medinterp.encoders.umedpt import UMedPTTap, build_swin, load_squeezer
from medinterp.harvest import HarvestSpec, harvest_dataset
from medinterp.runinfo import sha256_file, write_config

REPO = Path(__file__).resolve().parents[1]
# The thesis SIIM loader divided by (max - min + 1e-8); its RSNA loader did not, and its CheXpert and Shenzhen
# loaders did no min-max at all (images.py docstring). Needed only for --preprocess thesis.
THESIS_EPSILON = {"siim_covid": 1e-8}


def read_id_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    frame = pd.read_csv(path, dtype=str)
    return set(frame["image_id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=("umedpt", "umedpt_random"), default="umedpt")
    ap.add_argument("--weights", type=Path, help="exported encoder safetensors (umedpt)")
    ap.add_argument("--squeezer", type=Path, help="exported squeezer safetensors; adds squeezed.npy")
    ap.add_argument("--init-seed", type=int, default=0, help="umedpt_random only")
    ap.add_argument("--preprocess", choices=("clean", "thesis"), required=True)
    ap.add_argument("--view", choices=VIEWS, help="common view of the clean harvest (header pass decides)")
    ap.add_argument("--size", type=int, default=CLEAN_SIZE)
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--source", action="append", default=[], help="<dataset>=<root of its source>")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--limit", type=int, help="first N images per dataset (tap check, rerun check)")
    ap.add_argument("--no-native", action="store_true", help="do not store the native final map")
    ap.add_argument("--stage3-tokens", type=int, default=64)
    ap.add_argument("--stage3-native-ids", type=Path, help="CSV with image_id: full stage-3 grids")
    ap.add_argument("--mlp-ids", type=Path, help="CSV with image_id: stage-4 MLP hidden activations (WP11)")
    ap.add_argument("--seed", type=int, default=0, help="stage-3 token positions")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--time-budget-hours", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    start = time.time()
    deadline = start + args.time_budget_hours * 3600
    if args.preprocess == "clean" and args.view is None:
        sys.exit("--preprocess clean needs --view (crop or squash, from the header pass)")
    if args.encoder == "umedpt" and args.weights is None:
        sys.exit("--encoder umedpt needs --weights")
    state_path = args.out / "STATE.json"
    if state_path.exists() and json.loads(state_path.read_text()).get("finished"):
        print(f"{args.out} is finished; nothing to do")
        return

    # Bit-identical reruns (acceptance check): deterministic kernels where the backend offers them.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if args.encoder == "umedpt_random":
        torch.manual_seed(args.init_seed)
        swin = build_swin(None)
    else:
        swin = build_swin(args.weights)
    tap = UMedPTTap(swin)
    squeezer = load_squeezer(args.squeezer) if args.squeezer else None

    sources = {}
    for value in args.source:
        dataset, _, root = value.partition("=")
        sources[dataset] = Path(root)
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    stage3_ids, mlp_ids = read_id_list(args.stage3_native_ids), read_id_list(args.mlp_ids)

    settings = {k: str(v) for k, v in vars(args).items()}
    if args.weights:
        settings["weights_sha256"] = sha256_file(args.weights)
    write_config(args.out, settings, REPO)

    finished = True
    for dataset in args.datasets:
        if dataset not in sources:
            sys.exit(f"no --source for {dataset}")
        manifest = manifests[dataset]
        n = len(manifest) if args.limit is None else min(args.limit, len(manifest))
        rows = np.arange(n)
        ids = ("chexpert/" + manifest["path"] if dataset == "chexpert" else f"{dataset}/" + manifest["stem"])
        id_of = ids.to_numpy()
        spec = HarvestSpec(
            native=not args.no_native, stage3_tokens=args.stage3_tokens, seed=args.seed,
            batch_size=args.batch_size,
            stage3_native_rows={int(r) for r in rows if id_of[r] in stage3_ids},
            mlp_rows={int(r) for r in rows if id_of[r] in mlp_ids},
        )
        root = sources[dataset]

        def load(row: int, dataset=dataset, root=root, manifest=manifest) -> torch.Tensor:
            path = source_path(dataset, manifest.iloc[row], root)
            image_id = f"{dataset}/{row}"
            if args.preprocess == "thesis":
                return thesis_input(path, THESIS_EPSILON.get(dataset, 0.0), image_id)
            return clean_input(path, args.view, args.size, image_id)

        done = harvest_dataset(tap, squeezer, rows, load, args.out / dataset, spec, args.device, deadline)
        finished &= done
        if not done:
            break

    elapsed = (time.time() - start) / 3600
    state_path.write_text(json.dumps({"finished": finished, "elapsed_hours": elapsed}))
    print(f"finished={finished}; elapsed {elapsed:.2f} h on {args.device}")


if __name__ == "__main__":
    main()
