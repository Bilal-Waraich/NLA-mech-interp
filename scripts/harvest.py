"""Harvest UMedPT activations (build spec WP2a items 6-8; files in ``medinterp.harvest``).

``--preprocess clean`` is the clean harvest: decoded with the VOI LUT, the common view of ``--view`` at 512 px.
``--preprocess thesis`` reproduces the thesis pipeline (224 px squash) for the tap check against the archived
activations. ``--encoder umedpt_random`` uses randomly initialised weights from ``--init-seed`` (random-weight floor).
``--mlp-ids`` records the stage-4 MLP hidden activations of the listed images (WP11 option; the main harvest leaves
it out). Resumable; stops inside ``--time-budget-hours`` with ``STATE.json`` ``{"finished": false}`` and exit 0.

``--source chexpert=redivis`` reads CheXpert at full resolution from CheXpert Plus through the Redivis API
(``medinterp.data.redivis_source``; needs ``REDIVIS_API_TOKEN``, ``--preprocess clean`` only). Files are prefetched into
``--scratch`` (never the output folder) and deleted once decoded. Images that are not on Redivis stop the run unless
``--chexpert-fallback`` names the downsampled Kaggle copy for them; which images came from where is written to
``<out>/chexpert/sources.json``.

``--release`` downloads the public UMedPT release into ``--weights-dir`` (outside the output), checks the SHA-256 of
``encoder.pt`` and ``squeezer.pt`` and exports both; it replaces ``--weights`` and ``--squeezer`` in Kaggle runs.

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
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids, source_path
from medinterp.data.images import CLEAN_SIZE, VIEWS, clean_input, thesis_input
from medinterp.data.redivis_source import (PrefetchedFiles, chexpert_key, list_png_files, open_png_table,
                                           redivis_fetcher)
from medinterp.encoders.umedpt import UMedPTTap, build_swin, load_squeezer
from medinterp.harvest import HarvestSpec, harvest_dataset
from medinterp.runinfo import sha256_file, write_config

sys.path.insert(0, str(_Path(__file__).resolve().parent))
from export_umedpt_state import fetch_release  # noqa: E402  (sibling script: release download and export)

REPO = Path(__file__).resolve().parents[1]
# The thesis SIIM loader divided by (max - min + 1e-8); its RSNA loader did not, and its CheXpert and Shenzhen
# loaders did no min-max at all (images.py docstring). Needed only for --preprocess thesis.
THESIS_EPSILON = {"siim_covid": 1e-8}
# The public UMedPT release and the SHA-256 of its files, as in the archived copy the thesis used (build spec
# section 4). --release downloads it inside the run, since the weights are never uploaded as a dataset.
RELEASE_URL = "https://data.rslide.org/encoder-1.0.4.pt.zip"
RELEASE_ENCODER_SHA256 = "4e6635392fb34c1ac5b67dfc5f039e84797d63d45e9d553e2bd7ff2541e0d453"
RELEASE_SQUEEZER_SHA256 = "cb610b0f074d99b086010875967325c2330851202c704cba92508a2ba88218bd"


DICOM_DATASETS = {"rsna", "siim_covid"}


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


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
    ap.add_argument("--release", action="store_true",
                    help="download the public release, check it and export encoder and squeezer into --weights-dir")
    ap.add_argument("--weights-dir", type=Path, default=Path("/tmp/medinterp_umedpt"),
                    help="scratch folder of --release; must lie outside --out")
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
    ap.add_argument("--chexpert-fallback", type=Path,
                    help="root of the downsampled CheXpert copy, used only for images missing on Redivis")
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/medinterp_redivis"),
                    help="where Redivis files wait to be decoded; must not be inside --out")
    ap.add_argument("--fetch-workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    start = time.time()
    deadline = start + args.time_budget_hours * 3600
    if args.preprocess == "clean" and args.view is None:
        sys.exit("--preprocess clean needs --view (crop or squash, from the header pass)")
    if args.release:
        if args.weights_dir.resolve().is_relative_to(args.out.resolve()):
            sys.exit("--weights-dir must lie outside --out: UMedPT weights must not end up in the run's output")
        if args.weights or args.squeezer:
            sys.exit("--release replaces --weights and --squeezer")
        args.weights, args.squeezer = fetch_release(RELEASE_URL, args.weights_dir, RELEASE_ENCODER_SHA256,
                                                    RELEASE_SQUEEZER_SHA256)
    if args.encoder == "umedpt" and args.weights is None:
        sys.exit("--encoder umedpt needs --weights or --release")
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
        sources[dataset] = root if root == "redivis" else Path(root)
    if "redivis" in (str(v) for v in sources.values()):
        if args.preprocess != "clean":
            sys.exit("Redivis is the clean harvest's CheXpert source; the tap check uses the Kaggle copy")
        if args.scratch.resolve().is_relative_to(args.out.resolve()):
            sys.exit("--scratch must lie outside --out: CheXpert Plus files must not end up in the run's output")
    # RSNA's DICOMs need a JPEG decoder; without pylibjpeg pydicom falls back to another one whose output differs
    # slightly, and the thesis harvest used pylibjpeg (tap check, 2026-12-12). DICOM datasets therefore require it.
    decoders = {name: _version(name) for name in ("pydicom", "pylibjpeg", "pylibjpeg-libjpeg")}
    if set(args.datasets) & DICOM_DATASETS and None in (decoders["pylibjpeg"], decoders["pylibjpeg-libjpeg"]):
        sys.exit("DICOM datasets need pylibjpeg and pylibjpeg-libjpeg (push with --pip pylibjpeg --pip pylibjpeg-libjpeg)")
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    stage3_ids, mlp_ids = read_id_list(args.stage3_native_ids), read_id_list(args.mlp_ids)

    settings = {k: str(v) for k, v in vars(args).items()}
    settings.update({f"version_{k}": str(v) for k, v in decoders.items()})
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
        prefetch, names = None, None
        if root == "redivis":
            table = open_png_table()
            files = list_png_files(table)
            names = [files.get(chexpert_key(p)) for p in manifest["path"].iloc[:n]]
            missing = [manifest["path"].iloc[r] for r in range(n) if names[r] is None]
            if missing and args.chexpert_fallback is None:
                sys.exit(f"{len(missing)} CheXpert images are not on Redivis (first: {missing[0]}); "
                         "pass --chexpert-fallback <downsampled copy> to read them from there")
            (args.out / dataset).mkdir(parents=True, exist_ok=True)
            (args.out / dataset / "sources.json").write_text(json.dumps(
                {"redivis": n - len(missing), "fallback_root": str(args.chexpert_fallback), "fallback": missing},
                indent=1))
            prefetch = PrefetchedFiles(names, redivis_fetcher(table), args.scratch, args.fetch_workers)
            root = args.chexpert_fallback

        def load(row: int, dataset=dataset, root=root, manifest=manifest, prefetch=prefetch, names=names
                 ) -> torch.Tensor:
            image_id = f"{dataset}/{row}"
            if prefetch is not None and names[row] is not None:
                path = prefetch.get(row)
                try:
                    return clean_input(path, args.view, args.size, image_id)
                finally:
                    prefetch.release(row)
            path = source_path(dataset, manifest.iloc[row], root)
            if args.preprocess == "thesis":
                return thesis_input(path, THESIS_EPSILON.get(dataset, 0.0), image_id)
            return clean_input(path, args.view, args.size, image_id)

        try:
            done = harvest_dataset(tap, squeezer, rows, load, args.out / dataset, spec, args.device, deadline)
        finally:
            if prefetch is not None:
                prefetch.close()
        finished &= done
        if not done:
            break

    elapsed = (time.time() - start) / 3600
    state_path.write_text(json.dumps({"finished": finished, "elapsed_hours": elapsed}))
    print(f"finished={finished}; elapsed {elapsed:.2f} h on {args.device}")


if __name__ == "__main__":
    main()
