"""Harvest several encoders in one pass (build spec WP2b and WP2a "Extension harvest"; files in
``medinterp.harvest_multi``).

Two kinds of image list:
- **core** (``--ids-dir`` and ``--label-dir``): the core images of ``--datasets``, in the order of the UMedPT harvest,
  written to ``<out>/<encoder>/<dataset>/``;
- **extension** (``--extension-list`` and ``--shards``): the shards of ``data/splits/extension_v1.csv``, each written
  to ``<out>/<encoder>/<shard>/``, with ``<out>/<shard>.ids.csv`` naming the image of every row.

Every image is decoded once (``images.decode_clean``) and every encoder gets the common view at its own size.
CheXpert comes from Redivis (``--source chexpert=redivis``; needs ``REDIVIS_API_TOKEN``, so the run is started from
the Kaggle editor). In the core list, CheXpert images missing on Redivis are read from ``--chexpert-fallback`` (as in
the UMedPT harvest); in an extension shard they are left out of the shard and listed in ``<out>/<shard>.sources.json``.
A download that cannot be decoded is fetched again; an extension image whose file is damaged on Redivis itself is also
left out and listed there (``unreadable``), and removed from ``<shard>.ids.csv`` when the shard is finished, so that line
``i`` of that list is always the image at position ``i`` of the arrays.
NIH images are found under ``--source nih=<mount>`` (``images_NNN/images/<name>``).

Resumable; stops inside ``--time-budget-hours`` with ``STATE.json`` ``{"finished": false}`` and exit 0.

Run (Kaggle, core, three encoders and their random copies):
  python scripts/harvest_multi.py --encoders raddino txrv biomedclip raddino_random txrv_random biomedclip_random \
    --ids-dir .../harvest_ids --label-dir .../labels --source rsna=<mount> --datasets rsna --out /kaggle/working/h
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids, source_path
from medinterp.data.images import VIEWS, decode_clean
from medinterp.data.redivis_source import (PrefetchedFiles, chexpert_key, list_png_files, open_png_table,
                                           read_with_refetch, redivis_fetcher)
from medinterp.encoders.zoo import build_encoder
from medinterp.harvest_multi import harvest_multi
from medinterp.runinfo import write_config

sys.path.insert(0, str(_Path(__file__).resolve().parent))
from harvest import (DICOM_DATASETS, RELEASE_ENCODER_SHA256, RELEASE_SQUEEZER_SHA256, RELEASE_URL,  # noqa: E402
                     _version)
from export_umedpt_state import fetch_release  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def nih_index(root: Path) -> dict[str, Path]:
    """``{image name: path}`` of every NIH image under ``root`` (12 folders ``images_NNN/images``). Lists the folders
    only, never walks the whole mount."""
    index = {}
    for folder in sorted(root.glob("images_*/images")):
        for path in folder.iterdir():
            index[path.name] = path
    if not index:
        raise FileNotFoundError(f"no NIH images under {root}/images_*/images")
    return index


def image_lists(args) -> list[tuple[str, str, pd.DataFrame]]:
    """``(name, source dataset, table)`` per list to harvest; ``table`` has ``image_id`` and ``path`` (or the core
    manifest's columns) in harvest order."""
    if args.extension_list is not None:
        ext = pd.read_csv(args.extension_list, dtype=str)
        out = []
        for shard in args.shards:
            part = ext[ext["shard"] == shard].reset_index(drop=True)
            if part.empty:
                sys.exit(f"shard {shard} is not in {args.extension_list}")
            out.append((shard, part["source"].iloc[0], part))
        return out
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    return [(d, d, manifests[d]) for d in args.datasets]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", nargs="+", required=True)
    ap.add_argument("--release", action="store_true", help="download the UMedPT release (needed for umedpt)")
    ap.add_argument("--weights-dir", type=Path, default=Path("/tmp/medinterp_umedpt"))
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--view", choices=VIEWS, default="crop")
    ap.add_argument("--ids-dir", type=Path)
    ap.add_argument("--label-dir", type=Path)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--extension-list", type=Path)
    ap.add_argument("--shards", nargs="+", default=[])
    ap.add_argument("--source", action="append", default=[], help="<dataset>=<root>; chexpert=redivis")
    ap.add_argument("--chexpert-fallback", type=Path)
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/medinterp_redivis"))
    ap.add_argument("--fetch-workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--time-budget-hours", type=float, default=11.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    start = time.time()
    deadline = start + args.time_budget_hours * 3600
    if (args.extension_list is None) == (args.ids_dir is None):
        sys.exit("give either --ids-dir/--label-dir (core) or --extension-list/--shards (extension)")
    state_path = args.out / "STATE.json"
    if state_path.exists() and json.loads(state_path.read_text()).get("finished"):
        print(f"{args.out} is finished; nothing to do")
        return
    sources = {}
    for value in args.source:
        dataset, _, root = value.partition("=")
        sources[dataset] = root if root == "redivis" else Path(root)
    if sources.get("chexpert") == "redivis" and args.scratch.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--scratch must lie outside --out: CheXpert Plus files must not end up in the run's output")

    umedpt_weights = None
    if any(name.startswith("umedpt") and not name.endswith("_random") for name in args.encoders):
        if not args.release:
            sys.exit("trained UMedPT needs --release")
        if args.weights_dir.resolve().is_relative_to(args.out.resolve()):
            sys.exit("--weights-dir must lie outside --out")
        umedpt_weights, _ = fetch_release(RELEASE_URL, args.weights_dir, RELEASE_ENCODER_SHA256,
                                          RELEASE_SQUEEZER_SHA256)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    # Each encoder is built under its own seed call, so a random copy does not depend on the encoders before it.
    encoders = [build_encoder(name, umedpt_weights, args.init_seed) for name in args.encoders]

    lists = image_lists(args)
    decoders = {name: _version(name) for name in ("pydicom", "pylibjpeg", "pylibjpeg-libjpeg")}
    if {source for _, source, _ in lists} & DICOM_DATASETS and None in (decoders["pylibjpeg"],
                                                                       decoders["pylibjpeg-libjpeg"]):
        sys.exit("DICOM datasets need pylibjpeg and pylibjpeg-libjpeg")
    settings = {k: str(v) for k, v in vars(args).items()}
    settings.update({f"version_{k}": str(v) for k, v in decoders.items()})
    settings.update({f"version_{k}": str(_version(k)) for k in ("torch", "transformers", "torchxrayvision",
                                                                "open_clip_torch")})
    write_config(args.out, settings, REPO)

    png_files = None
    finished = True
    for name, source, table in lists:
        if source not in sources:
            sys.exit(f"no --source for {source}")
        root = sources[source]
        prefetch, names = None, None
        if source == "chexpert" and root == "redivis":
            if png_files is None:
                png_files = list_png_files(open_png_table())
            paths = table["path"].tolist()
            names = [png_files.get(chexpert_key(p)) for p in paths]
            missing = [p for p, f in zip(paths, names) if f is None]
            if args.extension_list is not None and missing:
                keep = [f is not None for f in names]
                table, names = table[keep].reset_index(drop=True), [f for f in names if f is not None]
            elif missing and args.chexpert_fallback is None:
                sys.exit(f"{len(missing)} CheXpert images are not on Redivis; pass --chexpert-fallback")
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.sources.json").write_text(json.dumps(
                {"redivis": sum(f is not None for f in names), "missing": missing,
                 "missing_handling": "dropped" if args.extension_list is not None else "fallback"}, indent=1))
            prefetch = PrefetchedFiles(names, redivis_fetcher(open_png_table()), args.scratch, args.fetch_workers)
        nih = nih_index(root) if source == "nih" else None
        n = len(table) if args.limit is None else min(args.limit, len(table))
        if args.extension_list is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            table.iloc[:n][["image_id", "path"]].to_csv(args.out / f"{name}.ids.csv", index=False)

        def load(row: int, table=table, root=root, source=source, prefetch=prefetch, names=names,
                 nih=nih, name=name) -> np.ndarray:
            image_id = f"{name}/{row}"
            if prefetch is not None and names[row] is not None:
                try:
                    return read_with_refetch(prefetch, row, lambda path: decode_clean(path, image_id))
                finally:
                    prefetch.release(row)
            if source == "nih":
                return decode_clean(nih[table["path"].iloc[row]], image_id)
            fallback = args.chexpert_fallback if source == "chexpert" else root
            return decode_clean(source_path(source, table.iloc[row], fallback), image_id)

        try:
            done = harvest_multi(encoders, np.arange(n), load, args.out, name, view=args.view,
                                 batch_size=args.batch_size, device=args.device, deadline=deadline,
                                 drop_unreadable=args.extension_list is not None,
                                 log=lambda m: print(m, flush=True))
        finally:
            if prefetch is not None:
                prefetch.close()
        unreadable = json.loads((args.out / f"{name}.progress.json").read_text()).get("unreadable", []) if done else []
        if unreadable:
            sources_path = args.out / f"{name}.sources.json"
            record = json.loads(sources_path.read_text()) if sources_path.exists() else {}
            record["unreadable"] = [table["path"].iloc[row] for row in unreadable]
            sources_path.write_text(json.dumps(record, indent=1))
            table.iloc[:n].drop(index=unreadable)[["image_id", "path"]].to_csv(args.out / f"{name}.ids.csv", index=False)
        finished &= done
        if not done:
            break

    elapsed = (time.time() - start) / 3600
    state_path.write_text(json.dumps({"finished": finished, "elapsed_hours": elapsed}))
    print(f"finished={finished}; elapsed {elapsed:.2f} h on {args.device}", flush=True)


if __name__ == "__main__":
    main()
