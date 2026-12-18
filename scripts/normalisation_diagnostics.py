"""Normalisation diagnostics per encoder (protocol section 2; build spec WP2b) on the core harvest, before any SAE.

Reads ``<harvest>/<encoder>/<dataset>/tokens.npy`` (pooled 7 x 7 tokens, the layout of ``harvest_multi.py``; for
UMedPT give ``--harvest-for umedpt=<root>`` with the layout of ``harvest.py``), the split table and the harvest
ids. Uses train images only. Besides the mean-centred tokens, the share of latents dead at initialisation is also
measured with the geometric median as centre and on whitened tokens (``dead_at_init_by_centre``), so the choice
between mean and median and the low-rank exception of Simon et al. (2026) can be judged side by side. Writes ``<out>/<encoder>.json`` and ``<out>/<encoder>.median.npy``.

Run (Kaggle CPU):
  python scripts/normalisation_diagnostics.py --harvest <root> --encoders raddino txrv biomedclip \
    --ids-dir .../harvest_ids --label-dir .../labels --split .../splits/v1.csv --settings 1024:8 1024:16 \
    1024:32 4096:32 --out /kaggle/working/diag
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from medinterp.data.harvest_reader import HarvestActivations
from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids
from medinterp.data.splits import split_masks
from medinterp.eval.normalisation_diagnostics import dead_at_init, diagnostics
from medinterp.runinfo import write_config

REPO = Path(__file__).resolve().parents[1]


def merged_root(encoder: str, harvests: list[Path], datasets: list[str], merge_dir: Path) -> Path:
    """A folder ``<merge_dir>/<encoder>`` with one link per dataset to the first harvest root that holds it, so the
    reader sees one root. Exits naming the dataset if no root holds it."""
    out = merge_dir / encoder
    out.mkdir(parents=True, exist_ok=True)
    for d in datasets:
        hits = [h / encoder / d for h in harvests if (h / encoder / d / "tokens.npy").exists()]
        if not hits:
            sys.exit(f"{encoder}/{d}: tokens.npy in none of {[str(h) for h in harvests]}")
        link = out / d
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(hits[0].resolve(), target_is_directory=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", type=Path, action="append", default=[],
                    help="root holding <encoder>/<dataset>/tokens.npy; repeat when the datasets of one encoder sit "
                         "in several run outputs")
    ap.add_argument("--merge-dir", type=Path, default=Path("/tmp/medinterp_merged"),
                    help="where the per-encoder folders of links are made")
    ap.add_argument("--harvest-for", action="append", default=[], help="<encoder>=<root of <dataset>/tokens.npy>")
    ap.add_argument("--encoders", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--settings", nargs="+", required=True, help="<n_latents>:<k> of the untrained SAEs")
    ap.add_argument("--sample-per-dataset", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-images", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    roots = {e: (merged_root(e, args.harvest, args.datasets, args.merge_dir) if args.harvest else None)
             for e in args.encoders}
    for value in args.harvest_for:
        enc, _, root = value.partition("=")
        roots[enc] = Path(root)
    missing = [e for e, r in roots.items() if r is None]
    if missing:
        sys.exit(f"no harvest root for {missing}")
    settings = [tuple(int(v) for v in s.split(":")) for s in args.settings]
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    masks = split_masks(pd.read_csv(args.split, dtype=str), {d: manifests[d] for d in args.datasets})
    args.out.mkdir(parents=True, exist_ok=True)
    write_config(args.out, {k: str(v) for k, v in vars(args).items()}, REPO, split_file=args.split)

    for enc in args.encoders:
        reader = HarvestActivations(roots[enc], masks, "balanced_global", datasets=args.datasets,
                                    chunk_images=args.chunk_images)
        train = {d: np.flatnonzero(masks[d]["train"]) for d in args.datasets}

        def source(d, reader=reader, train=train):
            return lambda: reader._raw_chunks(d, train[d], args.chunk_images)

        def normalised(reader=reader, train=train):
            for d in args.datasets:
                for i in range(0, train[d].size, args.chunk_images):
                    yield reader.tokens(d, train[d][i:i + args.chunk_images])

        out = diagnostics({d: source(d) for d in args.datasets}, normalised, settings,
                          args.sample_per_dataset, args.seed)
        median = out.pop("geometric_median")
        np.save(args.out / f"{enc}.median.npy", median)
        by_centre = {"mean": out["dead_at_init"]}
        for label, variant in (("median", HarvestActivations(roots[enc], masks, "balanced_global",
                                                              datasets=args.datasets, chunk_images=args.chunk_images,
                                                              centre=median.astype(np.float64))),
                               ("whitened", HarvestActivations(roots[enc], masks, "whitened", datasets=args.datasets,
                                                               chunk_images=args.chunk_images))):
            def chunks(variant=variant, train=train):
                for d in args.datasets:
                    for i in range(0, train[d].size, args.chunk_images):
                        yield variant.tokens(d, train[d][i:i + args.chunk_images])
            by_centre[label] = dead_at_init(chunks(), reader.d_model, settings, args.seed)
        out["dead_at_init_by_centre"] = by_centre
        out.update({"encoder": enc, "d_model": reader.d_model, "scale": reader.stats["scale"]})
        (args.out / f"{enc}.json").write_text(json.dumps(out, indent=1))
        print(f"{enc}: gamma {out['gamma']:.3f}, participation ratio {out['participation_ratio']:.1f}, "
              f"effective rank {out['effective_rank']:.1f} (eigenvalues {out['effective_rank_eigen']:.1f}), "
              f"mean/median {out['mean_median']}, median distance {out['median_distance_in_spread']:.3f}, "
              f"dead at init by centre {by_centre}", flush=True)


if __name__ == "__main__":
    main()
