"""Header pass (build spec WP2a item 3, Kaggle CPU): read every harvested image's header, write the image table
``images.parquet``, the SIIM patient file for the final split, and ``header_report.json``.

The report holds the counts the notes need (sizes, MONOCHROME1, VOI LUT / window tags, bits, views, SIIM patients,
boxes the centred crop would drop) and the common view the rule of protocol section 2 selects. Until the final split
exists the table is built with the provisional split; rerun after ``make_splits.py --final`` to fill the final
``group_id`` and ``split`` (the headers are cached in ``headers.parquet``, so the rerun reads no image).

Run (Kaggle):  python scripts/build_image_table.py --ids-dir .../harvest_ids --label-dir .../labels \
                 --split-file .../v1.csv --source chexpert=<root> --source rsna=<root> --source siim_covid=<root> \
                 --source tb=<root> --out /kaggle/working/image_table
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

# Package import without relying on the editable-install .pth (see stage0_metrics.py).
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from medinterp.data.image_table import (DATASETS, build_image_table, header_report, manifests_from_ids,
                                        read_harvest_ids, source_path)
from medinterp.data.images import Header, read_header
from medinterp.runinfo import write_config


def parse_sources(values: list[str]) -> dict[str, Path]:
    out = {}
    for value in values:
        dataset, _, root = value.partition("=")
        if dataset not in DATASETS or not root:
            raise SystemExit(f"--source expects <dataset>=<root> with dataset in {DATASETS}, got {value!r}")
        out[dataset] = Path(root)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--split-file", type=Path, required=True)
    ap.add_argument("--source", action="append", default=[], help="<dataset>=<root of its Kaggle source>")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sources = parse_sources(args.source)
    manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
    cache = args.out / "headers.parquet"
    args.out.mkdir(parents=True, exist_ok=True)
    write_config(args.out, {k: str(v) for k, v in vars(args).items()}, Path(__file__).resolve().parents[1],
                 args.split_file)

    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        missing = [d for d in DATASETS if d not in sources]
        if missing:
            raise SystemExit(f"no --source for {missing}")
        records = []
        for dataset in DATASETS:
            root = sources[dataset]
            for row, (_, entry) in enumerate(manifests[dataset].iterrows()):
                path = source_path(dataset, entry, root)
                header = read_header(path, f"{dataset}/{row}")
                records.append({"dataset": dataset, "row": row, "source_path": str(path.relative_to(root)),
                                **asdict(header)})
                if row % 2000 == 0:
                    print(f"{dataset}: {row} / {len(manifests[dataset])}", flush=True)
        frame = pd.DataFrame(records)
        frame.to_parquet(cache, index=False)

    fields = list(Header.__dataclass_fields__)
    headers = {d: [Header(**{f: (None if pd.isna(v) else v) for f, v in zip(fields, r)})
                   for r in part[fields].itertuples(index=False)]
               for d, part in frame.groupby("dataset", sort=False)}
    for d in headers:
        for h in headers[d]:
            h.width, h.height = int(h.width), int(h.height)
    paths = {d: part["source_path"].tolist() for d, part in frame.groupby("dataset", sort=False)}
    split = pd.read_csv(args.split_file, dtype=str)
    table = build_image_table(manifests, headers, split, paths)
    table.to_parquet(args.out / "images.parquet", index=False)

    siim = table[table.dataset == "siim_covid"]
    pd.DataFrame({"image_id": siim["image_id"].str.removeprefix("siim_covid/"),
                  "patient_id": siim["dicom_patient_id"]}).to_csv(args.out / "siim_patients.csv", index=False)
    report = header_report(table, manifests)
    (args.out / "header_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
