"""Hello run (build spec WP2a item 1): import the package and the harvest's dependencies on Kaggle, report the device,
and show where every image source is mounted, so that the header pass and the harvest get the right roots.

Writes ``<out>/hello.json``: package versions, GPU, the files found per known source (counts and two examples) and
the first levels of ``/kaggle/input``. Reads no image.

Run (Kaggle):  python scripts/kaggle_hello.py --out /kaggle/working
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import importlib
import json
from pathlib import Path

# File names that identify each source wherever Kaggle mounts it (build spec section 4).
MARKERS = {
    "chexpert": "train.csv",
    "rsna": "stage_2_train_labels.csv",
    "siim_covid": "train_image_level.csv",
    "tb": "shenzhen_metadata.csv",
    "harvest_ids": "chexpert.txt",
    "labels_split": "v1.csv",
}


def tree(root: Path, depth: int) -> list[str]:
    out = []
    for path in sorted(root.iterdir()) if root.exists() else []:
        out.append(str(path))
        if path.is_dir() and depth > 1:
            out.extend(tree(path, depth - 1)[:20])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report: dict = {"python": sys.version.split()[0], "modules": {}, "sources": {}}
    for name in ("torch", "torchvision", "numpy", "pandas", "sklearn", "pydicom", "pylibjpeg", "pyarrow", "PIL",
                 "safetensors", "redivis"):
        try:
            report["modules"][name] = getattr(importlib.import_module(name), "__version__", "present")
        except Exception as exc:  # noqa: BLE001
            report["modules"][name] = f"missing ({type(exc).__name__})"
    for name in ("medinterp.harvest", "medinterp.data.image_table", "medinterp.data.redivis_source",
                 "medinterp.encoders.umedpt", "medinterp.eval.further_measures"):
        try:
            importlib.import_module(name)
            report["modules"][name] = "ok"
        except Exception as exc:  # noqa: BLE001
            report["modules"][name] = f"failed: {exc}"
    import torch
    report["cuda"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for source, marker in MARKERS.items():
        hits = sorted(str(p.parent) for p in args.input.rglob(marker))
        report["sources"][source] = hits[:5]
    for folder in ("stage_2_train_images", "images"):
        hits = sorted(args.input.rglob(folder))[:3]
        report["sources"][f"dir:{folder}"] = [f"{h} ({sum(1 for _ in h.iterdir())} entries)" for h in hits]
    report["input_tree"] = tree(args.input, 2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hello.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "input_tree"}, indent=1))


if __name__ == "__main__":
    main()
