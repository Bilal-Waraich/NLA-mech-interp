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
import os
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


# Folders that hold the images themselves: counted, never walked (a full walk of /kaggle/input visits about 300,000
# files on a slow network file system and took hours on 2026-12-10).
IMAGE_DIRS = {"train", "test", "valid", "images", "stage_2_train_images", "stage_2_test_images"}


def shallow_walk(root: Path, max_depth: int = 4) -> tuple[dict[str, list[str]], dict[str, int], list[str]]:
    """One walk of ``root`` down to ``max_depth`` that does not enter image folders.

    Returns the folders holding each marker file, the entry count of every image folder met, and the folders seen.
    Complexity: proportional to the non-image entries above ``max_depth``.
    """
    found: dict[str, list[str]] = {k: [] for k in MARKERS}
    image_dirs: dict[str, int] = {}
    seen: list[str] = []
    base = len(root.parts)
    for current, dirs, files in os.walk(root):
        depth = len(Path(current).parts) - base
        seen.append(current)
        for source, marker in MARKERS.items():
            if marker in files:
                found[source].append(current)
        keep = []
        for d in dirs:
            if d in IMAGE_DIRS:
                image_dirs[os.path.join(current, d)] = sum(1 for _ in os.scandir(os.path.join(current, d)))
            elif depth < max_depth:
                keep.append(d)
        dirs[:] = sorted(keep)
    return found, image_dirs, seen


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
    found, image_dirs, seen = shallow_walk(args.input)
    report["sources"] = {k: v[:5] for k, v in found.items()}
    report["image_dirs"] = image_dirs
    report["input_tree"] = seen[:200]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hello.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "input_tree"}, indent=1))


if __name__ == "__main__":
    main()
