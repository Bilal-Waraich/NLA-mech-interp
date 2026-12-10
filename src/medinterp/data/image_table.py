"""The image table ``data/images.parquet`` (build spec section 3.1) and the header-pass report (WP2a item 3).

Identities and row order come from ``data/harvest_ids/<dataset>.txt`` (written by ``scripts/export_thesis_ids.py``
from the archived harvest), so the table can be built where the archive is absent (Kaggle). Labels come from the
public label files through ``manifests.py``; the columns that need the image files (size, DICOM fields, SIIM
``PatientID``) come from a header pass over the sources.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .boxes import crop_boxes
from .images import Header
from .labels import opacity_labels
from .manifests import CHEXPERT_LABELS, SIIM_STUDY_LABELS, build_manifests
from .splits import image_ids

DATASETS = ("chexpert", "rsna", "siim_covid", "tb")
EXPECTED_IMAGES = {"chexpert": 10_000, "rsna": 10_000, "siim_covid": 6_334, "tb": 662}

# The rule of protocol section 2 (2026-11-25) for choosing between the two common views.
SQUASH_IF_DROPPED_SHARE_ABOVE = 0.05


def read_harvest_ids(ids_dir: Path) -> dict[str, list[str]]:
    """Native ids per dataset in harvest row order (CheXpert: the ``Path`` of ``train.csv``; others: stems).

    Raises ValueError if a file is missing or a count differs from the thesis harvest.
    """
    out = {}
    for dataset in DATASETS:
        path = ids_dir / f"{dataset}.txt"
        if not path.exists():
            raise ValueError(f"missing {path}; run scripts/export_thesis_ids.py")
        ids = path.read_text().splitlines()
        if len(ids) != EXPECTED_IMAGES[dataset]:
            raise ValueError(f"{dataset}: {len(ids)} ids, expected {EXPECTED_IMAGES[dataset]}")
        out[dataset] = ids
    return out


def manifests_from_ids(ids: dict[str, list[str]], label_dir: Path) -> dict[str, pd.DataFrame]:
    """``build_manifests`` without the archive: the stems come from the id files.

    Raises ValueError if the replayed CheXpert selection does not give the CheXpert ids in the same order.
    """
    stems = {d: ids[d] for d in ("rsna", "siim_covid", "tb")}
    manifests = build_manifests(SimpleNamespace(image_stems=stems), label_dir)
    if manifests["chexpert"]["path"].tolist() != ids["chexpert"]:
        raise ValueError("replayed CheXpert selection differs from data/harvest_ids/chexpert.txt")
    return manifests


def source_path(dataset: str, manifest_row: pd.Series, root: Path) -> Path:
    """Path of an image inside its Kaggle source (build spec section 4, "Data sources on Kaggle").

    CheXpert's ``Path`` starts with the release folder (``CheXpert-v1.0-small/``); a source mounted one level
    lower is accepted. SIIM files sit under ``train/<study>/<series>/<image>.dcm`` and the series is not in the
    label files, so it is found by a glob. Raises FileNotFoundError naming the image if no file exists.
    """
    if dataset == "chexpert":
        rel = Path(manifest_row["path"])
        candidates = [root / rel, root / Path(*rel.parts[1:])]
    elif dataset == "rsna":
        candidates = [root / "stage_2_train_images" / f"{manifest_row['stem']}.dcm"]
    elif dataset == "siim_covid":
        candidates = sorted(root.glob(f"train/{manifest_row['StudyInstanceUID']}/*/{manifest_row['stem']}.dcm"))
    elif dataset == "tb":
        candidates = [root / "images" / "images" / f"{manifest_row['stem']}.png",
                      root / "images" / f"{manifest_row['stem']}.png"]
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{dataset}/{manifest_row.get('stem', manifest_row.get('path'))}: no file under {root}")


def _xywh(boxes: list) -> list[list[float]]:
    return [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]


def build_image_table(manifests: dict[str, pd.DataFrame], headers: dict[str, list[Header]],
                      split_table: pd.DataFrame, source_paths: dict[str, list[str]]) -> pd.DataFrame:
    """One row per image with the columns of build spec section 3.1, in dataset and row order.

    Parameters:
      headers       per dataset, one ``Header`` per manifest row
      split_table   the split file (``image_id, dataset, group_id, split``)
      source_paths  per dataset, each image's path relative to its source root
    Raises ValueError if lengths differ or an image is missing from the split file.
    """
    ids = image_ids(manifests)
    opacity = opacity_labels(manifests)
    split = split_table.set_index("image_id")
    parts = []
    for dataset in DATASETS:
        man, head = manifests[dataset], headers[dataset]
        if len(head) != len(man) or len(source_paths[dataset]) != len(man):
            raise ValueError(f"{dataset}: {len(man)} manifest rows, {len(head)} headers, "
                             f"{len(source_paths[dataset])} paths")
        frame = pd.DataFrame([asdict(h) for h in head])
        part = pd.DataFrame({
            "image_id": ids[dataset].to_numpy(), "dataset": dataset, "row": np.arange(len(man)),
            "source_path": source_paths[dataset], "opacity": opacity.get(dataset, np.full(len(man), np.nan)),
            "thesis_group": man["group"].to_numpy(),
            "width": frame["width"], "height": frame["height"],
            "photometric": frame["photometric"], "bits": frame["bits_stored"],
            "has_voi_lut": frame["has_voi_lut"], "has_window": frame["has_window"],
            "dicom_patient_id": frame["patient_id"],
        })
        missing = ~part["image_id"].isin(split.index)
        if missing.any():
            raise ValueError(f"{dataset}: {int(missing.sum())} images missing from the split file")
        part["group_id"] = part["image_id"].map(split["group_id"])
        part["split"] = part["image_id"].map(split["split"])
        boxes = man["boxes_xyxy_px"] if "boxes_xyxy_px" in man else pd.Series([[]] * len(man))
        part["boxes"] = [_xywh(b) for b in boxes]
        if dataset == "chexpert":
            for label in CHEXPERT_LABELS:
                part[label] = man[label].to_numpy()
            part["view"] = "PA"  # the harvest selected Frontal + PA rows only (manifests.py)
            part["sex"], part["age"] = man["sex"].to_numpy(), man["age"].astype(str).to_numpy()
        else:
            part["view"], part["sex"], part["age"] = frame["view"], frame["sex"], frame["age"]
        if dataset == "rsna":
            part["rsna_target"], part["rsna_class"] = man["target"].to_numpy(), man["detailed_class"].to_numpy()
        if dataset == "siim_covid":
            part["siim_study"] = man["StudyInstanceUID"].to_numpy()
            for label in SIIM_STUDY_LABELS:
                part[label] = man[label].to_numpy()
        if dataset == "tb":
            part["tb"] = man["tb"].to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def header_report(table: pd.DataFrame, manifests: dict[str, pd.DataFrame]) -> dict:
    """The counts WP2a item 3 asks for, per dataset, and which common view protocol section 2 selects.

    Dropped boxes are counted with ``boxes.crop_boxes`` on the original sizes. The view is ``squash`` if any
    dataset with boxes loses a larger share of its boxes than ``SQUASH_IF_DROPPED_SHARE_ABOVE``, else ``crop``.
    """
    report: dict = {"datasets": {}}
    any_over = False
    for dataset, part in table.groupby("dataset", sort=False):
        short = np.minimum(part["width"], part["height"])
        entry = {
            "n_images": int(len(part)),
            "width": {"min": int(part["width"].min()), "median": float(part["width"].median()),
                      "max": int(part["width"].max())},
            "height": {"min": int(part["height"].min()), "median": float(part["height"].median()),
                       "max": int(part["height"].max())},
            "short_side_below_512": int((short < 512).sum()),
            "square_images": int((part["width"] == part["height"]).sum()),
            "photometric": {str(k): int(v) for k, v in part["photometric"].value_counts(dropna=False).items()},
            "bits_stored": {str(k): int(v) for k, v in part["bits"].value_counts(dropna=False).items()},
            "with_voi_lut": int(part["has_voi_lut"].fillna(False).astype(bool).sum()),
            "with_window": int(part["has_window"].fillna(False).astype(bool).sum()),
            "views": {str(k): int(v) for k, v in part["view"].value_counts(dropna=False).items()},
        }
        man = manifests[dataset]
        if "boxes_xyxy_px" in man:
            n_boxes = dropped = 0
            for boxes, width, height in zip(man["boxes_xyxy_px"], part["width"], part["height"]):
                n_boxes += len(boxes)
                dropped += crop_boxes(list(boxes), int(width), int(height))[1]
            share = dropped / n_boxes if n_boxes else 0.0
            entry["boxes"] = {"n": n_boxes, "dropped_by_crop": dropped, "dropped_share": share}
            any_over |= share > SQUASH_IF_DROPPED_SHARE_ABOVE
        if dataset == "siim_covid":
            patients = part["dicom_patient_id"].fillna("")
            counts = patients[patients != ""].value_counts()
            entry["patients"] = {"n": int(counts.size), "with_more_than_one_image": int((counts > 1).sum()),
                                 "images_without_patient_id": int((patients == "").sum())}
        report["datasets"][dataset] = entry
    report["common_view"] = "squash" if any_over else "crop"
    return report
