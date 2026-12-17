"""Training-only extension of the clean harvest (protocol section 2, "Training data beyond the core images"; build spec
WP2a, "Extension harvest").

The extension adds frontal CheXpert images and NIH ChestX-ray14 images for SAE and reader training. It never holds a
core image, and no extension image may come from a patient of the core val or test split, so that nothing learned
from the extension has seen an evaluation patient. Image paths come from CheXpert's own ``train.csv`` and NIH's
``Data_Entry_2017.csv`` (public identifiers), never from CheXpert Plus files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CORE_EVAL_SPLITS = ("val", "test")
SHARD_SIZE = 25_000


def _chexpert_patient(path: pd.Series) -> pd.Series:
    """``CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg`` -> ``patient00001``."""
    return path.str.extract(r"(patient\d+)", expand=False)


def build_extension_list(chexpert_train: pd.DataFrame, nih_entries: pd.DataFrame, rsna_to_nih: pd.DataFrame,
                         split: pd.DataFrame, *, seed: int = 0, shard_size: int = SHARD_SIZE) -> pd.DataFrame:
    """Build the extension image list.

    Args:
        chexpert_train: CheXpert's ``train.csv`` (columns ``Path``, ``Frontal/Lateral``, ``AP/PA``).
        nih_entries: NIH's ``Data_Entry_2017.csv`` (columns ``Image Index``, ``Patient ID``, ``View Position``).
        rsna_to_nih: RSNA's official mapping (columns ``patientId``, ``nih_image_id``).
        split: the core split file (columns ``image_id``, ``dataset``, ``group_id``, ``split``).
        seed: seed of the order inside each source, so that the first shards are a random sample of the source.
        shard_size: images per shard (one Kaggle run each).

    Returns:
        One row per image: ``image_id`` (``chexpert_ext/<Path>`` or ``nih/<Image Index>``), ``source``
        (``chexpert`` or ``nih``), ``group_id`` (``chexpert/patientN`` or ``rsna/<8-digit NIH patient id>``, the
        same group key as the core split uses), ``path`` (the file as the source names it), ``view`` (AP / PA where
        recorded) and ``shard`` (``<source>-<k>``), in shard order.

    Raises:
        ValueError: if a core image or a patient of core val or test is left in the list (a bug, checked at the end).

    Linear in the sizes of the inputs.
    """
    eval_groups = set(split.loc[split["split"].isin(CORE_EVAL_SPLITS), "group_id"])

    # CheXpert: frontal images, minus core images, minus every image of a core val or test patient.
    cx = chexpert_train.loc[chexpert_train["Frontal/Lateral"] == "Frontal", ["Path", "AP/PA"]].copy()
    cx["group_id"] = "chexpert/" + _chexpert_patient(cx["Path"])
    core_cx = set(split.loc[split["dataset"] == "chexpert", "image_id"].str.removeprefix("chexpert/"))
    cx = cx[~cx["Path"].isin(core_cx) & ~cx["group_id"].isin(eval_groups)]
    cx = pd.DataFrame({"image_id": "chexpert_ext/" + cx["Path"], "source": "chexpert", "group_id": cx["group_id"],
                       "path": cx["Path"], "view": cx["AP/PA"].fillna("")})

    # NIH: the core RSNA images are NIH images, so they are removed, and RSNA's group key is the NIH patient id, so
    # every image of a core RSNA val or test patient is removed too.
    nih = nih_entries[["Image Index", "Patient ID", "View Position"]].copy()
    nih["group_id"] = "rsna/" + nih["Patient ID"].astype(int).map("{:08d}".format)
    core_rsna = set(split.loc[split["dataset"] == "rsna", "image_id"].str.removeprefix("rsna/"))
    core_nih_images = set(rsna_to_nih.loc[rsna_to_nih["patientId"].isin(core_rsna), "nih_image_id"])
    if len(core_nih_images) != len(core_rsna):
        raise ValueError(f"{len(core_rsna) - len(core_nih_images)} core RSNA images have no NIH image in the mapping")
    nih = nih[~nih["Image Index"].isin(core_nih_images) & ~nih["group_id"].isin(eval_groups)]
    nih = pd.DataFrame({"image_id": "nih/" + nih["Image Index"], "source": "nih", "group_id": nih["group_id"],
                        "path": nih["Image Index"], "view": nih["View Position"].fillna("")})

    parts = []
    for name, part in (("chexpert", cx), ("nih", nih)):
        part = part.sort_values("image_id").reset_index(drop=True)
        part = part.iloc[np.random.default_rng([seed, len(parts)]).permutation(len(part))].reset_index(drop=True)
        part["shard"] = [f"{name}-{i // shard_size}" for i in range(len(part))]
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)

    leaked_images = set(out["path"]) & (core_cx | core_nih_images)
    leaked_groups = set(out["group_id"]) & eval_groups
    if leaked_images or leaked_groups or out["image_id"].duplicated().any():
        raise ValueError(f"extension list leaks: {len(leaked_images)} core images, {len(leaked_groups)} eval patients")
    return out
