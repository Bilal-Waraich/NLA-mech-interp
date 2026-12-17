import pandas as pd
import pytest

from medinterp.data.extension import build_extension_list

CX = "CheXpert-v1.0-small/train/{p}/study1/view1_{v}.jpg"


def inputs():
    chexpert = pd.DataFrame({
        "Path": [CX.format(p="patient00001", v="frontal"), CX.format(p="patient00002", v="frontal"),
                 CX.format(p="patient00003", v="frontal"), CX.format(p="patient00003", v="lateral"),
                 CX.format(p="patient00004", v="frontal"), "CheXpert-v1.0-small/train/patient00001/study2/view1_frontal.jpg"],
        "Frontal/Lateral": ["Frontal", "Frontal", "Frontal", "Lateral", "Frontal", "Frontal"],
        "AP/PA": ["AP", "PA", "AP", None, "AP", "PA"]})
    nih = pd.DataFrame({"Image Index": ["00000001_000.png", "00000001_001.png", "00000002_000.png",
                                        "00000003_000.png", "00000004_000.png"],
                        "Patient ID": [1, 1, 2, 3, 4], "View Position": ["PA", "AP", "PA", "PA", "AP"]})
    rsna_to_nih = pd.DataFrame({"patientId": ["r1", "r2", "r3"],
                                "nih_image_id": ["00000001_000.png", "00000002_000.png", "00000004_000.png"]})
    split = pd.DataFrame({
        "image_id": ["chexpert/" + CX.format(p="patient00001", v="frontal"),
                     "chexpert/" + CX.format(p="patient00002", v="frontal"), "rsna/r1", "rsna/r2"],
        "dataset": ["chexpert", "chexpert", "rsna", "rsna"],
        "group_id": ["chexpert/patient00001", "chexpert/patient00002", "rsna/00000001", "rsna/00000002"],
        "split": ["train", "test", "train", "val"]})
    return chexpert, nih, rsna_to_nih, split


def test_core_images_and_eval_patients_are_left_out():
    chexpert, nih, rsna_to_nih, split = inputs()
    split = split[split["image_id"] != "rsna/r3"]
    # r3 is not a core image, so 00000004_000.png stays; add it to the core as a train image to check removal.
    split = pd.concat([split, pd.DataFrame({"image_id": ["rsna/r3"], "dataset": ["rsna"],
                                            "group_id": ["rsna/00000004"], "split": ["train"]})])
    out = build_extension_list(chexpert, nih, rsna_to_nih, split, shard_size=2)
    cx = set(out.loc[out.source == "chexpert", "path"])
    # patient00001's core image is train: its other image stays, the core image goes; patient00002 is a test patient;
    # lateral images are dropped.
    assert cx == {"CheXpert-v1.0-small/train/patient00001/study2/view1_frontal.jpg",
                  CX.format(p="patient00003", v="frontal"), CX.format(p="patient00004", v="frontal")}
    # 00000001_000 and 00000004_000 are core RSNA images; patient 2 is a val patient; patient 1's other image stays.
    assert set(out.loc[out.source == "nih", "path"]) == {"00000001_001.png", "00000003_000.png"}
    assert set(out["shard"]) == {"chexpert-0", "chexpert-1", "nih-0"}
    assert out.loc[out.path == "00000003_000.png", "group_id"].item() == "rsna/00000003"


def test_the_order_is_reproducible_and_seeded():
    a = build_extension_list(*inputs(), seed=0)
    b = build_extension_list(*inputs(), seed=0)
    pd.testing.assert_frame_equal(a, b)


def test_a_core_rsna_image_missing_from_the_mapping_is_an_error():
    chexpert, nih, rsna_to_nih, split = inputs()
    with pytest.raises(ValueError):
        build_extension_list(chexpert, nih, rsna_to_nih[rsna_to_nih.patientId != "r1"], split)
