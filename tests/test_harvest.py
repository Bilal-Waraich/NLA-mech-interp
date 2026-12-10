"""WP2a: common view and boxes, decoding, UMedPT taps, the resumable harvest, the image table."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pydicom = pytest.importorskip("pydicom")
pytest.importorskip("torchvision")

from medinterp.data.boxes import SquareCrop, crop_boxes, squash_boxes  # noqa: E402
from medinterp.data.image_table import (DATASETS, header_report, manifests_from_ids,  # noqa: E402
                                        read_harvest_ids, source_path)
from medinterp.data.images import (ImageReadError, common_view, decode_clean, read_header,  # noqa: E402
                                   thesis_input)
from medinterp.encoders.umedpt import Squeezer, UMedPTTap, build_swin, load_squeezer, pool_grid  # noqa: E402
from medinterp.harvest import (HarvestSpec, harvest_dataset, stage3_native_selection,  # noqa: E402
                               stage3_positions, tap_agreement)

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = REPO / "data/weights/umedpt_encoder_1.0.4_swin_v2_b.safetensors"
SQUEEZER_PT = REPO / "archive/BscThesis-BilalWaraich/Code/sparse-auto-encoder-private/encoder-1.0.4.pt/squeezer.pt"


# ---------- common view and boxes ----------

def test_crop_is_centred_square_and_keeps_inside_boxes_in_crop_coordinates():
    crop = SquareCrop.centred(300, 200)
    assert (crop.x0, crop.y0, crop.side) == (50, 0, 200)
    kept, dropped = crop_boxes([(60, 10, 100, 50)], 300, 200)
    assert dropped == 0 and kept == [(10, 10, 50, 50)]
    kept, _ = crop_boxes([(60, 10, 100, 50)], 300, 200, out_size=100)
    assert kept == [(5, 5, 25, 25)]


def test_box_with_less_than_half_inside_is_dropped_and_half_is_kept():
    # Crop of a 300 x 200 image spans x in [50, 250).
    assert crop_boxes([(0, 0, 60, 10)], 300, 200)[1] == 1     # 10 of 60 px inside
    kept, dropped = crop_boxes([(30, 0, 70, 10)], 300, 200)   # exactly half inside
    assert dropped == 0 and kept == [(0, 0, 20, 10)]
    assert crop_boxes([(10, 10, 10, 20)], 300, 200)[1] == 1   # zero area


def test_square_image_drops_nothing_and_squash_scales_axes_separately():
    assert crop_boxes([(0, 0, 1024, 1024)], 1024, 1024)[1] == 0
    assert squash_boxes([(0, 0, 100, 50)], 200, 100, 50) == [(0, 0, 25, 25)]


def test_common_view_crop_takes_the_crop_window():
    grey = np.zeros((40, 60), dtype=np.float32)
    grey[:, 10:50] = 1.0  # exactly the centred 40 x 40 window
    out = common_view(grey, "crop", size=20)
    assert out.shape == (3, 20, 20) and torch.allclose(out, torch.ones_like(out), atol=1e-5)
    squashed = common_view(grey, "squash", size=20)
    assert squashed.min() >= 0 and squashed.max() <= 1 and squashed[0, :, 0].max() < 0.5
    with pytest.raises(ValueError):
        common_view(grey, "pad")


# ---------- decoding ----------

def write_dicom(path: Path, pixels: np.ndarray, photometric: str = "MONOCHROME2", window=None, **tags) -> Path:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelRepresentation = 0
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    for key, value in tags.items():
        setattr(ds, key, value)
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_clean_decoding_inverts_monochrome1_and_applies_the_window(tmp_path):
    ramp = np.tile(np.arange(0, 4000, 1000, dtype=np.uint16), (4, 1))  # columns 0, 1000, 2000, 3000
    mono2 = decode_clean(write_dicom(tmp_path / "a.dcm", ramp))
    mono1 = decode_clean(write_dicom(tmp_path / "b.dcm", ramp, "MONOCHROME1"))
    assert np.allclose(mono2[0], [0, 1 / 3, 2 / 3, 1]) and np.allclose(mono1, 1 - mono2)
    # A window of [1000, 2000] saturates the two outer columns on each side.
    windowed = decode_clean(write_dicom(tmp_path / "c.dcm", ramp, window=(1500, 1000)))
    assert windowed[0, 0] == windowed[0, 1] == 0 and windowed[0, 2] == windowed[0, 3] == 1


def test_thesis_input_equals_the_thesis_siim_loader(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 4096, size=(300, 260)).astype(np.uint16)
    path = write_dicom(tmp_path / "t.dcm", pixels, "MONOCHROME1")
    # The thesis SIIM loader (archive siim_covid_dataset._load_image), line by line.
    arr = pydicom.dcmread(str(path)).pixel_array.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo + 1e-8)
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="L").resize((224, 224), Image.LANCZOS)
    expected = torch.from_numpy(np.array(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    assert torch.equal(thesis_input(path, 1e-8), expected)  # no inversion, 8-bit truncation, LANCZOS


def test_header_reads_dicom_fields_and_png_size_and_names_unreadable_files(tmp_path):
    path = write_dicom(tmp_path / "h.dcm", np.zeros((6, 8)), window=(1, 2), PatientID="p1", ViewPosition="PA")
    head = read_header(path)
    assert (head.width, head.height, head.patient_id, head.view, head.has_window, head.has_voi_lut) == \
        (8, 6, "p1", "PA", True, False)
    from PIL import Image
    Image.fromarray(np.zeros((5, 7), dtype=np.uint8)).save(tmp_path / "x.png")
    assert (read_header(tmp_path / "x.png").width, read_header(tmp_path / "x.png").height) == (7, 5)
    with pytest.raises(ImageReadError, match="rsna/3"):
        read_header(tmp_path / "missing.dcm", "rsna/3")


# ---------- UMedPT taps ----------

@pytest.fixture(scope="module")
def random_tap():
    torch.manual_seed(0)
    return UMedPTTap(build_swin(None))


def test_taps_have_the_model_shapes_and_stage4_follows_from_stage3(random_tap):
    x = torch.rand(1, 3, 512, 512)
    taps = random_tap(x, record_mlp=True)
    assert taps.stage3.shape == (1, 32, 32, 512) and taps.stage4.shape == (1, 16, 16, 1024)
    assert [h.shape for h in taps.mlp_hidden] == [(1, 16, 16, 4096)] * 2
    with torch.no_grad():
        again = random_tap.features[7](random_tap.features[6](taps.stage3))
    assert torch.equal(again, taps.stage4)
    assert pool_grid(taps.stage4).shape == (1, 49, 1024)
    assert random_tap(x).mlp_hidden == []  # hooks are removed after a recording pass


def test_pool_grid_is_identity_at_224_and_row_major(random_tap):
    stage4 = random_tap(torch.rand(2, 3, 224, 224)).stage4
    assert torch.allclose(pool_grid(stage4), stage4.reshape(2, 49, 1024))


@pytest.mark.skipif(not WEIGHTS.exists(), reason="exported UMedPT weights not present")
def test_exported_weights_fit_swin_v2_b():
    from safetensors.torch import load_file
    state = load_file(str(WEIGHTS))
    model = build_swin(WEIGHTS)  # raises if anything but norm.* / head.* stays unloaded
    assert len(state) == 445 and sum(v.numel() for v in state.values()) == 87_012_904
    assert torch.equal(model.state_dict()["features.7.1.mlp.0.weight"], state["features.7.1.mlp.0.weight"])


def test_squeezer_matches_its_formula_and_loads_from_safetensors(tmp_path):
    from safetensors.torch import save_file
    torch.manual_seed(1)
    squeezer = Squeezer()
    x = torch.randn(2, 1024, 4, 4)
    manual = torch.nn.functional.gelu(torch.nn.functional.group_norm(
        torch.nn.functional.conv2d(x, squeezer.conv.weight, squeezer.conv.bias), 1,
        squeezer.norm.weight, squeezer.norm.bias)).mean(dim=(2, 3))
    assert torch.allclose(squeezer(x), manual, atol=1e-6)
    save_file({k: v.contiguous() for k, v in squeezer.state_dict().items()}, str(tmp_path / "s.safetensors"))
    assert torch.allclose(load_squeezer(tmp_path / "s.safetensors")(x), manual, atol=1e-6)


@pytest.mark.skipif(not SQUEEZER_PT.exists(), reason="archived squeezer.pt not present")
def test_released_squeezer_exports_as_groupnorm_512(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    from export_umedpt_state import export_squeezer
    export_squeezer(str(SQUEEZER_PT), str(tmp_path / "sq.safetensors"))
    squeezer = load_squeezer(tmp_path / "sq.safetensors")
    assert squeezer.conv.in_channels == 1024 and squeezer.conv.out_channels == 512


# ---------- harvest ----------

def fake_input(row: int) -> torch.Tensor:
    return torch.rand(3, 224, 224, generator=torch.Generator().manual_seed(row))


def read_outputs(directory: Path) -> dict[str, np.ndarray]:
    out = {p.name: np.load(p) for p in directory.glob("*.npy")}
    out.update({f"{p.parent.name}/{p.name}": np.load(p) for p in directory.glob("*/*.npy")})
    return out


def test_harvest_resumes_after_a_failure_and_reproduces_an_uninterrupted_run(random_tap, tmp_path):
    rows = np.array([0, 1, 2, 3, 4])
    spec = HarvestSpec(native=True, stage3_tokens=8, stage3_native_rows={1}, mlp_rows={3}, batch_size=2)
    squeezer = Squeezer().eval()
    assert harvest_dataset(random_tap, squeezer, rows, fake_input, tmp_path / "a", spec, log=lambda _: None)

    calls = []

    def failing(row: int) -> torch.Tensor:
        calls.append(row)
        if len(calls) == 4:
            raise ImageReadError("simulated cut-off")
        return fake_input(row)

    with pytest.raises(ImageReadError):
        harvest_dataset(random_tap, squeezer, rows, failing, tmp_path / "b", spec, log=lambda _: None)
    assert json.loads((tmp_path / "b/progress.json").read_text())["done"] == 2
    assert harvest_dataset(random_tap, squeezer, rows, fake_input, tmp_path / "b", spec, log=lambda _: None)

    a, b = read_outputs(tmp_path / "a"), read_outputs(tmp_path / "b")
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert a["tokens.npy"].shape == (5, 49, 1024) and a["tokens.npy"].dtype == np.float16
    assert a["tokens_native.npy"].shape == (5, 49, 1024) and a["squeezed.npy"].shape == (5, 512)
    assert a["stage3_sample.npy"].shape == (5, 8, 512) and a["stage3_native/1.npy"].shape == (14, 14, 512)
    assert a["mlp_hidden/3.npy"].shape == (2, 7, 7, 4096)
    assert np.allclose(a["pooled.npy"], a["tokens.npy"].astype(np.float32).mean(axis=1), atol=1e-2)
    # The stored stage-3 sample is the stage-3 map at the stored positions.
    native3 = a["stage3_native/1.npy"].reshape(-1, 512)
    assert np.array_equal(a["stage3_sample.npy"][1], native3[a["stage3_sample_pos.npy"][1]])


def test_harvest_stops_at_the_deadline_and_refuses_other_rows(random_tap, tmp_path):
    spec = HarvestSpec(native=False, stage3_tokens=0, batch_size=2)
    assert not harvest_dataset(random_tap, None, np.arange(3), fake_input, tmp_path, spec, deadline=0.0,
                               log=lambda _: None)
    with pytest.raises(ValueError, match="other rows"):
        (tmp_path / "progress.json").write_text(json.dumps({"done": 0, "n": 3}))
        harvest_dataset(random_tap, None, np.arange(4), fake_input, tmp_path, spec, log=lambda _: None)


def test_stage3_positions_are_distinct_sorted_and_reproducible():
    a, b = stage3_positions(0, 17, 1024, 64), stage3_positions(0, 17, 1024, 64)
    assert np.array_equal(a, b) and np.unique(a).size == 64 and np.all(np.diff(a) > 0)
    assert not np.array_equal(a, stage3_positions(0, 18, 1024, 64))


def test_tap_agreement_is_one_for_scaled_copies():
    x = np.random.default_rng(0).normal(size=(3, 49, 16))
    agree = tap_agreement(x * 1024, x)
    assert np.allclose(agree["mean_cos"], 1) and np.allclose(agree["min_cos"], 1)


# ---------- image table ----------

def test_stage3_selection_takes_every_boxed_test_image_then_a_seeded_sample():
    table = pd.DataFrame({
        "image_id": [f"i{i}" for i in range(8)],
        "split": ["test"] * 6 + ["train"] * 2,
        "boxes": [[[0, 0, 1, 1]], [], [], [], [], [], [[0, 0, 1, 1]], []],
        "opacity": [1, 0, 1, np.nan, 0, 0, 1, 0],
    })
    chosen = stage3_native_selection(table, n_total=3, seed=0)
    assert chosen[0] == "i0" and len(chosen) == 3 and set(chosen[1:]) <= {"i1", "i2", "i4", "i5"}
    assert chosen == stage3_native_selection(table, n_total=3, seed=0)


def test_header_report_selects_squash_only_above_the_protocol_share():
    def report(n_outside):
        # 200 x 100 images: the crop spans x in [50, 150). A box at x < 50 is dropped; one half inside is kept.
        boxes = [[(0, 0, 10, 10)]] * n_outside + [[(45, 0, 55, 10)]] * (20 - n_outside)
        man = {"siim_covid": pd.DataFrame({"boxes_xyxy_px": boxes})}
        table = pd.DataFrame({"dataset": "siim_covid", "width": [200] * 20, "height": [100] * 20,
                              "photometric": "MONOCHROME2", "bits": 12, "has_voi_lut": False,
                              "has_window": True, "view": None, "dicom_patient_id": ["p"] * 20})
        return header_report(table, man)
    at_share = report(1)  # 1 of 20 boxes dropped: exactly the share, not above it
    assert at_share["datasets"]["siim_covid"]["boxes"]["dropped_by_crop"] == 1
    assert at_share["common_view"] == "crop"
    assert report(2)["common_view"] == "squash"


IDS = REPO / "data/harvest_ids"
LABELS = REPO / "data/labels"


@pytest.mark.skipif(not (IDS / "tb.txt").exists() or not (LABELS / "chexpert/train.csv").exists(),
                    reason="harvest ids or label files not present")
def test_manifests_from_ids_equal_the_archive_manifests_and_resolve_source_paths(tmp_path):
    manifests = manifests_from_ids(read_harvest_ids(IDS), LABELS)
    assert [len(manifests[d]) for d in DATASETS] == [10_000, 10_000, 6_334, 662]
    siim = manifests["siim_covid"].iloc[0]
    target = tmp_path / "train" / siim["StudyInstanceUID"] / "series" / f"{siim['stem']}.dcm"
    target.parent.mkdir(parents=True)
    target.touch()
    assert source_path("siim_covid", siim, tmp_path) == target
    chex = manifests["chexpert"].iloc[0]
    lower = tmp_path / "small" / "/".join(chex["path"].split("/")[1:])
    lower.parent.mkdir(parents=True)
    lower.touch()
    assert source_path("chexpert", chex, tmp_path / "small") == lower
    with pytest.raises(FileNotFoundError):
        source_path("rsna", manifests["rsna"].iloc[0], tmp_path)
