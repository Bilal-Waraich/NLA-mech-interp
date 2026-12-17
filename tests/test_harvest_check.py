import shutil

import numpy as np
import pytest
import torch

pytest.importorskip("torchvision")

from medinterp.encoders.umedpt import Squeezer, UMedPTTap, build_swin  # noqa: E402
from medinterp.harvest import HarvestSpec, harvest_dataset  # noqa: E402
from medinterp.harvest_check import check_dataset, stage_identity, stray_files  # noqa: E402

# A 224 px input gives a 14 x 14 stage-3 grid and a 7 x 7 native stage-4 map (build spec section 4).
SMALL = dict(native_hw=49, stage3_hw=(14, 14), n_stage3=8)
N, GRID_ROWS = 5, {1, 3}


def fake_input(row: int) -> torch.Tensor:
    return torch.rand(3, 224, 224, generator=torch.Generator().manual_seed(row))


@pytest.fixture(scope="module")
def harvested(tmp_path_factory):
    torch.manual_seed(0)
    tap = UMedPTTap(build_swin(None))
    out = tmp_path_factory.mktemp("harvest") / "rsna"
    spec = HarvestSpec(native=True, stage3_tokens=8, stage3_native_rows=GRID_ROWS, batch_size=2)
    assert harvest_dataset(tap, Squeezer().eval(), np.arange(N), fake_input, out, spec, log=lambda _: None)
    return tap, out


def copy_of(folder, tmp_path):
    target = tmp_path / folder.name
    shutil.copytree(folder, target)
    return target


def test_a_real_harvest_passes_and_its_measures_are_reported(harvested):
    tap, folder = harvested
    result = check_dataset(folder, N, GRID_ROWS, **SMALL)
    assert result["passed"], result["problems"]
    assert result["measures"]["stage3_native_files"] == len(GRID_ROWS)
    assert result["measures"]["pooled_vs_token_mean_max_abs"] < 1.0   # finite and of float16 rounding size
    identity = stage_identity(tap.features, folder, sorted(GRID_ROWS))
    assert identity["rows"] == len(GRID_ROWS) and identity["min_token_cos"] > 0.99


def test_wrong_count_nan_missing_grid_and_stray_file_are_caught(harvested, tmp_path):
    _, folder = harvested
    assert not check_dataset(folder, N + 1, GRID_ROWS, **SMALL)["passed"]         # fewer images than ids

    broken = copy_of(folder, tmp_path)
    tokens = np.load(broken / "tokens.npy")
    tokens[2, 0, 0] = np.nan
    np.save(broken / "tokens.npy", tokens)
    (broken / "stage3_native" / "3.npy").unlink()
    result = check_dataset(broken, N, GRID_ROWS, **SMALL)
    assert not result["passed"]
    assert any("non-finite" in p for p in result["problems"])
    assert any("missing" in p for p in result["problems"])

    (broken / "view1_frontal.png").write_bytes(b"x")
    assert stray_files(broken) == ["view1_frontal.png"]


def test_sample_that_disagrees_with_its_grid_or_positions_is_caught(harvested, tmp_path):
    _, folder = harvested
    broken = copy_of(folder, tmp_path)
    sample = np.load(broken / "stage3_sample.npy")
    sample[1, 0, 0] += np.float16(1.0)
    np.save(broken / "stage3_sample.npy", sample)
    pos = np.load(broken / "stage3_sample_pos.npy")
    pos[4] = pos[4][::-1]
    np.save(broken / "stage3_sample_pos.npy", pos)
    problems = check_dataset(broken, N, GRID_ROWS, **SMALL)["problems"]
    assert any("differs from its stored grid" in p for p in problems)
    assert any("stage3_positions" in p for p in problems)


def test_a_rerun_of_the_first_images_is_identical(harvested, tmp_path):
    from medinterp.harvest_check import compare_rerun
    tap, folder = harvested
    rerun = tmp_path / "rerun" / "rsna"
    spec = HarvestSpec(native=True, stage3_tokens=8, stage3_native_rows=GRID_ROWS & {0, 1, 2}, batch_size=2)
    assert harvest_dataset(tap, Squeezer().eval(), np.arange(3), fake_input, rerun, spec, log=lambda _: None)
    # The squeezer is freshly initialised in both runs only if seeded alike; drop its output from the comparison.
    (rerun / "squeezed.npy").unlink()
    result = compare_rerun(rerun, folder)
    assert result["n_rows"] == 3
    assert result["identical"], result["files"]
    assert "stage3_native/1.npy" in result["files"]


def test_a_changed_value_or_a_missing_file_is_reported(harvested, tmp_path):
    from medinterp.harvest_check import compare_rerun
    _, folder = harvested
    rerun = copy_of(folder, tmp_path)
    (rerun / "squeezed.npy").unlink()
    tokens = np.load(rerun / "tokens.npy")
    tokens[0, 0, 0] += np.float16(1.0)
    np.save(rerun / "tokens.npy", tokens)
    np.save(rerun / "extra.npy", np.zeros(N))
    result = compare_rerun(rerun, folder)
    assert not result["identical"]
    assert not result["files"]["tokens.npy"]["identical"] and result["files"]["tokens.npy"]["max_abs"] >= 0.5
    assert result["files"]["extra.npy"]["missing"]
    assert result["files"]["pooled.npy"]["identical"]


def test_a_rerun_that_does_not_start_at_row_zero_is_refused(harvested, tmp_path):
    from medinterp.harvest_check import compare_rerun
    _, folder = harvested
    rerun = copy_of(folder, tmp_path)
    np.save(rerun / "rows.npy", np.arange(1, N + 1))
    with pytest.raises(ValueError):
        compare_rerun(rerun, folder)
