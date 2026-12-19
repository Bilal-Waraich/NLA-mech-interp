import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from medinterp.data.images import ImageReadError, UnreadableAtSourceError
from medinterp.encoders.zoo import MapEncoder, _tokens_to_grid
from medinterp.harvest_multi import harvest_multi


class MeanMap(nn.Module):
    """A deterministic stand-in encoder: a [B, 1, S, S] view -> [B, S/4, S/4, d] map of block means times weights."""

    def __init__(self, d: int, scale: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, d) * scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blocks = nn.functional.avg_pool2d(x, 4)
        return blocks.permute(0, 2, 3, 1) * self.weight


def fake_encoders():
    return [MapEncoder("a", 28, MeanMap(6, 1.0), lambda v: v, lambda m, x: m(x)),
            MapEncoder("b", 56, MeanMap(4, 2.0), lambda v: v * 2 - 1, lambda m, x: m(x))]


def grey(row: int) -> np.ndarray:
    return np.random.default_rng(row).random((40, 30), dtype=np.float32)


def test_every_encoder_gets_its_files_and_shapes(tmp_path):
    rows = np.arange(5)
    assert harvest_multi(fake_encoders(), rows, grey, tmp_path, "nih", batch_size=2, log=lambda _: None)
    for name, d in (("a", 6), ("b", 4)):
        folder = tmp_path / name / "nih"
        tokens, pooled = np.load(folder / "tokens.npy"), np.load(folder / "pooled.npy")
        assert tokens.shape == (5, 49, d) and tokens.dtype == np.float16
        np.testing.assert_allclose(pooled, tokens.astype(np.float32).mean(axis=1), atol=2e-3)
        np.testing.assert_array_equal(np.load(folder / "rows.npy"), rows)
    assert json.loads((tmp_path / "nih.progress.json").read_text()) == {"done": 5, "n": 5}


def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path):
    rows = np.arange(6)
    full, cut = tmp_path / "full", tmp_path / "cut"
    harvest_multi(fake_encoders(), rows, grey, full, "nih", batch_size=2, log=lambda _: None)
    harvest_multi(fake_encoders(), rows, grey, cut, "nih", batch_size=2, log=lambda _: None)
    # Simulate a run cut after its first batch: later rows were never written, progress says 2.
    for name in ("a", "b"):
        for f in ("tokens.npy", "pooled.npy"):
            arr = np.load(cut / name / "nih" / f)
            arr[2:] = 0
            np.save(cut / name / "nih" / f, arr)
    (cut / "nih.progress.json").write_text(json.dumps({"done": 2, "n": 6}))
    assert harvest_multi(fake_encoders(), rows, grey, cut, "nih", batch_size=2, log=lambda _: None)
    for name in ("a", "b"):
        for f in ("tokens.npy", "pooled.npy"):
            np.testing.assert_array_equal(np.load(full / name / "nih" / f), np.load(cut / name / "nih" / f))


def test_a_spent_time_budget_stops_before_the_first_batch(tmp_path):
    assert not harvest_multi(fake_encoders(), np.arange(4), grey, tmp_path, "nih", deadline=0.0, log=lambda _: None)
    assert not (tmp_path / "nih.progress.json").exists()


def test_other_rows_in_an_existing_root_are_refused(tmp_path):
    harvest_multi(fake_encoders(), np.arange(3), grey, tmp_path, "nih", log=lambda _: None)
    with pytest.raises(ValueError):
        harvest_multi(fake_encoders(), np.arange(1, 4), grey, tmp_path, "nih", log=lambda _: None)


def test_tokens_to_grid_drops_the_class_token_and_keeps_row_major_order():
    tokens = torch.arange(1 + 9).float().view(1, 10, 1)
    grid = _tokens_to_grid(tokens, prefix=1)
    assert grid.shape == (1, 3, 3, 1) and grid[0, 0, 1, 0] == 2 and grid[0, 2, 2, 0] == 9
    with pytest.raises(ValueError):
        _tokens_to_grid(torch.zeros(1, 9, 1), prefix=1)


def _grey_with_damage(bad: set[int], error=UnreadableAtSourceError):
    def load(row: int) -> np.ndarray:
        if row in bad:
            raise error(f"row {row}")
        return grey(row)
    return load


@pytest.mark.parametrize("bad", [{3}, {0, 1, 6}])       # {0, 1}: a whole batch is left out
def test_damaged_source_files_leave_no_row_behind(tmp_path, bad):
    kept = np.array([r for r in range(7) if r not in bad])
    full, cut = tmp_path / "full", tmp_path / "cut"
    harvest_multi(fake_encoders(), np.arange(7), grey, full, "cx", batch_size=2, log=lambda _: None)
    for _ in range(2):                                  # the second call finds a finished root and changes nothing
        assert harvest_multi(fake_encoders(), np.arange(7), _grey_with_damage(bad), cut, "cx", batch_size=2,
                             drop_unreadable=True, log=lambda _: None)
        for name in ("a", "b"):
            np.testing.assert_array_equal(np.load(cut / name / "cx/rows.npy"), np.arange(kept.size))
            for f in ("tokens.npy", "pooled.npy"):
                np.testing.assert_allclose(np.load(cut / name / "cx" / f), np.load(full / name / "cx" / f)[kept],
                                           rtol=1e-3)
    assert json.loads((cut / "cx.progress.json").read_text())["unreadable"] == sorted(bad)


def test_resume_after_a_left_out_image_keeps_the_positions(tmp_path):
    def stop_at_four(row: int) -> np.ndarray:
        if row == 4:
            raise KeyboardInterrupt
        return _grey_with_damage({1})(row)

    with pytest.raises(KeyboardInterrupt):
        harvest_multi(fake_encoders(), np.arange(7), stop_at_four, tmp_path / "cut", "cx", batch_size=2,
                      drop_unreadable=True, log=lambda _: None)
    for out in ("cut", "whole"):
        harvest_multi(fake_encoders(), np.arange(7), _grey_with_damage({1}), tmp_path / out, "cx", batch_size=2,
                      drop_unreadable=True, log=lambda _: None)
    for f in ("a/cx/tokens.npy", "b/cx/pooled.npy", "a/cx/rows.npy"):
        np.testing.assert_array_equal(np.load(tmp_path / "cut" / f), np.load(tmp_path / "whole" / f))


def test_unreadable_images_still_stop_the_run_unless_damaged_at_the_source(tmp_path, monkeypatch):
    with pytest.raises(UnreadableAtSourceError):        # the core list never drops images
        harvest_multi(fake_encoders(), np.arange(3), _grey_with_damage({1}), tmp_path / "x", "cx", log=lambda _: None)
    with pytest.raises(ImageReadError):
        harvest_multi(fake_encoders(), np.arange(3), _grey_with_damage({1}, ImageReadError), tmp_path / "y", "cx",
                      drop_unreadable=True, log=lambda _: None)
    monkeypatch.setattr("medinterp.harvest_multi.MAX_UNREADABLE", 1)
    with pytest.raises(UnreadableAtSourceError):
        harvest_multi(fake_encoders(), np.arange(3), _grey_with_damage({0, 1}), tmp_path / "z", "cx",
                      drop_unreadable=True, log=lambda _: None)


def test_script_drops_a_damaged_redivis_file_and_the_reader_accepts_the_shard(tmp_path, monkeypatch):
    from medinterp.data.harvest_reader import HarvestActivations
    script = Path(__file__).resolve().parents[1] / "scripts/harvest_multi.py"
    spec = importlib.util.spec_from_file_location("harvest_multi_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paths = [f"CheXpert-v1.0-small/train/patient{i:05d}/study1/view1_frontal.jpg" for i in range(6)]
    pd.DataFrame({"image_id": paths, "source": "chexpert", "path": paths, "shard": "chexpert-5"}).to_csv(
        tmp_path / "ext.csv", index=False)
    keys = [module.chexpert_key(p) for p in paths]

    def fetch(name: str, dest: Path) -> None:
        pixels = np.random.default_rng(int(name[7:12])).integers(0, 256, size=(120, 100), dtype=np.uint8)
        Image.fromarray(pixels).save(dest, format="PNG")
        if name == f"{keys[3]}.png":
            raw = dest.read_bytes()
            dest.write_bytes(raw[:5000] + bytes(2000) + raw[7000:])

    monkeypatch.setattr(module, "open_png_table", lambda: object())
    monkeypatch.setattr(module, "list_png_files", lambda table: {k: f"{k}.png" for k in keys if k != keys[1]})
    monkeypatch.setattr(module, "redivis_fetcher", lambda table: fetch)
    monkeypatch.setattr(module, "build_encoder", lambda name, *_: {e.name: e for e in fake_encoders()}[name])
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["harvest_multi.py", "--encoders", "a", "b", "--extension-list",
                                      str(tmp_path / "ext.csv"), "--shards", "chexpert-5", "--source",
                                      "chexpert=redivis", "--scratch", str(tmp_path / "scratch"), "--device", "cpu",
                                      "--batch-size", "2", "--out", str(out)])
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        module.main()
    finally:
        torch.use_deterministic_algorithms(deterministic)
    assert json.loads((out / "STATE.json").read_text())["finished"]
    sources = json.loads((out / "chexpert-5.sources.json").read_text())
    assert sources["missing"] == [paths[1]] and sources["unreadable"] == [paths[3]]
    assert pd.read_csv(out / "chexpert-5.ids.csv")["path"].tolist() == [paths[i] for i in (0, 2, 4, 5)]
    for name in ("a", "b"):
        reader = HarvestActivations(out / name, normalisation="raw")
        assert reader._tokens["chexpert-5"].shape[:2] == (4, 49)
