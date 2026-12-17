import json

import numpy as np
import pytest
import torch
from torch import nn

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
