"""Training recipes (``medinterp.dictionaries.recipes``) and the trainer options they set."""
from __future__ import annotations

import io
import math

import numpy as np
import pytest
import torch

from medinterp.dictionaries.recipes import RECIPES, recipe_overrides, width_scaled_lr
from medinterp.dictionaries.train import (BatchTopKTrainer, TrainConfig, data_variance, normalised_aux,
                                          train_batchtopk)
from medinterp.sweep import train_config

quiet = dict(log=lambda *_: None)
SMALL = dict(d_model=16, d_sae=64, k=4, steps=50, batch_per_dataset=32, warmup=5, log_every=10_000)


def _data(seed: int = 0, scale: float = 1.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    atoms = rng.normal(size=(32, 16))

    def sample(n):
        z = (rng.random((n, 32)) < 0.1) * rng.random((n, 32))
        return (scale * z @ atoms).astype(np.float16)
    return {"a": sample(4000), "b": sample(4000)}


def _ref(name: str = "ref", **kw) -> TrainConfig:
    return TrainConfig(**{**SMALL, **recipe_overrides(name, SMALL["d_sae"]), "l1_coeff": 0.0, **kw})


def test_width_rule_and_overrides():
    assert width_scaled_lr(1024) == pytest.approx(8e-4) and width_scaled_lr(4096) == pytest.approx(4e-4)
    assert recipe_overrides("thesis", 1024) == {}
    assert recipe_overrides("ref-lrw", 1024)["lr"] == pytest.approx(8e-4)
    assert recipe_overrides("ref-noclip", 1024)["max_grad_norm"] is None
    assert recipe_overrides("ref-dead10m", 1024)["dead_tokens"] == 10_000_000
    ref = recipe_overrides("ref", 1024)
    for name in RECIPES[2:]:  # each check recipe differs from ref in exactly one field
        assert len({k for k, v in recipe_overrides(name, 1024).items() if ref.get(k, object()) != v}) == 1, name
    with pytest.raises(ValueError, match="recipe must be one of"):
        recipe_overrides("bogus", 1024)


def test_train_config_reads_the_recipe_column_and_defaults_to_the_thesis():
    row = {"d_sae": 1024, "k": 32, "steps": 100, "init_seed": 1, "data_seed": 1, "sampling": "equal",
           "l1_coeff": 0.0, "checkpoints": "100", "architecture": "batchtopk"}
    assert train_config(row).aux_loss == "thesis" and train_config(row).lr == pytest.approx(2e-4)
    assert train_config({**row, "recipe": float("nan")}).aux_loss == "thesis"
    cfg = train_config({**row, "recipe": "ref-lrw"})
    assert cfg.aux_loss == "normalised" and cfg.lr == pytest.approx(8e-4) and cfg.l1_coeff == 0.0


def test_normalised_aux_is_a_share_of_residual_variance():
    g = torch.Generator().manual_seed(0)
    residual = torch.randn(64, 8, generator=g) + 3.0
    recon = torch.randn(64, 8, generator=g)
    assert float(normalised_aux(residual, residual)) == 0.0
    assert float(normalised_aux(residual.mean(0, keepdim=True).expand_as(residual), residual)) == pytest.approx(1.0)
    assert float(normalised_aux(5 * recon, 5 * residual)) == pytest.approx(float(normalised_aux(recon, residual)),
                                                                           rel=1e-5)
    assert float(normalised_aux(recon, torch.ones(64, 8))) == 0.0


def test_data_variance_matches_numpy_when_the_sample_covers_every_row():
    data = _data()
    x = np.concatenate([v.astype(np.float64) for v in data.values()])
    assert data_variance(data, None) == pytest.approx(float(((x - x.mean(0)) ** 2).mean()))
    rows = {n: np.arange(100) for n in data}
    x = np.concatenate([v[:100].astype(np.float64) for v in data.values()])
    assert data_variance(data, rows) == pytest.approx(float(((x - x.mean(0)) ** 2).mean()))


def test_ref_recipe_learns_and_keeps_the_decoder_on_the_unit_sphere_after_each_step():
    cfg = _ref(steps=400, batch_per_dataset=64, warmup=20, lr=2e-3)
    data = _data()
    trainer = BatchTopKTrainer(data, cfg, **quiet)
    trainer.run()
    norms = trainer.params["W_dec"].detach().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    sae = trainer.snapshot()
    assert torch.allclose(sae.W_dec, trainer.params["W_dec"].detach(), atol=1e-5)  # saved model = trained model
    x = torch.from_numpy(data["a"][:1000].astype(np.float32))
    assert 1 - (x - sae.decode(sae.encode(x))).var() / x.var() > 0.5


def test_ref_initialisation_has_unit_encoder_and_decoder_rows():
    trainer = BatchTopKTrainer(_data(), _ref(), **quiet)
    for name in ("W_dec",):
        n = trainer.params[name].detach().norm(dim=-1)
        assert torch.allclose(n, torch.ones_like(n), atol=1e-6)
    n = trainer.params["W_enc"].detach().norm(dim=0)
    assert torch.allclose(n, torch.ones_like(n), atol=1e-6)


def test_dead_window_in_tokens_and_no_clipping_run():
    trainer = BatchTopKTrainer(_data(), _ref("ref-dead10m"), **quiet)
    assert trainer.dead_after == math.ceil(10_000_000 / (SMALL["batch_per_dataset"] * 2))
    assert BatchTopKTrainer(_data(), _ref(), **quiet).dead_after == TrainConfig().n_batches_to_dead
    sae = train_batchtopk(_data(), _ref("ref-noclip"), **quiet)
    assert torch.isfinite(sae.W_dec).all()


def test_main_loss_normalisation_is_unaffected_by_the_token_scale():
    # Under "nmse" the loss is scale-free, so the first logged loss is the same whatever the scale of the data.
    logs = {}
    for scale in (1.0, 30.0):
        lines = []
        cfg = _ref(steps=1, log_every=1)
        BatchTopKTrainer(_data(scale=scale), cfg, log=lines.append).run()
        logs[scale] = float(lines[0].split("loss")[1].split()[0])
    assert logs[30.0] == pytest.approx(logs[1.0], rel=0.05)


def test_resume_under_the_ref_recipe_is_identical():
    cfg = _ref(checkpoint_steps=(30,))
    full = train_batchtopk(_data(), cfg, **quiet)
    first = BatchTopKTrainer(_data(), cfg, **quiet)
    first.run(until_step=23)
    buf = io.BytesIO()
    torch.save(first.state_dict(), buf)
    buf.seek(0)
    second = BatchTopKTrainer(_data(), cfg, **quiet)
    second.load_state_dict(torch.load(buf, weights_only=False))
    second.run()
    resumed = second.snapshot()
    for name in ("W_enc", "b_enc", "W_dec", "b_dec"):
        assert torch.equal(getattr(full, name), getattr(resumed, name)), name


def test_unknown_option_values_are_rejected():
    for kw in ({"main_loss": "sum"}, {"aux_loss": "x"}, {"decoder_renorm": "never"}):
        with pytest.raises(ValueError):
            BatchTopKTrainer(_data(), TrainConfig(**SMALL, **kw), **quiet)


# ---------------------------------------------------------------- soft-frozen decoder null


def _unit(w: torch.Tensor) -> torch.Tensor:
    return w / w.norm(dim=-1, keepdim=True)


def test_cap_projection_moves_only_rows_outside_the_cap():
    from medinterp.dictionaries.train import project_to_cap
    gen = torch.Generator().manual_seed(0)
    anchor = _unit(torch.randn(200, 16, generator=gen))
    rows = (anchor + 0.25 * torch.randn(200, 16, generator=gen)) * 3.0
    before = (_unit(rows) * anchor).sum(-1)
    inside = before >= 0.8
    assert 20 < int(inside.sum()) < 180
    out = project_to_cap(rows, anchor, 0.8)
    assert torch.equal(out[inside], rows[inside])
    moved, a, w = out[~inside], anchor[~inside], rows[~inside]
    assert torch.allclose((_unit(moved) * a).sum(-1), torch.tensor(0.8), atol=1e-6)
    assert torch.allclose(moved.norm(dim=-1), w.norm(dim=-1), rtol=1e-5)
    # Nearest direction on the cap: it stays in the plane of the row and its anchor, on the row's side.
    sine = (1 - before[~inside] ** 2).sqrt()
    nearest = 0.8 * before[~inside] + 0.6 * sine
    assert torch.allclose((_unit(moved) * _unit(w)).sum(-1), nearest, atol=1e-5)
    # A row opposite to its anchor has no such plane; it must still land on finite values inside the cap.
    flipped = project_to_cap(-anchor, anchor, 0.8)
    assert torch.isfinite(flipped).all() and ((_unit(flipped) * anchor).sum(-1) >= 0.8 - 1e-6).all()


@pytest.mark.parametrize("recipe", ["thesis", "ref"])
def test_soft_frozen_decoder_stays_in_the_cap_and_differs_from_training_only_by_it(recipe):
    cfg = _ref(recipe, steps=300, lr=5e-3, checkpoint_steps=(100, 200, 300))
    start = _unit(BatchTopKTrainer(_data(), cfg, **quiet).params["W_dec"].detach().clone())
    cosines = {}
    for cap in (None, 0.8):
        seen = []
        sae = train_batchtopk(_data(), cfg, min_decoder_cosine=cap, **quiet,
                              on_checkpoint=lambda step, s: seen.append((s.W_dec * start).sum(-1).min().item()))
        cosines[cap] = seen
    assert min(cosines[None]) < 0.79                                 # training alone leaves the cap
    assert min(cosines[0.8]) >= 0.8 - 1e-5 and len(cosines[0.8]) == 3
    assert not torch.allclose(_unit(sae.W_enc.T), start, atol=1e-2)  # the encoder is trained
    # A cap that never binds is the trained SAE, bit for bit: same start, same batches, same updates.
    free, loose = (train_batchtopk(_data(), cfg, min_decoder_cosine=c, **quiet) for c in (None, -1.0))
    assert torch.equal(free.W_dec, loose.W_dec) and torch.equal(free.W_enc, loose.W_enc)


def test_soft_frozen_decoder_resumes_and_rejects_bad_options():
    cfg = _ref(steps=60, lr=5e-3)
    full = train_batchtopk(_data(), cfg, min_decoder_cosine=0.8, **quiet)
    first = BatchTopKTrainer(_data(), cfg, min_decoder_cosine=0.8, **quiet)
    first.run(until_step=25)
    buffer = io.BytesIO()
    torch.save(first.state_dict(), buffer)
    buffer.seek(0)
    second = BatchTopKTrainer(_data(), cfg, min_decoder_cosine=0.8, **quiet)
    second.load_state_dict(torch.load(buffer, weights_only=False))
    second.run()
    assert torch.equal(second.snapshot().W_dec, full.W_dec) and torch.equal(second.snapshot().W_enc, full.W_enc)
    for bad in (1.0, 1.5, -1.1):
        with pytest.raises(ValueError, match="min_decoder_cosine"):
            BatchTopKTrainer(_data(), cfg, min_decoder_cosine=bad, **quiet)
    with pytest.raises(ValueError, match="fixed_decoder"):
        BatchTopKTrainer(_data(), cfg, fixed_decoder=torch.eye(64, 16) + 1, min_decoder_cosine=0.8, **quiet)
