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
