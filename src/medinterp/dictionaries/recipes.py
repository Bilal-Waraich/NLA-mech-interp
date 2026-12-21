"""Named training recipes for the SAE trainer (``TrainConfig`` overrides), chosen per run by the ``recipe`` column of a
run table. Sources and the item-by-item comparison: docs/literature/sae-l1-and-input-scale-review-2026-12-21.md.

  thesis       the thesis recipe (``TrainConfig`` defaults); Stage 0 and the development study use it
  ref          the published TopK/BatchTopK method where all reference implementations agree: no L1 term on codes,
               auxiliary loss normalised by the residual's variance, reconstruction loss divided by the data
               variance; plus two minor choices taken from dictionary_learning (decoder renormalised after the
               step, encoder initialised at unit row norm, clipping after the decoder-gradient projection).
               Learning rate, clipping threshold and dead-latent window stay at the thesis values
  ref-lrw      ref with the learning rate scaled by width as in dictionary_learning: 2e-4 / sqrt(d_sae / 2^14)
  ref-noclip   ref without gradient clipping (OpenAI's code and Bussmann's config)
  ref-dead10m  ref with a latent counted dead after 10M tokens without firing (OpenAI's code, dictionary_learning)

The last three each change one value of ``ref``, so a difference from ``ref`` is attributable to that value.
"""
from __future__ import annotations

import math

THESIS = "thesis"
REF = "ref"
_REF = {"main_loss": "nmse", "aux_loss": "normalised", "decoder_renorm": "after_step", "clip_after_projection": True,
        "encoder_init_norm": 1.0}
DEAD_TOKENS_REFERENCE = 10_000_000
# dictionary_learning's rule: the base rate at 2^14 latents, scaled by 1 / sqrt(width / 2^14).
LR_WIDTH_BASE, LR_WIDTH_REFERENCE = 2e-4, 2 ** 14
RECIPES = (THESIS, REF, "ref-lrw", "ref-noclip", "ref-dead10m")


def width_scaled_lr(d_sae: int) -> float:
    """dictionary_learning's default learning rate for a dictionary of ``d_sae`` latents."""
    return LR_WIDTH_BASE / math.sqrt(d_sae / LR_WIDTH_REFERENCE)


def recipe_overrides(name: str, d_sae: int) -> dict:
    """``TrainConfig`` fields that recipe ``name`` sets for a dictionary of ``d_sae`` latents (empty for the thesis).

    The L1 coefficient is not set here: it comes from the run table, which gives 0 for BatchTopK and Matryoshka rows
    under a ``ref`` recipe and a calibrated value for ReLU+L1. Raises ValueError for an unknown recipe.
    """
    if name == THESIS:
        return {}
    if name == REF:
        return dict(_REF)
    if name == "ref-lrw":
        return {**_REF, "lr": width_scaled_lr(d_sae)}
    if name == "ref-noclip":
        return {**_REF, "max_grad_norm": None}
    if name == "ref-dead10m":
        return {**_REF, "dead_tokens": DEAD_TOKENS_REFERENCE}
    raise ValueError(f"recipe must be one of {RECIPES}, got {name!r}")
