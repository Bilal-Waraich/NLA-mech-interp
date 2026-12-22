"""Seed overlap S reported as a set (protocol section 5, "Additions of 2026-12-22").

S says how reproducible a dictionary's latents are across seeds; how much of it is chance depends on the data. So S of
an encoder's SAEs is always reported next to S of its random-weight copy, the registered null (the first seed's SAE
against random directions shaped like the data) and the chance level (independent sets of such directions against each
other), all under P1.3's matching rule.

  chance_overlap    S between independent sets of data-shaped random directions, per pair of sets
  overlap_position  where S lies between its chance level and full recurrence
  measure_overlap   S per seed pair, registered null and chance level of one encoder and setting
  overlap_report    the reported rows: the trained encoder next to every initialisation of its random-weight copy

The threshold and the seeds of the draws are passed in by the caller.
"""
from __future__ import annotations

import itertools
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from ..dictionaries.baselines import covariance_directions
from ..sweep import overlap_share, summarise_pairs
from .sweep_metrics import covariance_null, decoder_overlap


def chance_overlap(cov: torch.Tensor, n_latents: int, seeds: Sequence[int], threshold: float
                   ) -> dict[tuple[int, int], float]:
    """Share of matched directions between every pair of independent covariance-shaped random sets.

    Depends only on the data and the dictionary size, so one result serves every k. Raises ValueError for fewer than two
    sets. Complexity: one one-to-one assignment per pair, O(n_latents^3) worst case each.
    """
    if len(seeds) < 2:
        raise ValueError("the chance level needs at least two sets")
    sets = {s: covariance_directions(cov, n_latents, s) for s in seeds}
    return {(a, b): overlap_share(decoder_overlap(sets[a], sets[b]), threshold)
            for a, b in itertools.combinations(seeds, 2)}


def overlap_position(s: float, chance: float) -> float:
    """``(S - chance) / (1 - chance)``: 0 at chance, 1 when every latent recurs, negative below chance. NaN if the
    chance level is already 1, which leaves no room above it."""
    return math.nan if chance >= 1 else (s - chance) / (1 - chance)


def measure_overlap(decoders: Mapping[int, torch.Tensor], cov: torch.Tensor, threshold: float,
                    null_seeds: tuple[int, ...], chance_seeds: Sequence[int],
                    chance: Mapping[tuple[int, int], float] | None = None) -> dict:
    """S and its references for the SAEs of one encoder and setting.

    Parameters:
      decoders  SAE seed -> decoder rows
      cov       train-token covariance of the encoder, in the normalisation its SAEs were trained on
      chance    a ``chance_overlap`` result to reuse (same ``cov``, size and threshold)
    Returns ``pairs`` (seed pair -> S), ``null_share`` and ``chance``. Raises ValueError for fewer than two seeds.
    """
    seeds = sorted(decoders)
    if len(seeds) < 2:
        raise ValueError("S needs SAEs of at least two seeds")
    pairs = {(a, b): overlap_share(decoder_overlap(decoders[a], decoders[b]), threshold)
             for a, b in itertools.combinations(seeds, 2)}
    first = decoders[seeds[0]]
    if chance is None:
        chance = chance_overlap(cov, first.shape[0], chance_seeds, threshold)
    return {"pairs": pairs, "null_share": overlap_share(covariance_null(first, cov, null_seeds), threshold),
            "chance": dict(chance)}


def _columns(measured: Mapping, prefix: str) -> dict:
    s, chance = summarise_pairs(measured["pairs"].values()), summarise_pairs(measured["chance"].values())
    return {f"{prefix}S_mean": s["mean"], f"{prefix}S_min": s["min"], f"{prefix}S_max": s["max"],
            f"{prefix}n_pairs": s["n_pairs"], f"{prefix}null_share": measured["null_share"],
            f"{prefix}chance_mean": chance["mean"], f"{prefix}chance_min": chance["min"],
            f"{prefix}chance_max": chance["max"], f"{prefix}position": overlap_position(s["mean"], chance["mean"])}


def overlap_report(trained: Mapping, copies: Mapping[int, Mapping]) -> pd.DataFrame:
    """One row per initialisation of the random-weight copy, with the trained encoder's values repeated.

    ``trained`` and the values of ``copies`` (initialisation seed -> result) come from ``measure_overlap``. The
    difference trained minus copy is taken seed pair by seed pair; ``smallest_trained_minus_copy`` is the smallest mean
    difference over the initialisations, since a claim has to hold for each. Raw S is not comparable across encoders:
    compare the differences and the positions.
    Raises ValueError without a copy (S is never reported alone) or without a common seed pair.
    """
    if not copies:
        raise ValueError("S is reported only next to its random-weight copy")
    rows = []
    for init, copy in sorted(copies.items()):
        shared = sorted(set(trained["pairs"]) & set(copy["pairs"]))
        if not shared:
            raise ValueError(f"initialisation {init}: no seed pair in common with the trained encoder")
        diff = np.array([trained["pairs"][p] - copy["pairs"][p] for p in shared])
        rows.append({**_columns(trained, ""), "copy_init": init, **_columns(copy, "copy_"),
                     "trained_minus_copy_mean": float(diff.mean()), "trained_minus_copy_min": float(diff.min()),
                     "trained_minus_copy_max": float(diff.max()), "n_shared_pairs": len(shared)})
    table = pd.DataFrame(rows)
    table["smallest_trained_minus_copy"] = table.trained_minus_copy_mean.min()
    return table
