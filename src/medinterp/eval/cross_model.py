"""Latents of two encoders compared through the same images (protocol section 6). This module holds P2.2 so far:

  contrasts_from_table     the label contrasts of the two sides ("finding", "dataset or view") from the image table
  permuted_associations    association of every latent with one contrast, observed and under label permutation
  latent_associations      per latent: both sides' scores, their permutation nulls and the class
  correlation_quartiles    quartile of each matched pair by its correlation
  shared_content           odds ratio of "dataset or view" in the top quartile against the rest, with the two-level
                           bootstrap over seeds and matched pairs
  shared_content_decision  the criterion and the p over all tested settings

Definitions are the protocol's (section 6, "Operational details"; change log 2026-12-22); numbers of permutations and
resamples, the quantile and the confidence level are passed in by the caller.
"""
from __future__ import annotations

import zlib
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .further_measures import CHEXPERT_LABELS

DATASET_VIEW, FINDING, NEITHER = "dataset or view", "finding", "neither"
CLASSES = (DATASET_VIEW, FINDING, NEITHER)


def _usable(y: np.ndarray) -> bool:
    known = y[np.isfinite(y)]
    return known.size > 0 and 0 < known.sum() < known.size


def contrasts_from_table(table: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(finding contrasts, dataset or view contrasts), each ``{name: 1 / 0 / NaN per row of table}``.

    ``table`` holds the rows of ``data/images.parquet`` (``image_table.build_image_table``) to be scored, in the order of
    the codes. Finding side: opacity within each dataset, the CheXpert labels within CheXpert (blank = negative,
    uncertain = left out), TB within Shenzhen. Dataset or view side: each dataset against the rest, PA against AP where
    the view is recorded. Contrasts with a single class are dropped.
    """
    dataset = table["dataset"].to_numpy()
    names = list(dict.fromkeys(dataset))
    finding = {f"opacity_{d}": np.where(dataset == d, table["opacity"].to_numpy(float), np.nan) for d in names}
    for label in CHEXPERT_LABELS:
        if label in table:
            v = table[label].to_numpy(float)
            v = np.where(np.isnan(v), 0.0, np.where(v == -1, np.nan, v))
            finding[label] = np.where(dataset == "chexpert", v, np.nan)
    if "tb" in table:
        finding["tb"] = np.where(dataset == "tb", table["tb"].to_numpy(float), np.nan)
    dataset_view = {f"dataset_{d}": (dataset == d).astype(float) for d in names}
    view = table["view"].to_numpy()
    dataset_view["view"] = np.where(view == "PA", 1.0, np.where(view == "AP", 0.0, np.nan))
    return tuple({n: y for n, y in side.items() if _usable(y)} for side in (finding, dataset_view))


def permuted_associations(codes: np.ndarray, labels: np.ndarray, n_permutations: int, rng: np.random.Generator
                          ) -> tuple[np.ndarray, np.ndarray]:
    """``2 * |AUROC - 0.5|`` of every latent for one contrast: observed ``[L]`` and permuted ``[n_permutations, L]``.

    The labels are permuted among the images that carry them, so the ranks of the codes are computed once and every
    permutation is one row of a matrix product. A latent that is constant on those images scores 0.
    Complexity: O(L * n log n + n_permutations * n * L) time, O((n + n_permutations) * L) memory.
    """
    known = np.isfinite(labels)
    y = labels[known] == 1
    n, n_pos = y.size, int(y.sum())
    centred_ranks = rankdata(codes[known], axis=0) - (n + 1) / 2
    scale = 2.0 / (n_pos * (n - n_pos))
    permuted = np.stack([rng.permutation(y) for _ in range(n_permutations)]).astype(np.float64)
    return scale * np.abs(centred_ranks[y].sum(0)), scale * np.abs(permuted @ centred_ranks)


def _side(codes: np.ndarray, contrasts: Mapping[str, np.ndarray], n_permutations: int, quantile: float, seed: int,
          side: str) -> dict[str, np.ndarray]:
    usable = {name: y for name, y in contrasts.items() if _usable(y)}
    if not usable:
        raise ValueError(f"the {side} side has no contrast with both classes")
    observed, null_max = [], np.zeros((n_permutations, codes.shape[1]))
    for name, y in usable.items():
        if len(y) != codes.shape[0]:
            raise ValueError(f"{name}: labels for {len(y)} images, codes for {codes.shape[0]} images")
        # Seeded by name, so that a contrast's permutations do not depend on which other contrasts exist.
        obs, permuted = permuted_associations(codes, y, n_permutations,
                                              np.random.default_rng([seed, zlib.crc32(name.encode())]))
        observed.append(obs)
        np.maximum(null_max, permuted, out=null_max)
    observed = np.stack(observed)
    score, null = observed.max(0), np.quantile(null_max, quantile, axis=0)
    return {"score": score, "best": np.array(list(usable))[observed.argmax(0)], "null": null, "adjusted": score - null}


def latent_associations(codes: np.ndarray, finding: Mapping[str, np.ndarray], dataset_view: Mapping[str, np.ndarray],
                        n_permutations: int, quantile: float, seed: int) -> pd.DataFrame:
    """One row per latent: for each side the score (largest association over its contrasts), the contrast that gives it,
    the ``quantile`` of the permuted maxima and their difference (adjusted score); and the class.

    ``codes`` are image codes ``[n_images, n_latents]``. A latent takes the side whose adjusted score is positive and the
    larger of the two, otherwise it is "neither". ``fires`` is the share of images on which it is non-zero.
    Raises ValueError if a side has no usable contrast or the number of images differs.
    """
    out = {"latent": np.arange(codes.shape[1]), "fires": (codes != 0).mean(0)}
    for side, contrasts in (("finding", finding), ("dataset_view", dataset_view)):
        for key, value in _side(codes, contrasts, n_permutations, quantile, seed, side).items():
            out[f"{side}_{key}"] = value
    f, d = out["finding_adjusted"], out["dataset_view_adjusted"]
    out["class"] = np.where((d > 0) & (d > f), DATASET_VIEW, np.where((f > 0) & (f > d), FINDING, NEITHER))
    return pd.DataFrame(out)


def correlation_quartiles(correlation: np.ndarray) -> np.ndarray:
    """Quartile 1 (lowest) to 4 (best matched) of every pair. Raises ValueError for NaN."""
    if np.isnan(correlation).any():
        raise ValueError("correlation contains NaN")
    return 1 + np.searchsorted(np.quantile(correlation, [0.25, 0.5, 0.75]), correlation, side="right")


def _odds_ratio(counts: np.ndarray) -> np.ndarray:
    """Odds ratio of ``[..., (top d/v, top finding, rest d/v, rest finding)]`` with 0.5 added to every cell."""
    c = np.asarray(counts, dtype=float) + 0.5
    return (c[..., 0] / c[..., 1]) / (c[..., 2] / c[..., 3])


def _pair_contributions(pairs: pd.DataFrame, sides: Sequence[str]) -> np.ndarray:
    """``[n_pairs, 4]``: how many latents each pair adds to the cells of ``_odds_ratio``."""
    top = correlation_quartiles(pairs["correlation"].to_numpy(float)) == 4
    d = sum((pairs[s] == DATASET_VIEW).to_numpy(int) for s in sides)
    f = sum((pairs[s] == FINDING).to_numpy(int) for s in sides)
    return np.column_stack([d * top, f * top, d * ~top, f * ~top])


def shared_content(pairs_per_seed: Sequence[pd.DataFrame], n_resamples: int, confidence: float, seed: int) -> dict:
    """P2.2 for one encoder pair and setting.

    Each frame holds one SAE seed's matched pairs: ``correlation`` (recomputed on the test images), ``class_a`` and
    ``class_b`` (``latent_associations`` on val). Both latents of a pair count. Quartiles are fixed per seed; counts are
    summed over seeds. Two-level bootstrap: the seeds are resampled, then the pairs within every drawn seed.
    ``p`` is two-sided from the same resamples, with the +1 correction. Pairs without a defined correlation (a latent
    that never fires on the test images) are left out and counted in ``n_undefined``.
    Raises ValueError for an unknown class or no pairs.
    """
    kept, undefined = [], []
    for pairs in pairs_per_seed:
        if not set(pairs["class_a"]) | set(pairs["class_b"]) <= set(CLASSES):
            raise ValueError(f"class must be one of {CLASSES}")
        defined = pairs["correlation"].notna()
        kept.append(pairs[defined])
        undefined.append(int((~defined).sum()))
    if not kept or any(p.empty for p in kept):
        raise ValueError("every seed needs matched pairs")
    contributions = [_pair_contributions(p, ("class_a", "class_b")) for p in kept]
    counts = np.stack([c.sum(0) for c in contributions])

    rng = np.random.default_rng(seed)
    n_seeds = len(kept)
    drawn_seeds = rng.integers(0, n_seeds, (n_resamples, n_seeds))
    resampled = np.zeros((n_resamples, 4))
    for s, contribution in enumerate(contributions):
        # Pairs with the same contribution are interchangeable, so drawing pairs is one multinomial draw.
        kinds, multiplicity = np.unique(contribution, axis=0, return_counts=True)
        for slot in range(n_seeds):
            hit = np.flatnonzero(drawn_seeds[:, slot] == s)
            draws = rng.multinomial(len(contribution), multiplicity / len(contribution), size=hit.size)
            resampled[hit] += draws @ kinds
    ratios = _odds_ratio(resampled)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(ratios, [alpha, 1 - alpha])
    p = 2 * min(1 + np.sum(ratios <= 1), 1 + np.sum(ratios >= 1)) / (n_resamples + 1)

    total = counts.sum(0)
    quartile = np.concatenate([correlation_quartiles(p_["correlation"].to_numpy(float)) for p_ in kept])
    neither = np.concatenate([(p_[["class_a", "class_b"]] == NEITHER).to_numpy().mean(1) for p_ in kept])
    per_seed = [float(r) for r in _odds_ratio(counts)]
    per_side = {s: float(_odds_ratio(sum(_pair_contributions(p_, (s,)).sum(0) for p_ in kept)))
                for s in ("class_a", "class_b")}
    return {"odds_ratio": float(_odds_ratio(total)), "ci_low": float(lo), "ci_high": float(hi), "p": float(min(p, 1.0)),
            "per_seed": per_seed, "seed_min": min(per_seed), "seed_max": max(per_seed), "per_side": per_side,
            "counts": {"top": {DATASET_VIEW: int(total[0]), FINDING: int(total[1])},
                       "rest": {DATASET_VIEW: int(total[2]), FINDING: int(total[3])}},
            "neither_share": {q: float(neither[quartile == q].mean()) for q in (1, 2, 3, 4)},
            "n_pairs": [len(p_) for p_ in kept], "n_undefined": undefined}


def shared_content_decision(results: Mapping[str, dict]) -> dict:
    """P2.2 over all tested settings: the criterion is met if every interval excludes 1, and the largest p enters the
    Holm correction. ``direction`` says whether all odds ratios lie on one side of 1; the test is two-sided, so a
    difference in direction does not fail the criterion but has to be reported. Raises ValueError if empty."""
    if not results:
        raise ValueError("no settings")
    above, below = [r["ci_low"] > 1 for r in results.values()], [r["ci_high"] < 1 for r in results.values()]
    met = all(a or b for a, b in zip(above, below))
    return {"criterion_met": met, "p": max(r["p"] for r in results.values()),
            "direction": "differs" if any(above) and any(below) else "same" if met else "unclear"}
