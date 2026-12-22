"""Trained dictionaries against each kind of null on its own (protocol section 3, "Test per null kind").

  NULL_KINDS            how each null kind is tested: ``SEEDED`` kinds by the exact permutation p of the rank sum over
                        seeds, ``DETERMINISTIC`` kinds by the paired cluster bootstrap of every trained seed
  paired_difference_p   one-sided bootstrap p of "trained beats null" from two sets of paired resamples
  null_kind_tests       one row per null kind: gap, separation and p
  intersection_union_p  the p a hypothesis enters the Holm correction with
  p11_by_null_kind      the rows of ``null_kind_tests`` for P1.1, per dictionary size and k
  p11_decision          P1.1's criterion and p over the settings that decide it

``sweep_eval.p11_table`` keeps the development data's pooled test; the two are not compared. Margins and the largest
deciding k are passed in by the caller.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .stats import complete_separation

SEEDED, DETERMINISTIC = "seeded", "deterministic"
# Keys are the ``dictionary_kind`` values the evaluation scripts write.
NULL_KINDS = {"random_sae": SEEDED, "frozen_isotropic": SEEDED, "frozen_covariance": SEEDED, "soft_frozen": SEEDED,
              "random_weight_copy": SEEDED, "signed_pca": DETERMINISTIC, "signed_basis": DETERMINISTIC}


def paired_difference_p(trained: np.ndarray, null: np.ndarray) -> float:
    """Share of resamples with ``trained - null`` at or below 0, with the +1 correction, so it is never 0.

    Both arrays must hold the statistic on the same resamples in the same order (``cluster_bootstrap`` with the same
    groups, seed and number of resamples). Raises ValueError for different lengths or NaN values.
    """
    trained, null = np.asarray(trained, dtype=float), np.asarray(null, dtype=float)
    if trained.shape != null.shape or trained.ndim != 1:
        raise ValueError(f"paired samples must come from the same resamples, got shapes {trained.shape}, {null.shape}")
    if np.isnan(trained).any() or np.isnan(null).any():
        raise ValueError("bootstrap samples contain NaN")
    return float((1 + np.sum(trained - null <= 0)) / (trained.size + 1))


def null_kind_tests(trained: Mapping[str, float], nulls: Mapping[str, float], kinds: Mapping[str, str],
                    samples: Mapping[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Test the trained seeds against every null kind separately; larger values are better.

    Parameters:
      trained  value per trained dictionary (one per seed)
      nulls    value per null dictionary
      kinds    null dictionary -> key of ``NULL_KINDS``
      samples  bootstrap samples per dictionary name; needed only where a deterministic kind is present
    Returns one row per kind with ``gap`` (worst trained minus best null of the kind), ``separated``, ``p`` and
    ``p_seed``, the trained seed whose p counts (deterministic kinds). For a deterministic kind ``separated`` is a
    description and does not enter ``p``.
    Raises ValueError for an unknown kind, a deterministic kind with more than one dictionary, or missing samples.
    """
    if not trained or not nulls:
        raise ValueError("need at least one trained and one null dictionary")
    unknown = sorted({kinds[n] for n in nulls} - set(NULL_KINDS))
    if unknown:
        raise ValueError(f"unknown null kind {unknown}; known: {sorted(NULL_KINDS)}")
    rows = []
    for kind in dict.fromkeys(kinds[n] for n in nulls):
        members = [n for n in nulls if kinds[n] == kind]
        separation = complete_separation(list(trained.values()), [nulls[n] for n in members])
        best = max(members, key=lambda n: nulls[n])
        p, p_seed = separation.p_value, None
        if NULL_KINDS[kind] == DETERMINISTIC:
            if len(members) != 1:
                raise ValueError(f"{kind}: a deterministic null is one dictionary, got {members}")
            missing = [n for n in (*trained, best) if samples is None or n not in samples]
            if missing:
                raise ValueError(f"{kind}: bootstrap samples missing for {missing}")
            per_seed = {t: paired_difference_p(samples[t], samples[best]) for t in trained}
            p_seed = max(per_seed, key=per_seed.get)
            p = per_seed[p_seed]
        rows.append({"null_kind": kind, "test": NULL_KINDS[kind], "n_trained": len(trained), "n_null": len(members),
                     "worst_trained": min(trained.values()), "best_null": best, "best_null_value": nulls[best],
                     "gap": separation.gap, "separated": separation.separated, "p": p, "p_seed": p_seed})
    return pd.DataFrame(rows)


def intersection_union_p(p_values: Iterable[float]) -> float:
    """The largest p over a hypothesis's null kinds and settings. Raises ValueError if empty or any p is missing: an
    untested part must not be read as passed."""
    p = np.asarray(list(p_values), dtype=float)
    if p.size == 0 or np.isnan(p).any():
        raise ValueError("every null kind and setting needs a p-value")
    return float(p.max())


def p11_by_null_kind(fve: pd.DataFrame, samples: Mapping[tuple[str, int, str], np.ndarray]) -> pd.DataFrame:
    """P1.1 per (d_sae, k) and null kind.

    ``fve`` holds the rows to compare and no others (``setting, step, dictionary, dictionary_kind, d_sae, k, value``;
    trained rows have kind "trained"; ``d_sae`` and ``k`` of a null row name the trained setting it is matched to);
    ``samples`` maps (setting, step, dictionary) to the bootstrap samples of its FVE.
    Raises ValueError if a setting lacks trained or null rows.
    """
    tables = []
    for (d_sae, k), part in fve.groupby(["d_sae", "k"]):
        is_trained = part.dictionary_kind == "trained"
        trained, nulls = part[is_trained], part[~is_trained]
        if trained.empty or nulls.empty or part.dictionary.duplicated().any():
            raise ValueError(f"d{d_sae} k{k}: need trained and null rows, each dictionary once")
        named = {r.dictionary: samples[(r.setting, int(r.step), r.dictionary)] for r in part.itertuples()
                 if (r.setting, int(r.step), r.dictionary) in samples}
        table = null_kind_tests(dict(zip(trained.dictionary, trained.value)), dict(zip(nulls.dictionary, nulls.value)),
                                dict(zip(nulls.dictionary, nulls.dictionary_kind)), named)
        table.insert(0, "k", int(k))
        table.insert(0, "d_sae", int(d_sae))
        tables.append(table)
    if not tables:
        raise ValueError("no rows to compare")
    return pd.concat(tables, ignore_index=True)


def p11_decision(table: pd.DataFrame, margin: float, max_k: int) -> dict:
    """P1.1 over the settings with k <= ``max_k`` (protocol section 4).

    ``criterion_met``: the gap reaches ``margin`` against every null kind, deterministic ones included (change log
    2026-12-22), and every seeded kind is separated. ``p`` is the intersection-union p that enters the Holm correction;
    P1.1 is supported only if the criterion is met and Holm rejects. Raises ValueError if no setting decides.
    """
    decisive = table[table.k <= max_k]
    if decisive.empty:
        raise ValueError(f"no evaluated setting has k <= {max_k}")
    seeded = decisive[decisive.test == SEEDED]
    met = bool((decisive.gap >= margin).all() and seeded.separated.astype(bool).all())
    worst = decisive.loc[decisive.p.idxmax()]
    return {"criterion_met": met, "p": intersection_union_p(decisive.p), "n_tests": len(decisive),
            "smallest_gap": float(decisive.gap.min()), "largest_p_at": f"d{worst.d_sae}_k{worst.k} {worst.null_kind}"}
