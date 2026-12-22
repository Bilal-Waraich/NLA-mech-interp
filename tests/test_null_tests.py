"""Per-null-kind p-values (protocol section 3, "Test per null kind") and the P1.1 table built from them."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from medinterp.eval.null_tests import (intersection_union_p, null_kind_tests, p11_by_null_kind, p11_decision,
                                       paired_difference_p)
from medinterp.eval.stats import cluster_bootstrap, complete_separation

TRAINED = {f"seed{s}": 0.90 + 0.01 * s for s in range(5)}
RANDOM = {f"random_seed{s}": 0.50 + 0.01 * s for s in range(5)}


def _samples(values: dict[str, float], spread: float = 0.0, n: int = 1999) -> dict[str, np.ndarray]:
    noise = np.random.default_rng(0).normal(size=n) * spread          # shared: the same resample for every dictionary
    return {name: v + noise for name, v in values.items()}


def test_paired_difference_p_counts_differences_at_or_below_zero_with_the_correction():
    null = np.zeros(9)
    assert paired_difference_p(np.array([1., 1, 1, 1, 1, 1, 1, 0, -1]), null) == pytest.approx((2 + 1) / 10)
    assert paired_difference_p(np.ones(1999), np.zeros(1999)) == pytest.approx(1 / 2000)      # never exactly zero
    with pytest.raises(ValueError, match="same resamples"):
        paired_difference_p(np.ones(5), np.ones(6))
    with pytest.raises(ValueError, match="NaN"):
        paired_difference_p(np.array([1.0, np.nan]), np.zeros(2))


def test_pairing_uses_the_same_resampled_patients():
    """A constant advantage smaller than the image noise is certain when paired; unpaired resamples would hide it."""
    x = np.random.default_rng(1).normal(size=300) * 10
    groups = np.repeat(np.arange(100), 3)
    a = cluster_bootstrap(lambda i: (x[i] + 0.1).mean(), groups, 200, 0.95, seed=0).samples
    b = cluster_bootstrap(lambda i: x[i].mean(), groups, 200, 0.95, seed=0).samples
    other = cluster_bootstrap(lambda i: x[i].mean(), groups, 200, 0.95, seed=1).samples
    assert paired_difference_p(a, b) == pytest.approx(1 / 201)
    assert paired_difference_p(a, other) > 0.2


def test_each_kind_is_tested_alone_and_never_pooled():
    nulls = {**RANDOM, "signed_pca": 0.80, "signed_basis": 0.40}
    kinds = {**{n: "random_sae" for n in RANDOM}, "signed_pca": "signed_pca", "signed_basis": "signed_basis"}
    t = null_kind_tests(TRAINED, nulls, kinds, _samples({**TRAINED, **nulls}, 0.3)).set_index("null_kind")
    assert list(t.n_null) == [5, 1, 1] and set(t.index) == {"random_sae", "signed_pca", "signed_basis"}
    assert t.loc["random_sae", "p"] == pytest.approx(1 / 252)
    pooled = complete_separation(list(TRAINED.values()), list(nulls.values())).p_value
    assert t.loc["random_sae", "p"] != pytest.approx(pooled)
    assert t.loc["signed_pca", "p"] == pytest.approx(1 / 2000)          # 5 against 1 would give at best 1/6 exactly
    assert t.loc["signed_pca", "gap"] == pytest.approx(0.10) and bool(t.loc["signed_pca", "separated"])


def test_the_worst_trained_seed_counts_against_a_deterministic_null():
    samples = {**_samples(TRAINED), "signed_pca": np.full(1999, 0.5)}
    samples["seed3"] = np.r_[np.full(399, 0.4), np.full(1600, 0.93)]
    t = null_kind_tests(TRAINED, {"signed_pca": 0.5}, {"signed_pca": "signed_pca"}, samples).iloc[0]
    assert t.p == pytest.approx(400 / 2000) and t.p_seed == "seed3"


def test_seeded_kinds_need_no_samples_but_deterministic_kinds_do():
    kinds = {n: "random_sae" for n in RANDOM}
    assert null_kind_tests(TRAINED, RANDOM, kinds).p.item() == pytest.approx(1 / 252)
    with pytest.raises(ValueError, match="bootstrap samples"):
        null_kind_tests(TRAINED, {"signed_pca": 0.5}, {"signed_pca": "signed_pca"})
    with pytest.raises(ValueError, match="unknown null kind"):
        null_kind_tests(TRAINED, {"x": 0.5}, {"x": "mystery"})
    with pytest.raises(ValueError, match="one dictionary"):
        null_kind_tests(TRAINED, {"a": 0.5, "b": 0.5}, {"a": "signed_pca", "b": "signed_pca"},
                        _samples({**TRAINED, "a": 0.5, "b": 0.5}))


def test_intersection_union_takes_the_largest_p_and_refuses_gaps():
    assert intersection_union_p([0.001, 0.03, 0.004]) == 0.03
    for bad in ([], [0.01, np.nan]):
        with pytest.raises(ValueError):
            intersection_union_p(bad)


def _fve(ks=(8, 16, 32), pca=0.80):
    rows, samples = [], {}
    for k in ks:
        named = [(n, "trained", v, f"d1024_k{k}_s80000") for n, v in TRAINED.items()]
        named += [(n, "random_sae", v, f"nulls_d1024_k{k}") for n, v in RANDOM.items()]
        named += [("signed_pca", "signed_pca", pca, f"nulls_d1024_k{k}")]
        for name, kind, v, setting in named:
            step = 80_000 if kind == "trained" else 0
            rows.append({"setting": setting, "dictionary": name, "dictionary_kind": kind, "d_sae": 1024, "k": k,
                         "step": step, "value": v})
            samples[(setting, step, name)] = np.full(1999, v)
    return pd.DataFrame(rows), samples


def test_p11_table_and_decision_use_every_kind_at_every_deciding_k():
    fve, samples = _fve()
    table = p11_by_null_kind(fve, samples)
    assert len(table) == 3 * 2 and set(table.k) == {8, 16, 32}
    d = p11_decision(table, margin=0.02, max_k=16)
    assert d["criterion_met"] and d["p"] == pytest.approx(1 / 252) and d["n_tests"] == 4


def test_p11_gap_still_decides_against_a_deterministic_null():
    fve, samples = _fve(pca=0.89)                          # significant for every seed, but the gap is only 0.01
    table = p11_by_null_kind(fve, samples)
    assert table[table.null_kind == "signed_pca"].p.max() == pytest.approx(1 / 2000)
    assert not p11_decision(table, margin=0.02, max_k=16)["criterion_met"]
    assert p11_decision(table, margin=0.005, max_k=16)["criterion_met"]


def test_p11_decision_needs_a_setting_at_or_below_max_k():
    fve, samples = _fve(ks=(32,))
    with pytest.raises(ValueError, match="k <= 16"):
        p11_decision(p11_by_null_kind(fve, samples), margin=0.02, max_k=16)


def _sweep_eval():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sweep_eval", Path(__file__).parents[1] / "scripts/sweep_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sweep_table_per_kind_leaves_the_pooled_table_as_it_was():
    se = _sweep_eval()
    rows, samples = [], {}
    for name, kind, value, setting, d_sae, step in (
            [(n, "trained", v, "d1024_k8_s20000", 1024, 20_000) for n, v in TRAINED.items()]
            + [(n, "random_sae", v, "nulls_d1024_k8", 1024, 0) for n, v in RANDOM.items()]
            + [("signed_pca", "signed_pca", 0.8, "nulls_d1024_k8", 2048, 0),      # 2 * d_model latents
               ("signed_basis", "signed_basis", 0.4, "nulls_d1024_k8", 2048, 0)]):
        rows.append({"setting": setting, "dictionary": name, "dictionary_kind": kind, "d_sae": d_sae, "k": 8,
                     "step": step, "value": value})
        samples[(setting, step, name)] = np.full(1999, value)
    fve = pd.DataFrame(rows)
    pooled = se.p11_table(fve).iloc[0]
    assert pooled.n_null == 7 and pooled.p_exact == pytest.approx(1 / 792) and pooled.best_null == "signed_pca"
    by_kind, left_out = se.p11_null_kind_table(fve, samples)
    assert left_out == [] and set(by_kind.d_sae) == {1024}
    assert dict(zip(by_kind.null_kind, by_kind.n_null)) == {"random_sae": 5, "signed_pca": 1, "signed_basis": 1}
    # Caches written before samples were saved: the setting is named, not tested on part of its nulls.
    by_kind, left_out = se.p11_null_kind_table(fve, {})
    assert by_kind.empty and left_out == ["d1024_k8"]
