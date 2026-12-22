"""P2.2 (protocol section 6, operational details): permutation-adjusted classes and the two-level bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from medinterp.eval.cross_model import (DATASET_VIEW, FINDING, NEITHER, contrasts_from_table, correlation_quartiles,
                                        latent_associations, permuted_associations, shared_content,
                                        shared_content_decision)
from medinterp.eval.metrics import auroc_columns

N_PERM, Q = 200, 0.95


def _image_table(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    half = n // 2
    t = pd.DataFrame({"dataset": ["chexpert"] * half + ["rsna"] * half, "split": "val",
                      "opacity": rng.integers(0, 2, n).astype(float), "tb": np.nan,
                      "view": ["PA"] * half + list(rng.choice(["AP", "PA"], half))})
    t.loc[rng.choice(n, 40, replace=False), "opacity"] = np.nan
    t["Edema"] = np.where(t.dataset == "chexpert", rng.choice([1.0, -1.0, np.nan, 0.0], n), np.nan)
    return t


def _codes(table: pd.DataFrame, seed=1) -> np.ndarray:
    """Latents: 0 dataset, 1 view, 2 opacity in RSNA only, 3 Edema, 4 never fires, 5-104 information-free."""
    rng = np.random.default_rng(seed)
    noise = lambda: rng.normal(size=len(table)) * 0.3
    planted = [(table.dataset == "rsna") + noise(), (table.view == "AP") + noise(),
               ((table.dataset == "rsna") & (table.opacity == 1)) + noise(), (table.Edema == 1) + noise(),
               np.zeros(len(table))]
    free = np.maximum(rng.normal(size=(len(table), 100)) - 0.5, 0)
    return np.column_stack([np.maximum(np.asarray(p, float), 0) for p in planted] + [free]).astype(np.float32)


def test_contrasts_follow_the_protocol_sides():
    t = _image_table()
    finding, dataset_view = contrasts_from_table(t)
    assert set(finding) == {"opacity_chexpert", "opacity_rsna", "Edema"}        # no TB labels in this table
    assert set(dataset_view) == {"dataset_chexpert", "dataset_rsna", "view"}
    assert np.isnan(finding["opacity_rsna"][t.dataset == "chexpert"]).all()
    chex = (t.dataset == "chexpert").to_numpy()
    edema = finding["Edema"]
    assert np.isnan(edema[~chex]).all() and np.isnan(edema[chex & (t.Edema == -1)]).all()   # uncertain left out
    assert (edema[chex & t.Edema.isna()] == 0).all()                                        # not mentioned = negative
    assert not np.isnan(dataset_view["dataset_rsna"]).any()


def test_permuted_associations_match_a_direct_recomputation():
    rng = np.random.default_rng(0)
    x = np.maximum(rng.normal(size=(60, 7)), 0).astype(np.float32)                          # ties at zero
    y = np.where(np.arange(60) < 10, np.nan, rng.integers(0, 2, 60).astype(float))
    observed, permuted = permuted_associations(x, y, 25, np.random.default_rng(3))
    ok = np.isfinite(y)
    np.testing.assert_allclose(observed, 2 * np.abs(auroc_columns(x[ok], y[ok] == 1) - 0.5), atol=1e-6)
    check = np.random.default_rng(3)
    for p in range(25):
        direct = 2 * np.abs(auroc_columns(x[ok], check.permutation(y[ok] == 1)) - 0.5)
        np.testing.assert_allclose(permuted[p], direct, atol=1e-6)


def test_planted_latents_get_their_class_and_free_latents_are_mostly_neither():
    t = _image_table()
    out = latent_associations(_codes(t), *contrasts_from_table(t), n_permutations=N_PERM, quantile=Q, seed=0)
    assert list(out["class"][:5]) == [DATASET_VIEW, DATASET_VIEW, FINDING, FINDING, NEITHER]
    assert out.finding_best[2] == "opacity_rsna" and out.finding_best[3] == "Edema"
    assert out.dataset_view_best[1] == "view"
    free = out["class"][5:]
    assert (free == NEITHER).mean() > 0.8
    # Raw maxima class every one of them, which is what the adjustment removes.
    assert not np.allclose(out.finding_score[5:], 0)
    np.testing.assert_allclose(out.finding_adjusted, out.finding_score - out.finding_null, atol=1e-12)


def test_class_needs_a_positive_adjusted_score():
    t = _image_table()
    out = latent_associations(_codes(t), *contrasts_from_table(t), n_permutations=N_PERM, quantile=Q, seed=0)
    f, d = out.finding_adjusted, out.dataset_view_adjusted
    expected = np.where((d > 0) & (d > f), DATASET_VIEW, np.where((f > 0) & (f > d), FINDING, NEITHER))
    assert (out["class"] == expected).all()


def test_adding_a_contrast_does_not_change_the_permutations_of_the_others():
    t = _image_table()
    finding, dv = contrasts_from_table(t)
    a = latent_associations(_codes(t), finding, dv, N_PERM, Q, seed=0)
    b = latent_associations(_codes(t), {"opacity_rsna": finding["opacity_rsna"]}, dv, N_PERM, Q, seed=0)
    np.testing.assert_array_equal(a.dataset_view_null, b.dataset_view_null)


def test_a_side_without_a_usable_contrast_is_refused():
    t = _image_table()
    finding, dv = contrasts_from_table(t)
    with pytest.raises(ValueError, match="finding"):
        latent_associations(_codes(t), {"x": np.full(len(t), np.nan)}, dv, N_PERM, Q, seed=0)
    with pytest.raises(ValueError, match="images"):
        latent_associations(_codes(t)[:-1], finding, dv, N_PERM, Q, seed=0)


def _pairs(n=200, p_top=(0.6, 0.2), p_rest=(0.2, 0.6), seed=0) -> pd.DataFrame:
    """Matched pairs whose best quarter has class shares ``p_top`` (dataset or view, finding), the rest ``p_rest``."""
    rng = np.random.default_rng(seed)
    corr = np.sort(rng.random(n))[::-1]
    top = np.arange(n) < n // 4
    draw = lambda p: rng.choice([DATASET_VIEW, FINDING, NEITHER], p=[*p, 1 - sum(p)])
    return pd.DataFrame({"correlation": corr, "class_a": [draw(p_top if t else p_rest) for t in top],
                         "class_b": [draw(p_top if t else p_rest) for t in top]})


def test_quartiles_are_four_equal_groups_with_the_best_pairs_in_the_fourth():
    q = correlation_quartiles(np.arange(100.0))
    assert [int((q == i).sum()) for i in (1, 2, 3, 4)] == [25] * 4 and (q[75:] == 4).all()


def test_odds_ratio_pools_counts_over_seeds_and_both_encoders_with_half_added():
    a = pd.DataFrame({"correlation": [0.9, 0.1, 0.2, 0.3], "class_a": [DATASET_VIEW, FINDING, FINDING, NEITHER],
                      "class_b": [DATASET_VIEW, DATASET_VIEW, FINDING, FINDING]})
    b = a.assign(class_a=[FINDING, FINDING, NEITHER, NEITHER])
    r = shared_content([a, b], n_resamples=50, confidence=0.95, seed=0)
    # Top: dataset/view 2 + 1, finding 0 + 1. Rest: dataset/view 1 + 1, finding 2 + 2 (A: 2, 1; B: 2, 2).
    assert r["counts"] == {"top": {DATASET_VIEW: 3, FINDING: 1}, "rest": {DATASET_VIEW: 2, FINDING: 7}}
    assert r["odds_ratio"] == pytest.approx((3.5 / 1.5) / (2.5 / 7.5))
    assert len(r["per_seed"]) == 2 and r["per_seed"][0] == pytest.approx((2.5 / 0.5) / (1.5 / 4.5))
    assert r["seed_min"] == min(r["per_seed"]) and r["seed_max"] == max(r["per_seed"])


def test_planted_difference_is_found_and_no_difference_is_not():
    planted = shared_content([_pairs(seed=s) for s in range(5)], 2000, 0.95, seed=0)
    assert planted["ci_low"] > 1 and planted["p"] == pytest.approx(2 / 2001)
    reverse = shared_content([_pairs(p_top=(0.2, 0.6), p_rest=(0.6, 0.2), seed=s) for s in range(5)], 2000, 0.95, 0)
    assert reverse["ci_high"] < 1 and reverse["p"] == pytest.approx(2 / 2001)                      # two-sided
    same = shared_content([_pairs(p_top=(0.3, 0.3), p_rest=(0.3, 0.3), seed=s) for s in range(5)], 2000, 0.95, 0)
    assert same["ci_low"] < 1 < same["ci_high"] and same["p"] > 0.05


def test_seeds_that_disagree_widen_the_interval():
    agree = [_pairs(seed=s) for s in range(4)]
    disagree = agree[:2] + [_pairs(p_top=(0.2, 0.6), p_rest=(0.6, 0.2), seed=s) for s in (2, 3)]
    width = lambda r: np.log(r["ci_high"]) - np.log(r["ci_low"])
    assert width(shared_content(disagree, 1000, 0.95, 0)) > 2 * width(shared_content(agree, 1000, 0.95, 0))


def test_neither_is_reported_per_quartile_and_undefined_correlations_are_counted():
    p = _pairs(n=100)
    p.loc[p.index[:25], ["class_a", "class_b"]] = NEITHER
    p.loc[len(p)] = [np.nan, FINDING, FINDING]                    # a latent that never fires on the scored images
    r = shared_content([p], 50, 0.95, 0)
    assert r["neither_share"][4] == 1.0 and r["neither_share"][1] < 1 and r["n_undefined"] == [1]
    with pytest.raises(ValueError, match="class"):
        shared_content([p.assign(class_a="other")], 50, 0.95, 0)


def test_the_decision_takes_the_worst_setting_and_needs_one_direction():
    up, down = {"ci_low": 1.2, "ci_high": 3.0, "p": 0.001}, {"ci_low": 0.2, "ci_high": 0.7, "p": 0.002}
    unclear = {"ci_low": 0.8, "ci_high": 1.5, "p": 0.4}
    assert shared_content_decision({"a": up, "b": up}) == {"criterion_met": True, "p": 0.001, "direction": "same"}
    assert shared_content_decision({"a": up, "b": unclear})["p"] == 0.4
    assert not shared_content_decision({"a": up, "b": unclear})["criterion_met"]
    assert shared_content_decision({"a": up, "b": down})["direction"] == "differs"


def test_codes_of_chosen_rows_equal_the_full_pass(tmp_path):
    from medinterp.data.harvest_reader import HarvestActivations
    from medinterp.dictionaries.baselines import random_sae
    from medinterp.eval.image_codes import image_max_codes, image_max_codes_of_rows
    rng = np.random.default_rng(0)
    masks = {}
    for name, n in (("a", 30), ("b", 20)):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "tokens.npy", rng.normal(size=(n, 4, 8)).astype(np.float16))
        np.save(tmp_path / name / "rows.npy", np.arange(n))
        masks[name] = {"train": np.arange(n) < n // 2, "val": np.arange(n) >= n // 2}
    acts, enc = HarvestActivations(tmp_path, masks, datasets=["a", "b"]), random_sae(8, 16, 2, seed=0)
    rows = {d: np.flatnonzero(m["val"]) for d, m in masks.items()}
    full = image_max_codes(acts, enc)
    chosen = image_max_codes_of_rows(acts, enc, rows, images_per_chunk=7)
    np.testing.assert_allclose(chosen, np.concatenate([full[d][rows[d]] for d in rows]), rtol=2e-3, atol=1e-6)
