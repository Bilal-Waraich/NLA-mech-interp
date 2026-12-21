"""Reading of the L1 control on the clean harvest (``medinterp.eval.l1_control``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from medinterp.clean import clean_table
from medinterp.data.harvest_reader import HarvestActivations
from medinterp.dictionaries.sae import TopKSAE
from medinterp.eval.l1_control import (CONTROL, FINISHED, MATCHED, control_runs, control_summary, evaluate_setting,
                                       seed_pairs_by_arm)
from medinterp.sweep import save_dictionary

D, PATCHES, D_SAE, K = 8, 4, 16, 2


def test_control_is_read_against_every_finished_seed_of_its_settings():
    runs = control_runs(clean_table())
    ctl, fin = runs[runs.arm == CONTROL], runs[runs.arm == FINISHED]
    assert len(ctl) == 12 and set(fin.phase) == {"c-btk"}
    per_setting = fin.groupby(["encoder", "d_sae", "k"]).init_seed.apply(sorted)
    assert len(per_setting) == 4 and all(s == [0, 1, 2, 3, 4] for s in per_setting)
    assert set(fin.normalisation) == set(ctl.normalisation) == {"balanced_global"}


def test_control_without_finished_seeds_is_refused():
    t = clean_table()
    with pytest.raises(ValueError, match="fewer than two finished seeds"):
        control_runs(t[~((t.phase == "c-btk") & (t.d_sae == 4096) & (t.k == 32) & (t.init_seed > 0))])


def test_pairs_within_each_arm_and_matched_by_seed():
    pairs = seed_pairs_by_arm([0, 1, 2, 3, 4], [0, 1, 2])
    kinds = pd.Series([p[0] for p in pairs]).value_counts().to_dict()
    assert kinds == {FINISHED: 10, CONTROL: 3, MATCHED: 3}
    assert [p[1:] for p in pairs if p[0] == MATCHED] == [(0, 0), (1, 1), (2, 2)]
    with pytest.raises(ValueError, match="without a finished SAE"):
        seed_pairs_by_arm([0, 1], [0, 2])


def _harvest(tmp_path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    folder = tmp_path / "harvest" / "a"
    folder.mkdir(parents=True)
    np.save(folder / "tokens.npy", rng.normal(size=(n, PATCHES, D)).astype(np.float16))
    np.save(folder / "rows.npy", np.arange(n))
    train = np.zeros(n, bool)
    train[: n // 2] = True
    masks = {"a": {"train": train, "val": ~train, "test": np.zeros(n, bool)}}
    return HarvestActivations(tmp_path / "harvest", masks, "balanced_global", datasets=["a"]), masks


def _sae(seed):
    # Seeds are small perturbations of one dictionary, so the finished arm's seed pairs have S near 1.
    w = torch.randn(D_SAE, D, generator=torch.Generator().manual_seed(0))
    w = w + 0.01 * torch.randn(D_SAE, D, generator=torch.Generator().manual_seed(100 + seed))
    return TopKSAE(w.T.contiguous(), torch.zeros(D_SAE), w, torch.zeros(D), K)


def _runs(tmp_path, control_sae):
    rows, dirs = [], {}
    for arm, seeds in ((FINISHED, [0, 1, 2]), (CONTROL, [0, 1])):
        for s in seeds:
            run_id = f"{arm}_{s}"
            sae = _sae(s) if arm == FINISHED else control_sae(s)
            save_dictionary(sae, tmp_path / run_id / "step_10", {"k": K})
            dirs[run_id] = tmp_path / run_id
            rows.append({"encoder": "e", "d_sae": D_SAE, "k": K, "steps": 10, "init_seed": s, "arm": arm,
                         "run_id": run_id})
    return pd.DataFrame(rows), dirs


def test_a_control_identical_to_its_seed_is_inside_every_range(tmp_path):
    reader, masks = _harvest(tmp_path)
    runs, dirs = _runs(tmp_path, _sae)
    per_sae, pairs = evaluate_setting(runs, dirs, reader, masks, "cpu", 0.7, log=lambda m: None)
    pairs = pd.DataFrame(pairs)
    assert (pairs[pairs.kind == MATCHED].S == 1.0).all()
    summary = control_summary(pd.DataFrame(per_sae), pairs).set_index("measure")
    assert not summary.drop(index="S_matched").outside_range.any()
    assert summary.loc["S_matched", "control_min"] == 1.0


def test_a_control_unrelated_to_its_seed_is_flagged_on_matched_S(tmp_path):
    reader, masks = _harvest(tmp_path)
    # A rotation of the whole decoder keeps its geometry but moves every row away from its seed partner.
    q = torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(9)))[0]

    def rotated(s):
        w = _sae(s).W_dec @ q
        return TopKSAE(w.T.contiguous(), torch.zeros(D_SAE), w, torch.zeros(D), K)

    runs, dirs = _runs(tmp_path, rotated)
    per_sae, pairs = evaluate_setting(runs, dirs, reader, masks, "cpu", 0.99, log=lambda m: None)
    pairs = pd.DataFrame(pairs)
    finished = pairs[pairs.kind == FINISHED].S
    summary = control_summary(pd.DataFrame(per_sae), pairs).set_index("measure")
    assert finished.min() == 1.0
    assert summary.loc["S_matched", "control_max"] < 1.0 and summary.loc["S_matched", "outside_range"]
    assert len(pairs) == 3 + 1 + 2


def test_trained_minus_random_rows_pair_seeds_and_seed_pairs():
    per_sae = pd.DataFrame([
        {"encoder": e, "d_sae": 4, "k": 1, "arm": arm, "seed": s, "mean_l0": 1.0, "dead_share": 0.0,
         "fve": base + 0.01 * s + (0.1 if arm == CONTROL and e == "r" else 0.0)}
        for e, base in (("t", 0.9), ("r", 0.5)) for arm, seeds in ((FINISHED, [0, 1, 2]), (CONTROL, [0, 1]))
        for s in seeds])
    pairs = pd.DataFrame([
        {"encoder": e, "d_sae": 4, "k": 1, "kind": kind, "seed_a": a, "seed_b": b, "S": val}
        for e, val in (("t", 0.6), ("r", 0.2))
        for kind, a, b in seed_pairs_by_arm([0, 1, 2], [0, 1])])
    s = control_summary(per_sae, pairs, trained="t", random="r")
    diff = s[s.encoder == "t-minus-r"].set_index("measure")
    assert diff.loc["fve", "finished_min"] == pytest.approx(0.4) and diff.loc["fve", "finished_max"] == pytest.approx(0.4)
    assert diff.loc["fve", "control_min"] == pytest.approx(0.3) and diff.loc["fve", "outside_range"]
    assert diff.loc["S", "control_mean"] == pytest.approx(0.4) and not diff.loc["S", "outside_range"]
    assert diff.loc["fve", "n_finished"] == 3 and diff.loc["S", "n_finished"] == 3


def test_recipe_arms_are_selected_by_phase_and_recipe():
    t = clean_table()
    runs = control_runs(t, "c-recipe", "ref-lrw", "c-recipe", "ref")
    assert set(runs[runs.arm == CONTROL].recipe) == {"ref-lrw"} and set(runs[runs.arm == FINISHED].recipe) == {"ref"}
    assert len(runs) == 24
    vs_thesis = control_runs(t, "c-recipe", "ref", "c-btk", None)
    assert set(vs_thesis[vs_thesis.arm == FINISHED].recipe) == {"thesis"} and len(vs_thesis) == 12 + 20
    with pytest.raises(ValueError, match="no rows"):
        control_runs(t, "c-recipe", "bogus", "c-btk", None)


def test_trained_minus_random_has_no_matched_row():
    per_sae = pd.DataFrame([{"encoder": e, "d_sae": 4, "k": 1, "arm": arm, "seed": s, "mean_l0": 1.0,
                             "dead_share": 0.0, "fve": 0.5}
                            for e in ("umedpt", "umedpt_random") for arm, seeds in ((FINISHED, [0, 1, 2]),
                                                                                    (CONTROL, [0, 1])) for s in seeds])
    pairs = pd.DataFrame([{"encoder": e, "d_sae": 4, "k": 1, "kind": kind, "seed_a": a, "seed_b": b, "S": 0.3}
                          for e in ("umedpt", "umedpt_random") for kind, a, b in seed_pairs_by_arm([0, 1, 2], [0, 1])])
    s = control_summary(per_sae, pairs)
    diff = s[s.encoder == "umedpt-minus-umedpt_random"]
    assert "S_matched" not in set(diff.measure) and "S" in set(diff.measure)
