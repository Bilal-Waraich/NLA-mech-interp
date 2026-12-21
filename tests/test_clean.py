"""Run table of the clean-harvest SAEs (``medinterp.clean``)."""
from __future__ import annotations

from medinterp.clean import CLEAN_RELU_L1_GRID, ENCODERS, clean_table, relu_rows
from medinterp.sweep import CORE_SETTINGS


def test_every_encoder_gets_the_same_rows():
    t = clean_table()
    t = t[~t.phase.isin(["c-l1ctl", "c-recipe"])]     # these run on UMedPT and its random copy only
    per = t.groupby("encoder").apply(lambda g: tuple(zip(g.phase, g.d_sae, g.k, g.init_seed, g.l1_coeff,
                                                          g.normalisation, g.architecture)))
    assert len(set(per)) == 1 and set(t.encoder) == set(ENCODERS)
    assert t.encoder.iloc[0] == "umedpt"


def test_row_counts_and_normalisations_per_encoder():
    g = clean_table(["umedpt"])
    counts = g.groupby("phase").size().to_dict()
    assert counts == {"c-btk": 60, "c-mat": 20, "c-rcal": 16, "c-wht": 20, "c-rcal2": 16, "c-l1ctl": 6,
                      "c-recipe": 24}
    assert set(g[g.phase == "c-wht"].normalisation) == {"whitened"}
    assert set(g[g.phase != "c-wht"].normalisation) == {"balanced_global"}
    assert set(zip(g[g.phase == "c-wht"].d_sae, g[g.phase == "c-wht"].k)) == set(CORE_SETTINGS)
    assert g.run_id.is_unique and list(g.row) == list(range(len(g)))


def test_relu_rows_use_the_encoders_own_coefficients():
    coef = {s: 0.1 * (i + 1) for i, s in enumerate(CORE_SETTINGS)}
    rows = relu_rows("raddino", coef)
    assert len(rows) == 20 and all(r["encoder"] == "raddino" for r in rows)
    assert {(r["d_sae"], r["k"], r["l1_coeff"]) for r in rows} == {(d, k, c) for (d, k), c in coef.items()}


def test_rows_added_later_keep_the_numbers_of_finished_runs():
    t = clean_table()
    assert set(t.phase[:928]) == {"c-btk", "c-mat", "c-rcal", "c-wht"}
    assert set(t.phase[928:1068]) == {"c-rcal2", "c-l1ctl"} and set(t.phase[1068:]) == {"c-recipe"}
    assert t.run_id.iloc[81] == "umedpt_mean_d1024_k1024_s20000_relul1_0.0495_i0_b0"


def test_rescaled_grid_covers_the_coefficients_picked_on_the_development_data():
    for c in (0.135, 0.223, 0.367):
        assert min(CLEAN_RELU_L1_GRID) < c / 32 < max(CLEAN_RELU_L1_GRID)


def test_l1_control_differs_from_its_reference_only_in_the_coefficient():
    t = clean_table(["umedpt"])
    control = t[t.phase == "c-l1ctl"]
    same = ["d_sae", "k", "steps", "init_seed", "data_seed", "sampling", "architecture", "encoder", "normalisation",
            "checkpoints", "data_fraction", "decoder", "projection"]
    for row in control.itertuples():
        ref = t[(t.phase == "c-btk") & (t.d_sae == row.d_sae) & (t.k == row.k) & (t.init_seed == row.init_seed)]
        assert len(ref) == 1 and all(ref.iloc[0][c] == getattr(row, c) for c in same)
        assert abs(ref.iloc[0].l1_coeff / row.l1_coeff - 32) < 1e-9


def test_recipe_check_changes_one_value_of_ref_at_a_time_and_earlier_rows_stay_thesis():
    t = clean_table()
    check = t[t.phase == "c-recipe"]
    assert len(check) == 48 and (check.l1_coeff == 0).all()
    assert set(t[t.phase != "c-recipe"].recipe) == {"thesis"}
    per_recipe = check.groupby("recipe").apply(lambda g: sorted(zip(g.encoder, g.d_sae, g.k, g.init_seed)))
    assert len(set(map(tuple, per_recipe))) == 1
    assert check.row.min() > t[t.phase == "c-l1ctl"].row.max()
