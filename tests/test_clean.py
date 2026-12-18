"""Run table of the clean-harvest SAEs (``medinterp.clean``)."""
from __future__ import annotations

from medinterp.clean import ENCODERS, clean_table, relu_rows
from medinterp.sweep import CORE_SETTINGS


def test_every_encoder_gets_the_same_rows():
    t = clean_table()
    per = t.groupby("encoder").apply(lambda g: tuple(zip(g.phase, g.d_sae, g.k, g.init_seed, g.l1_coeff,
                                                          g.normalisation, g.architecture)))
    assert len(set(per)) == 1 and set(t.encoder) == set(ENCODERS)
    assert t.encoder.iloc[0] == "umedpt"


def test_row_counts_and_normalisations_per_encoder():
    g = clean_table(["umedpt"])
    counts = g.groupby("phase").size().to_dict()
    assert counts == {"c-btk": 60, "c-mat": 20, "c-rcal": 16, "c-wht": 20}
    assert set(g[g.phase == "c-wht"].normalisation) == {"whitened"}
    assert set(g[g.phase != "c-wht"].normalisation) == {"balanced_global"}
    assert set(zip(g[g.phase == "c-wht"].d_sae, g[g.phase == "c-wht"].k)) == set(CORE_SETTINGS)
    assert g.run_id.is_unique and list(g.row) == list(range(len(g)))


def test_relu_rows_use_the_encoders_own_coefficients():
    coef = {s: 0.1 * (i + 1) for i, s in enumerate(CORE_SETTINGS)}
    rows = relu_rows("raddino", coef)
    assert len(rows) == 20 and all(r["encoder"] == "raddino" for r in rows)
    assert {(r["d_sae"], r["k"], r["l1_coeff"]) for r in rows} == {(d, k, c) for (d, k), c in coef.items()}
