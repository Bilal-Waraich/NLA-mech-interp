"""Normalisation diagnostics (``medinterp.eval.normalisation_diagnostics``) on data with known answers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from medinterp.eval.normalisation_diagnostics import (balanced_moments, dead_at_init, diagnostics,
                                                      geometric_median, mean_distances, mean_median,
                                                      spectrum_measures,
                                                      token_sample)


def _source(x: np.ndarray, chunk: int = 7):
    return lambda: (x[i:i + chunk] for i in range(0, len(x), chunk))


def test_balanced_moments_weights_datasets_equally_and_measures_spread():
    a = np.zeros((90, 3)) + np.array([1.0, 0, 0])
    b = np.zeros((10, 3)) + np.array([-1.0, 0, 0])
    mom = balanced_moments({"a": _source(a), "b": _source(b)})
    assert np.allclose(mom["balanced_mean"], 0.0)
    assert np.allclose(mom["pooled_mean"], [0.8, 0, 0])
    assert mom["spread"] == pytest.approx(1.0)          # every token is at distance 1 from the balanced mean
    assert mom["n_tokens"] == 100


def test_spectrum_measures_count_equal_directions():
    iso = np.diag([1.0, 1.0, 1.0, 0.0])
    m = spectrum_measures(iso)
    assert m["participation_ratio"] == pytest.approx(3.0)
    assert m["effective_rank"] == pytest.approx(3.0)
    one = spectrum_measures(np.diag([5.0, 0, 0]))
    assert one["participation_ratio"] == pytest.approx(1.0) and one["effective_rank"] == pytest.approx(1.0)


def test_eigen_effective_rank_weights_large_directions_more_than_singular_values_do():
    m = spectrum_measures(np.diag([4.0, 1.0]))
    p_eig = np.array([0.8, 0.2])
    p_sv = np.array([2.0, 1.0]) / 3.0
    assert m["effective_rank_eigen"] == pytest.approx(np.exp(-(p_eig * np.log(p_eig)).sum()))
    assert m["effective_rank"] == pytest.approx(np.exp(-(p_sv * np.log(p_sv)).sum()))
    assert m["effective_rank_eigen"] < m["effective_rank"]


def test_mean_median_reports_norm_ratio_and_cosine():
    out = mean_median(np.array([2.0, 0.0]), np.array([1.0, 1.0]))
    assert out["norm_ratio"] == pytest.approx(2.0 / np.sqrt(2.0))
    assert out["cosine"] == pytest.approx(1.0 / np.sqrt(2.0))


def test_geometric_median_resists_an_outlier_that_moves_the_mean():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.normal(size=(200, 2)) * 0.1, [[1000.0, 0.0]]])
    med, it = geometric_median(pts, np.ones(len(pts)), pts.mean(0))
    assert np.linalg.norm(med) < 0.05 < np.linalg.norm(pts.mean(0))
    assert it < 200


def test_token_sample_is_seeded_and_balances_weights():
    a, b = np.arange(300.0).reshape(100, 3), np.arange(30.0).reshape(10, 3) + 1000
    p1, w1 = token_sample({"a": _source(a), "b": _source(b)}, per_dataset=20, seed=3)
    p2, _ = token_sample({"a": _source(a), "b": _source(b)}, per_dataset=20, seed=3)
    assert np.array_equal(p1, p2) and p1.shape == (30, 3)
    assert w1[:20].sum() == pytest.approx(1.0) and w1[20:].sum() == pytest.approx(1.0)
    assert {tuple(r) for r in p1[:20]} <= {tuple(r) for r in a}


def test_dead_at_init_counts_latents_that_never_fire():
    # All tokens identical: exactly k latents ever enter the top-k.
    x = torch.ones(50, 8)
    dead = dead_at_init([x[:25], x[25:]], 8, [(64, 4)], seed=0)
    assert dead["64_k4"] == pytest.approx(1 - 4 / 64)


def test_mean_distances_in_units_of_spread():
    d = mean_distances({"x": np.zeros(2), "y": np.array([3.0, 4.0])}, spread=2.5)
    assert d == {"x-y": pytest.approx(2.0)}


def test_diagnostics_runs_end_to_end():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(120, 6)) + 2, rng.normal(size=(80, 6)) - 2
    sources = {"a": _source(a), "b": _source(b)}
    norm = lambda: (torch.from_numpy(x) for x in (a, b))  # noqa: E731 (stand-in for the reader's chunks)
    out = diagnostics(sources, norm, [(32, 2)], sample_per_dataset=50, further_means={"ext": np.ones(6)})
    assert out["gamma"] < 0.1                       # the balanced mean is near the origin here
    assert 1 <= out["participation_ratio"] <= 6
    assert set(out["mean_distances_in_spread"]) == {"core_balanced-core_pooled", "core_balanced-ext",
                                                     "core_pooled-ext"}
    assert out["median_sample"] == 100 and out["geometric_median"].shape == (6,)
