"""S with its random copy, registered null and chance level (protocol section 5, "Additions of 2026-12-22")."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from medinterp.dictionaries.baselines import covariance_directions, isotropic_directions
from medinterp.eval.seed_overlap import (chance_overlap, measure_overlap, overlap_position, overlap_report)
from medinterp.eval.sweep_metrics import covariance_null, decoder_overlap
from medinterp.sweep import overlap_share

T, NULL_SEEDS, CHANCE_SEEDS = 0.7, (0, 1), (0, 1, 2, 3, 4)
FULL = torch.eye(32, dtype=torch.float64)
LOW_RANK = torch.diag(torch.tensor([1.0, 1.0] + [1e-6] * 30, dtype=torch.float64))


def _seeds(n_shared: int, n: int = 24, d: int = 32, offset: int = 0) -> dict[int, torch.Tensor]:
    """Three decoders whose first ``n_shared`` rows are the same axis directions; the others are unrelated."""
    out = {}
    for s in range(3):
        rows = isotropic_directions(n, d, seed=1000 + offset + s)
        rows[:n_shared] = torch.eye(d)[:n_shared]
        out[s] = rows
    return out


def test_chance_is_measured_between_independent_sets_under_the_rule_of_s():
    chance = chance_overlap(LOW_RANK, 24, CHANCE_SEEDS, T)
    assert len(chance) == 10
    a, b = covariance_directions(LOW_RANK, 24, 0), covariance_directions(LOW_RANK, 24, 1)
    assert chance[(0, 1)] == overlap_share(decoder_overlap(a, b), T)
    with pytest.raises(ValueError, match="two"):
        chance_overlap(LOW_RANK, 24, (0,), T)


def test_low_rank_data_make_chance_high():
    assert np.mean(list(chance_overlap(LOW_RANK, 24, CHANCE_SEEDS, T).values())) > 0.8
    assert np.mean(list(chance_overlap(FULL, 24, CHANCE_SEEDS, T).values())) < 0.05


def test_position_is_zero_at_chance_one_at_full_recurrence_and_undefined_without_room():
    assert overlap_position(0.88, 0.88) == 0 and overlap_position(1.0, 0.88) == 1
    assert overlap_position(0.2, 0.6) == pytest.approx(-1.0)                 # below chance stays visible
    assert np.isnan(overlap_position(1.0, 1.0))


def test_measured_set_holds_s_the_registered_null_and_chance():
    decoders = _seeds(n_shared=12)
    m = measure_overlap(decoders, FULL, T, NULL_SEEDS, CHANCE_SEEDS)
    assert set(m["pairs"]) == {(0, 1), (0, 2), (1, 2)}
    assert m["pairs"][(0, 1)] == overlap_share(decoder_overlap(decoders[0], decoders[1]), T) >= 0.5
    # The registered null keeps its form: the first seed's SAE against the pooled draws.
    assert m["null_share"] == overlap_share(covariance_null(decoders[0], FULL, NULL_SEEDS), T)
    assert len(m["chance"]) == 10
    with pytest.raises(ValueError, match="two seeds"):
        measure_overlap({0: decoders[0]}, FULL, T, NULL_SEEDS, CHANCE_SEEDS)


def test_report_puts_every_initialisation_next_to_the_trained_encoder():
    trained = measure_overlap(_seeds(16), FULL, T, NULL_SEEDS, CHANCE_SEEDS)
    copies = {0: measure_overlap(_seeds(4, offset=10), FULL, T, NULL_SEEDS, CHANCE_SEEDS),
              1: measure_overlap(_seeds(8, offset=20), LOW_RANK, T, NULL_SEEDS, CHANCE_SEEDS)}
    r = overlap_report(trained, copies)
    assert list(r.copy_init) == [0, 1]
    assert r.S_mean.nunique() == 1 and r.S_mean[0] == pytest.approx(np.mean(list(trained["pairs"].values())))
    assert (r.S_min <= r.S_mean).all() and (r.S_mean <= r.S_max).all() and (r.n_pairs == 3).all()
    diff = [np.mean([trained["pairs"][p] - c["pairs"][p] for p in trained["pairs"]]) for c in copies.values()]
    np.testing.assert_allclose(r.trained_minus_copy_mean, diff)
    assert r.smallest_trained_minus_copy.unique() == pytest.approx([min(diff)])
    # Every encoder is placed above its own chance level, so a low-rank copy is not flattered by its raw S.
    assert r.position[0] == pytest.approx(overlap_position(r.S_mean[0], r.chance_mean[0]))
    assert r.copy_position[1] == pytest.approx(overlap_position(r.copy_S_mean[1], r.copy_chance_mean[1]))
    assert r.copy_chance_mean[1] > 0.8 > r.copy_chance_mean[0]


def test_s_is_never_reported_alone():
    trained = measure_overlap(_seeds(16), FULL, T, NULL_SEEDS, CHANCE_SEEDS)
    with pytest.raises(ValueError, match="random-weight copy"):
        overlap_report(trained, {})


def test_differences_use_the_seed_pairs_both_have():
    trained = measure_overlap(_seeds(16), FULL, T, NULL_SEEDS, CHANCE_SEEDS)
    two = {s: d for s, d in _seeds(4, offset=10).items() if s < 2}
    r = overlap_report(trained, {0: measure_overlap(two, FULL, T, NULL_SEEDS, CHANCE_SEEDS)})
    assert r.n_shared_pairs[0] == 1
    other = {s + 7: d for s, d in _seeds(4).items()}
    with pytest.raises(ValueError, match="no seed pair in common"):
        overlap_report(trained, {0: measure_overlap(other, FULL, T, NULL_SEEDS, CHANCE_SEEDS)})
