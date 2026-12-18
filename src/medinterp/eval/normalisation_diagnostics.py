"""Normalisation diagnostics per encoder (protocol section 2, "Diagnostics"), computed before any clean-harvest SAE.

All statistics use the core train tokens only. Datasets enter with equal weight wherever a mean is taken, as in
the ``balanced_global`` centre, so a large dataset does not set the centre on its own.

- ``gamma``: norm of the balanced mean divided by the spread, the root mean squared distance of the tokens from
  that mean (Simon et al. 2026).
- ``participation_ratio`` and ``effective_rank`` of the centred tokens: (sum of covariance eigenvalues)^2 / sum of
  squared eigenvalues, and exp of the entropy of the normalised singular values (Roy and Vetterli 2007, the
  definition ``eval.subspace.effective_rank`` uses). ``effective_rank_eigen`` is the same entropy over the normalised
  eigenvalues instead, the quantity Simon et al. (2026, section 8) compare with a share of the hidden dimension to
  find activations too low-rank for centring alone.
- ``geometric_median``: weighted Weiszfeld iteration on a seeded token sample; reported as its distance from the
  balanced mean in units of the spread around the median. The protocol's choice between mean and median is made
  from this number by a person, not here.
- ``dead_at_init``: share of latents of an untrained SAE (``baselines.random_sae``, decoder bias at zero, which is
  the centre after normalisation) that never enter the top-k on the normalised train tokens.
- ``mean_median``: norm of the balanced mean over the norm of the geometric median, and the cosine between the two
  (the quantities of Simon et al. 2026, Appendix D.5, where outlier tokens drag the mean away from the median).
- ``mean_distances``: distances between the balanced, the pooled and any further (extension) means, in units of
  the spread.
"""
from __future__ import annotations

from typing import Callable, Iterable, Iterator

import numpy as np
import torch

from ..dictionaries.baselines import random_sae

# Raw train tokens of one dataset as chunks ``[n, d]`` (float64); called again for every pass.
ChunkSource = Callable[[], Iterator[np.ndarray]]


def balanced_moments(sources: dict[str, ChunkSource]) -> dict:
    """Per-dataset means, the balanced and pooled means, the spread about the balanced mean and the covariance of
    the tokens about it (pooled over all train tokens), in one pass per dataset plus one second pass.

    Raises ValueError if a dataset has no tokens. Complexity: two passes, O(n d^2) for the second moments.
    """
    means, counts = {}, {}
    for name, chunks in sources.items():
        total, count = None, 0
        for x in chunks():
            total = x.sum(axis=0) if total is None else total + x.sum(axis=0)
            count += x.shape[0]
        if not count:
            raise ValueError(f"{name}: no train tokens")
        means[name], counts[name] = total / count, count
    balanced = np.mean(list(means.values()), axis=0)
    pooled = sum(means[n] * counts[n] for n in means) / sum(counts.values())
    d = balanced.size
    second, sq_sum, n = np.zeros((d, d)), 0.0, 0
    for chunks in sources.values():
        for x in chunks():
            c = x - balanced
            second += c.T @ c
            sq_sum += float((c * c).sum())
            n += c.shape[0]
    return {"dataset_means": means, "counts": counts, "balanced_mean": balanced, "pooled_mean": pooled,
            "spread": float(np.sqrt(sq_sum / n)), "second_moment": second / n, "n_tokens": n}


def spectrum_measures(second_moment: np.ndarray) -> dict[str, float]:
    """Participation ratio and the two effective ranks (over singular values and over eigenvalues) from the second
    moment of the centred tokens."""
    eig = np.clip(np.linalg.eigvalsh(second_moment), 0.0, None)
    participation = float(eig.sum() ** 2 / (eig ** 2).sum())
    return {"participation_ratio": participation, "effective_rank": _entropy_rank(np.sqrt(eig)),
            "effective_rank_eigen": _entropy_rank(eig)}


def _entropy_rank(values: np.ndarray) -> float:
    """exp of the entropy of ``values`` normalised to sum to one (Roy and Vetterli 2007)."""
    p = values / values.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def mean_median(mean: np.ndarray, median: np.ndarray) -> dict[str, float]:
    """Norm ratio and cosine of the mean and the geometric median (raw, uncentred vectors)."""
    nm, nmed = float(np.linalg.norm(mean)), float(np.linalg.norm(median))
    return {"norm_ratio": nm / nmed, "cosine": float(mean @ median / (nm * nmed))}


def geometric_median(points: np.ndarray, weights: np.ndarray, start: np.ndarray, max_iter: int = 200,
                     tol: float = 1e-7) -> tuple[np.ndarray, int]:
    """Weighted geometric median by Weiszfeld's iteration from ``start``; returns ``(median, iterations)``.

    Stops when a step moves less than ``tol`` times the mean distance of the points from the current estimate.
    Points that coincide with the estimate are given a tiny distance instead of dividing by zero.
    Complexity: O(max_iter * n * d).
    """
    m = start.astype(np.float64).copy()
    w = weights / weights.sum()
    for it in range(1, max_iter + 1):
        dist = np.linalg.norm(points - m, axis=1).clip(1e-12)
        coef = w / dist
        new = (coef[:, None] * points).sum(axis=0) / coef.sum()
        step = np.linalg.norm(new - m)
        m = new
        if step < tol * float((w * dist).sum()):
            return m, it
    return m, max_iter


def token_sample(sources: dict[str, ChunkSource], per_dataset: int, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Seeded sample of up to ``per_dataset`` tokens per dataset with weights that give every dataset equal total
    weight. Reservoir-free: two passes, the first counts the tokens."""
    rng = np.random.default_rng(seed)
    pts, wts = [], []
    for chunks in sources.values():
        n = sum(x.shape[0] for x in chunks())
        take = np.sort(rng.choice(n, size=min(per_dataset, n), replace=False))
        got, offset = [], 0
        for x in chunks():
            sel = take[(take >= offset) & (take < offset + x.shape[0])] - offset
            got.append(x[sel])
            offset += x.shape[0]
        sample = np.concatenate(got)
        pts.append(sample)
        wts.append(np.full(sample.shape[0], 1.0 / sample.shape[0]))
    return np.concatenate(pts), np.concatenate(wts)


@torch.no_grad()
def dead_at_init(normalised_chunks: Iterable[torch.Tensor], d_model: int, settings: Iterable[tuple[int, int]],
                 seed: int = 0) -> dict[str, float]:
    """Share of latents never in the top-k of an untrained SAE, per ``(n_latents, k)`` in ``settings``.

    ``normalised_chunks`` yields normalised train tokens ``[n, d]``; it is consumed once for all settings.
    Complexity: O(n * d * sum of n_latents).
    """
    saes = {f"{n}_k{k}": random_sae(d_model, n, k, seed) for n, k in settings}
    fired = {name: torch.zeros(sae.d_sae, dtype=torch.bool) for name, sae in saes.items()}
    for x in normalised_chunks:
        for name, sae in saes.items():
            fired[name] |= (sae.encode(x.float()) > 0).any(dim=0)
    return {name: float(1.0 - f.float().mean()) for name, f in fired.items()}


def mean_distances(means: dict[str, np.ndarray], spread: float) -> dict[str, float]:
    """Pairwise distances between the named means, in units of ``spread``."""
    names = sorted(means)
    return {f"{a}-{b}": float(np.linalg.norm(means[a] - means[b]) / spread)
            for i, a in enumerate(names) for b in names[i + 1:]}


def diagnostics(sources: dict[str, ChunkSource], normalised_chunks: Callable[[], Iterable[torch.Tensor]],
                settings: Iterable[tuple[int, int]], sample_per_dataset: int = 50_000, seed: int = 0,
                further_means: dict[str, np.ndarray] | None = None) -> dict:
    """Every diagnostic of protocol section 2 for one encoder (see the module docstring)."""
    mom = balanced_moments(sources)
    balanced, spread = mom["balanced_mean"], mom["spread"]
    points, weights = token_sample(sources, sample_per_dataset, seed)
    median, iterations = geometric_median(points, weights, balanced)
    spread_median = float(np.sqrt((weights * ((points - median) ** 2).sum(axis=1)).sum() / weights.sum()))
    means = {"core_balanced": balanced, "core_pooled": mom["pooled_mean"], **(further_means or {})}
    first = next(iter(sources.values()))
    d = next(iter(first())).shape[1]
    return {
        "n_tokens": mom["n_tokens"], "counts": mom["counts"], "spread": spread,
        "gamma": float(np.linalg.norm(balanced) / spread),
        **spectrum_measures(mom["second_moment"]),
        "median_distance_in_spread": float(np.linalg.norm(balanced - median) / spread_median),
        "mean_median": mean_median(balanced, median),
        "median_iterations": iterations, "median_sample": int(points.shape[0]),
        "dead_at_init": dead_at_init(normalised_chunks(), d, settings, seed),
        "mean_distances_in_spread": mean_distances(means, spread),
        "geometric_median": median.astype(np.float32),
    }
