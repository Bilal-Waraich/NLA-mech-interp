"""Reading of a control arm against a reference arm of clean-harvest SAEs: the L1 control (``c-l1ctl`` rows of ``configs/clean_v1.csv``; track A notes and
framing decision log, 2026-12-20).

The control trains BatchTopK with the fixed L1 coefficient rescaled to the clean tokens' norm, at a few core settings
and seeds, for UMedPT and its random copy. It is read against the finished ``c-btk`` SAEs of the same encoder and
setting ("finished" arm), as written before it ran:

  - per SAE: mean L0, FVE and latents dead on the val tokens
  - per seed pair: S, the share of decoder rows whose one-to-one partner reaches the P1.3 threshold, within each arm,
    and between each control SAE and the finished SAE of the same seed ("matched")
  - the trained-minus-random difference of each of these, seed by seed and pair by pair

A control value outside the finished arm's seed-to-seed range is flagged; the decision then goes back to Bilal.

The same reading serves the recipe check (``c-recipe`` rows, 2026-12-21): each recipe arm against ``ref``, and ``ref``
against the finished thesis-recipe SAEs. "finished" then names the reference arm, "control" the arm under test.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from ..dictionaries.sae import TopKSAE
from ..sweep import overlap_share, val_statistics
from .sweep_metrics import decoder_overlap

FINISHED, CONTROL, MATCHED = "finished", "control", "matched"
PER_SAE_MEASURES = ("mean_l0", "fve", "dead_share")


def _select(table: pd.DataFrame, phase: str, recipe: str | None) -> pd.DataFrame:
    rows = table[table.phase == phase]
    if recipe is not None:
        rows = rows[rows["recipe"].fillna("thesis") == recipe] if "recipe" in rows else rows.iloc[:0]
    return rows


def control_runs(table: pd.DataFrame, control_phase: str = "c-l1ctl", control_recipe: str | None = None,
                 reference_phase: str = "c-btk", reference_recipe: str | None = None) -> pd.DataFrame:
    """The control rows and the reference ("finished") rows they are read against, with a column ``arm``.

    Rows are chosen by phase and, if given, recipe. A reference row is taken when it has the encoder, normalisation,
    d_sae and k of a control row; all its seeds are taken, so the reference arm's seed-to-seed range rests on every
    seed. Raises ValueError if no control row matches, or a control setting has fewer than two reference seeds,
    which leave no range to compare with.
    """
    ctl = _select(table, control_phase, control_recipe).assign(arm=CONTROL)
    if ctl.empty:
        raise ValueError(f"no rows of phase {control_phase!r} with recipe {control_recipe!r}")
    keys = ["encoder", "normalisation", "d_sae", "k"]
    settings = ctl[keys].drop_duplicates()
    fin = _select(table, reference_phase, reference_recipe).merge(settings, on=keys).assign(arm=FINISHED)
    counts = fin.groupby(keys).size().reindex(pd.MultiIndex.from_frame(settings), fill_value=0)
    if (counts < 2).any():
        raise ValueError(f"control settings with fewer than two reference ({FINISHED!r}) seeds: {counts[counts < 2].to_dict()}")
    return pd.concat([fin, ctl], ignore_index=True)


def seed_pairs_by_arm(seeds_finished: list[int], seeds_control: list[int]) -> list[tuple[str, int, int]]:
    """(kind, seed_a, seed_b): every pair within each arm, and control seed s against finished seed s.

    In a matched pair, seed_a is the control seed and seed_b the finished seed. Raises ValueError if a control seed has
    no finished SAE of the same seed.
    """
    missing = set(seeds_control) - set(seeds_finished)
    if missing:
        raise ValueError(f"control seeds without a finished SAE of the same seed: {sorted(missing)}")
    pairs = [(FINISHED, a, b) for a, b in itertools.combinations(sorted(seeds_finished), 2)]
    pairs += [(CONTROL, a, b) for a, b in itertools.combinations(sorted(seeds_control), 2)]
    pairs += [(MATCHED, s, s) for s in sorted(seeds_control)]
    return pairs


def evaluate_setting(runs: pd.DataFrame, run_dirs: Mapping[str, Path], reader, masks, device: str,
                     s_threshold: float, log: Callable[[str], None] = print, step: int | None = None,
                     cache: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Per-SAE val statistics and per-pair S for the runs of one (encoder, normalisation, d_sae, k).

    ``runs`` holds the rows of both arms (``control_runs``); ``run_dirs`` maps each run id to its finished run folder;
    the checkpoint ``step_<step>`` is read (default: each run's final step). ``cache`` keeps val statistics per
    (run id, step) across calls, so an SAE shared by several comparisons is read once. Raises KeyError for a run
    without a folder.
    Complexity: one val pass per SAE, O(N_val * d_model * d_sae); one assignment per pair, O(d_sae^3) worst case.
    """
    cache = {} if cache is None else cache
    saes, per_sae = {}, []
    for r in runs.itertuples():
        at = int(r.steps) if step is None else int(step)
        sae = TopKSAE.from_checkpoint(Path(run_dirs[r.run_id]) / f"step_{at}")
        saes[(r.arm, int(r.init_seed))] = sae
        if (r.run_id, at) not in cache:
            cache[(r.run_id, at)] = val_statistics(sae, reader, masks, device)
        stats = cache[(r.run_id, at)]
        per_sae.append({"encoder": r.encoder, "d_sae": int(r.d_sae), "k": int(r.k), "arm": r.arm,
                        "seed": int(r.init_seed), "run_id": r.run_id, "step": at, **stats,
                        "dead_share": stats["n_dead_on_val"] / int(r.d_sae)})
        log(f"{r.run_id}: L0 {stats['mean_l0']:.2f}, FVE {stats['fve']:.4f}, dead {stats['n_dead_on_val']}")
    seeds = {arm: sorted(int(s) for s in runs[runs.arm == arm].init_seed) for arm in (FINISHED, CONTROL)}
    first = runs.iloc[0]
    pairs = []
    for kind, a, b in seed_pairs_by_arm(seeds[FINISHED], seeds[CONTROL]):
        arm_a = FINISHED if kind == FINISHED else CONTROL
        arm_b = CONTROL if kind == CONTROL else FINISHED
        cos = decoder_overlap(saes[(arm_a, a)].W_dec, saes[(arm_b, b)].W_dec)
        pairs.append({"encoder": first.encoder, "d_sae": int(first.d_sae), "k": int(first.k), "kind": kind,
                      "seed_a": a, "seed_b": b, "S": overlap_share(cos, s_threshold),
                      "mean_cosine": float(np.nanmean(cos))})
        log(f"{first.encoder} d{first.d_sae} k{first.k} {kind} {a}-{b}: S {pairs[-1]['S']:.4f}")
    return per_sae, pairs


def _compare(group: dict, measure: str, finished: np.ndarray, control: np.ndarray) -> dict:
    lo, hi = float(np.min(finished)), float(np.max(finished))
    outside = bool(((control < lo) | (control > hi)).any())
    return {**group, "measure": measure, "finished_min": lo, "finished_max": hi,
            "finished_mean": float(np.mean(finished)), "n_finished": int(finished.size),
            "control_min": float(np.min(control)), "control_max": float(np.max(control)),
            "control_mean": float(np.mean(control)), "n_control": int(control.size), "outside_range": outside}


def control_summary(per_sae: pd.DataFrame, pairs: pd.DataFrame, trained: str = "umedpt",
                    random: str = "umedpt_random") -> pd.DataFrame:
    """One row per (encoder, d_sae, k, measure): the finished arm's range, the control's values, and whether any
    control value lies outside that range.

    Measures: mean L0, FVE, dead share (per SAE); S (per pair, within each arm); ``S_matched`` (control seed s against
    finished seed s, compared with the finished arm's different-seed pairs: same initialisation and batch order make
    a matched pair at least as close as two seeds if the coefficient changes nothing). Rows with encoder
    ``<trained>-minus-<random>`` hold the differences of each measure, seed by seed (per-SAE measures) or pair by pair
    (S), for the settings both encoders have. ``S_matched`` has no difference row: a matched pair's comparison range
    would be different-seed pairs, which do not share its initialisation.
    """
    rows = []
    for (enc, d, k), g in per_sae.groupby(["encoder", "d_sae", "k"]):
        group = {"encoder": enc, "d_sae": int(d), "k": int(k)}
        for m in PER_SAE_MEASURES:
            rows.append(_compare(group, m, g[g.arm == FINISHED][m].to_numpy(), g[g.arm == CONTROL][m].to_numpy()))
    for (enc, d, k), g in pairs.groupby(["encoder", "d_sae", "k"]):
        group = {"encoder": enc, "d_sae": int(d), "k": int(k)}
        fin = g[g.kind == FINISHED].S.to_numpy()
        rows.append(_compare(group, "S", fin, g[g.kind == CONTROL].S.to_numpy()))
        rows.append(_compare(group, "S_matched", fin, g[g.kind == MATCHED].S.to_numpy()))

    diff_name = f"{trained}-minus-{random}"
    keys = ["d_sae", "k", "arm", "seed"]
    a = per_sae[per_sae.encoder == trained].set_index(keys)
    b = per_sae[per_sae.encoder == random].set_index(keys)
    both = a.index.intersection(b.index)
    if len(both):
        diff = (a.loc[both, list(PER_SAE_MEASURES)] - b.loc[both, list(PER_SAE_MEASURES)]).reset_index()
        for (d, k), g in diff.groupby(["d_sae", "k"]):
            group = {"encoder": diff_name, "d_sae": int(d), "k": int(k)}
            for m in PER_SAE_MEASURES:
                rows.append(_compare(group, m, g[g.arm == FINISHED][m].to_numpy(), g[g.arm == CONTROL][m].to_numpy()))
    pkeys = ["d_sae", "k", "kind", "seed_a", "seed_b"]
    pa = pairs[pairs.encoder == trained].set_index(pkeys).S
    pb = pairs[pairs.encoder == random].set_index(pkeys).S
    pboth = pa.index.intersection(pb.index)
    if len(pboth):
        pdiff = (pa.loc[pboth] - pb.loc[pboth]).reset_index()
        for (d, k), g in pdiff.groupby(["d_sae", "k"]):
            group = {"encoder": diff_name, "d_sae": int(d), "k": int(k)}
            fin = g[g.kind == FINISHED].S.to_numpy()
            rows.append(_compare(group, "S", fin, g[g.kind == CONTROL].S.to_numpy()))
    return pd.DataFrame(rows)
