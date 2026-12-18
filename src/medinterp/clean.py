"""Run table of the clean-harvest SAEs at 1x (core train images; build spec WP2b, protocol sections 2, 5 and 6).

One row per training run, the same columns as the sweep's run table (``medinterp.sweep``) plus ``encoder`` and
``normalisation``. The symmetry rule of protocol section 6 gives every encoder and every random-weight copy the same
rows. Per encoder, in this order:

  c-btk   BatchTopK at every setting carried forward (core, dense references, appendix), 5 seeds, 80k steps
  c-mat   Matryoshka at the core settings, 5 seeds, 80k steps
  c-rcal  ReLU+L1 calibration: 1 seed, 20k steps, the L1 grid of phase 3 at both dictionary sizes; the ReLU+L1 runs
          at the picked coefficients are appended per encoder after the calibration is read (``relu_rows``)
  c-wht   BatchTopK at the core settings on whitened tokens, 5 seeds, 80k steps (the floor rule of protocol
          section 2, 2026-12-18)

Every row except c-wht uses the primary normalisation (``balanced_global``, centre = mean; protocol section 2).
Run ids start with the encoder and a normalisation tag, so the runs of all encoders can share one output folder.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import pandas as pd

from .sweep import (APPENDIX_SETTINGS, CORE_SETTINGS, DENSE_REFERENCES, LONG_CHECKPOINTS, LONG_STEPS,
                    PHASE3_SEEDS, RELU_CALIBRATION_D_SAE, RELU_L1_GRID, SWEEP_COLUMNS, _row,
                    relu_calibration_variant)

TRAINED_ENCODERS = ("umedpt", "raddino", "txrv", "biomedclip")
# UMedPT first: its 1x SAEs confirm the development study, so the pipeline is checked before the others run.
ENCODERS = tuple(e for name in TRAINED_ENCODERS for e in (name, f"{name}_random"))
CLEAN_COLUMNS = SWEEP_COLUMNS + ["encoder", "normalisation"]
PRIMARY = "balanced_global"
NORM_TAGS = {"balanced_global": "mean", "whitened": "white"}
SEEDS = PHASE3_SEEDS


def _clean(row: dict, encoder: str, normalisation: str) -> dict:
    tag = NORM_TAGS[normalisation]
    return {**row, "setting": f"{encoder}_{tag}_{row['setting']}", "run_id": f"{encoder}_{tag}_{row['run_id']}",
            "encoder": encoder, "normalisation": normalisation}


def encoder_rows(encoder: str) -> list[dict]:
    """The 1x rows of one encoder (or random-weight copy), in the order of the module docstring."""
    long = {"steps": LONG_STEPS, "checkpoints": LONG_CHECKPOINTS}
    rows = []
    for d_sae, k in (*CORE_SETTINGS, *DENSE_REFERENCES, *APPENDIX_SETTINGS):
        rows += [_clean(_row("c-btk", d_sae, k, s, s, **long), encoder, PRIMARY) for s in range(SEEDS)]
    for d_sae, k in CORE_SETTINGS:
        rows += [_clean(_row("c-mat", d_sae, k, s, s, variant="matryoshka", architecture="matryoshka", **long),
                        encoder, PRIMARY) for s in range(SEEDS)]
    for d_sae in RELU_CALIBRATION_D_SAE:
        rows += [_clean(_row("c-rcal", d_sae, d_sae, 0, 0, l1_coeff=c, variant=relu_calibration_variant(c),
                             architecture="relu_l1"), encoder, PRIMARY) for c in RELU_L1_GRID]
    for d_sae, k in CORE_SETTINGS:
        rows += [_clean(_row("c-wht", d_sae, k, s, s, **long), encoder, "whitened") for s in range(SEEDS)]
    return rows


def relu_rows(encoder: str, coefficients: Mapping[tuple[int, int], float]) -> list[dict]:
    """ReLU+L1 at the core settings for one encoder, 5 seeds at 80k, with its own calibrated coefficients (the
    rule of ``sweep.pick_l1_coefficients``). Raises KeyError if a core setting has no coefficient."""
    rows = []
    for d_sae, k in CORE_SETTINGS:
        rows += [_clean(_row("c-relu", d_sae, k, s, s, steps=LONG_STEPS, checkpoints=LONG_CHECKPOINTS,
                             l1_coeff=coefficients[(d_sae, k)], variant="relul1", architecture="relu_l1"),
                        encoder, PRIMARY) for s in range(SEEDS)]
    return rows


def clean_table(encoders: Iterable[str] = ENCODERS) -> pd.DataFrame:
    """The run table for ``encoders`` (default: all eight, UMedPT first), rows numbered from 0."""
    rows = [r for e in encoders for r in encoder_rows(e)]
    table = pd.DataFrame(rows)
    table.insert(0, "row", range(len(table)))
    if table.run_id.duplicated().any():
        raise ValueError("duplicate run ids")
    return table[CLEAN_COLUMNS]
