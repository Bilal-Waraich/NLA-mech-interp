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

After the rows of all encoders (appended, so that the row numbers of finished runs never change):

  c-rcal2 the ReLU+L1 calibration again with ``CLEAN_RELU_L1_GRID``, for every encoder. It replaces c-rcal, whose
          coefficients were too strong for the clean tokens (track A notes, 2026-12-20)
  c-l1ctl control for the same effect on BatchTopK: 3 seeds at ``L1_CONTROL_SETTINGS`` with the fixed L1 coefficient
          rescaled, UMedPT and its random copy; compared with the c-btk runs of the same seeds
  c-recipe recipe check (2026-12-21): BatchTopK at ``L1_CONTROL_SETTINGS``, 3 seeds, UMedPT and its random copy, under
          each recipe of ``RECIPE_CHECK`` (``medinterp.dictionaries.recipes``), no L1 term

Every row before c-recipe uses the thesis recipe (column ``recipe``).

Every row except c-wht uses the primary normalisation (``balanced_global``, centre = mean; protocol section 2).
Run ids start with the encoder and a normalisation tag, so the runs of all encoders can share one output folder.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import pandas as pd

from .dictionaries.recipes import THESIS
from .sweep import (APPENDIX_SETTINGS, BASE_L1, CORE_SETTINGS, DENSE_REFERENCES, LONG_CHECKPOINTS, LONG_STEPS,
                    PHASE3_SEEDS, RELU_CALIBRATION_D_SAE, RELU_L1_GRID, SWEEP_COLUMNS, _row,
                    relu_calibration_variant)

TRAINED_ENCODERS = ("umedpt", "raddino", "txrv", "biomedclip")
# UMedPT first: its 1x SAEs confirm the development study, so the pipeline is checked before the others run.
ENCODERS = tuple(e for name in TRAINED_ENCODERS for e in (name, f"{name}_random"))
CLEAN_COLUMNS = SWEEP_COLUMNS + ["encoder", "normalisation", "recipe"]
PRIMARY = "balanced_global"
NORM_TAGS = {"balanced_global": "mean", "whitened": "white"}
SEEDS = PHASE3_SEEDS
# The development tokens have norm d = 1,024, the clean tokens a mean norm of sqrt(d): 32 times smaller. The squared
# error scales with the square of the token scale and the L1 term only linearly, so the same L1 coefficient acts 32
# times more strongly on clean tokens. Dividing by 32 restores the balance of the development runs.
CLEAN_L1_DIVISOR = 32
CLEAN_RELU_L1_GRID = tuple(float(f"{c / CLEAN_L1_DIVISOR:.3g}") for c in RELU_L1_GRID)
# The core settings with the smallest active codes, where the L1 term shrinks codes most (track A notes, 2026-12-20).
L1_CONTROL_SETTINGS = ((1024, 32), (4096, 32))
L1_CONTROL_SEEDS = 3
L1_CONTROL_ENCODERS = ("umedpt", "umedpt_random")
RECIPE_CHECK = ("ref", "ref-lrw", "ref-noclip", "ref-dead10m")


def _clean(row: dict, encoder: str, normalisation: str, recipe: str = THESIS) -> dict:
    tag = NORM_TAGS[normalisation]
    return {**row, "setting": f"{encoder}_{tag}_{row['setting']}", "run_id": f"{encoder}_{tag}_{row['run_id']}",
            "encoder": encoder, "normalisation": normalisation, "recipe": recipe}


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


def recalibration_rows(encoder: str) -> list[dict]:
    """ReLU+L1 calibration of one encoder on the rescaled grid: 1 seed, 20k steps, both dictionary sizes."""
    return [_clean(_row("c-rcal2", d_sae, d_sae, 0, 0, l1_coeff=c, variant=relu_calibration_variant(c),
                        architecture="relu_l1"), encoder, PRIMARY)
            for d_sae in RELU_CALIBRATION_D_SAE for c in CLEAN_RELU_L1_GRID]


def l1_control_rows(encoder: str) -> list[dict]:
    """BatchTopK at the control settings, identical to the c-btk rows of the same seeds but for the L1 coefficient."""
    return [_clean(_row("c-l1ctl", d_sae, k, s, s, steps=LONG_STEPS, checkpoints=LONG_CHECKPOINTS,
                        l1_coeff=BASE_L1 / CLEAN_L1_DIVISOR, variant=f"l1div{CLEAN_L1_DIVISOR}"), encoder, PRIMARY)
            for d_sae, k in L1_CONTROL_SETTINGS for s in range(L1_CONTROL_SEEDS)]


def recipe_check_rows(encoder: str) -> list[dict]:
    """BatchTopK at the control settings under each recipe of the check, 3 seeds, 80k steps, no L1 term."""
    return [_clean(_row("c-recipe", d_sae, k, s, s, steps=LONG_STEPS, checkpoints=LONG_CHECKPOINTS, l1_coeff=0.0,
                        variant=recipe), encoder, PRIMARY, recipe)
            for recipe in RECIPE_CHECK for d_sae, k in L1_CONTROL_SETTINGS for s in range(L1_CONTROL_SEEDS)]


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
    encoders = tuple(encoders)
    rows = [r for e in encoders for r in encoder_rows(e)]
    rows += [r for e in encoders for r in recalibration_rows(e)]
    rows += [r for e in encoders if e in L1_CONTROL_ENCODERS for r in l1_control_rows(e)]
    rows += [r for e in encoders if e in L1_CONTROL_ENCODERS for r in recipe_check_rows(e)]
    table = pd.DataFrame(rows)
    table.insert(0, "row", range(len(table)))
    if table.run_id.duplicated().any():
        raise ValueError("duplicate run ids")
    return table[CLEAN_COLUMNS]
