"""Integrity check of a finished harvest (build spec WP2a acceptance), run where the arrays are (Kaggle).

Structural checks pass or fail: every file of ``medinterp.harvest`` present with the documented dtype and shape,
``rows`` equal to ``0..n-1``, no non-finite value, the stage-3 positions equal to ``stage3_positions(seed, row)``,
one stage-3 grid file per listed image and none for others, and no file in the output other than ``.npy`` / ``.json``
(so no source image, CheXpert Plus files included, was left there). Numerical agreements are only measured and
returned (``pooled`` against the mean of the stored ``tokens``; ``features[7](features[6](stage3))`` against the
stored native stage-4 map); their reading belongs to the notes, not to this module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from medinterp.harvest import stage3_positions

GRID_TOKENS = 49
ALLOWED_SUFFIXES = {".npy", ".json"}


def _expect(arr: np.ndarray, shape: tuple[int, ...], dtype, name: str, problems: list[str]) -> bool:
    if arr.shape != shape or arr.dtype != np.dtype(dtype):
        problems.append(f"{name}: {arr.shape} {arr.dtype}, expected {shape} {np.dtype(dtype)}")
        return False
    return True


def _n_nonfinite(arr: np.ndarray, chunk: int = 256) -> int:
    """Non-finite values of a memory-mapped array, read in chunks of ``chunk`` images to bound memory."""
    return int(sum((~np.isfinite(arr[i:i + chunk])).sum() for i in range(0, arr.shape[0], chunk)))


def check_dataset(folder: Path, n_expected: int, stage3_rows: set[int], *, d: int = 1024, d3: int = 512,
                  native_hw: int = 256, stage3_hw: tuple[int, int] = (32, 32), n_stage3: int = 64,
                  seed: int = 0, chunk: int = 256) -> dict:
    """Check one ``<harvest>/<dataset>/`` folder.

    Args:
        folder: the dataset folder written by ``harvest_dataset``.
        n_expected: images the dataset must hold (its harvest id list).
        stage3_rows: rows whose full stage-3 grid must be stored.
        d, d3: widths of the final layer and stage 3; native_hw, stage3_hw: native grid sizes; n_stage3: sampled
            stage-3 tokens per image; seed: the harvest's stage-3 seed.
        chunk: images read at once for the scans over the large arrays.

    Returns:
        ``{"passed": bool, "problems": [...], "measures": {...}}``. ``measures`` holds the largest absolute
        difference between ``pooled`` and the float32 mean of ``tokens`` and the number of stage-3 grid files.

    Reads every array once (linear in the harvest's size).
    """
    problems: list[str] = []
    measures: dict = {}
    load = lambda name: np.load(folder / name, mmap_mode="r")  # noqa: E731
    for name in ("rows.npy", "tokens.npy", "pooled.npy", "tokens_native.npy", "squeezed.npy",
                 "stage3_sample.npy", "stage3_sample_pos.npy"):
        if not (folder / name).exists():
            problems.append(f"{name} missing")
    if problems:
        return {"passed": False, "problems": problems, "measures": measures}

    n = n_expected
    rows = load("rows.npy")
    if _expect(rows, (n,), np.int64, "rows", problems) and not np.array_equal(rows, np.arange(n)):
        problems.append("rows are not 0..n-1")
    arrays = {"tokens": (load("tokens.npy"), (n, GRID_TOKENS, d), np.float16),
              "pooled": (load("pooled.npy"), (n, d), np.float32),
              "tokens_native": (load("tokens_native.npy"), (n, native_hw, d), np.float16),
              "squeezed": (load("squeezed.npy"), (n, 512), np.float32),
              "stage3_sample": (load("stage3_sample.npy"), (n, n_stage3, d3), np.float16)}
    for name, (arr, shape, dtype) in arrays.items():
        if _expect(arr, shape, dtype, name, problems):
            bad = _n_nonfinite(arr, chunk)
            if bad:
                problems.append(f"{name}: {bad} non-finite values")

    tokens, pooled = arrays["tokens"][0], arrays["pooled"][0]
    if tokens.shape == (n, GRID_TOKENS, d) and pooled.shape == (n, d):
        measures["pooled_vs_token_mean_max_abs"] = float(max(
            np.abs(tokens[i:i + chunk].astype(np.float32).mean(axis=1) - pooled[i:i + chunk]).max()
            for i in range(0, n, chunk)))

    pos = load("stage3_sample_pos.npy")
    if _expect(pos, (n, n_stage3), np.int32, "stage3_sample_pos", problems):
        n_positions = stage3_hw[0] * stage3_hw[1]
        wrong = [r for r in range(n) if not np.array_equal(pos[r], stage3_positions(seed, r, n_positions, n_stage3))]
        if wrong:
            problems.append(f"stage3_sample_pos differs from stage3_positions for {len(wrong)} rows (first {wrong[0]})")

    grid_dir = folder / "stage3_native"
    found = {int(p.stem) for p in grid_dir.glob("*.npy")} if grid_dir.exists() else set()
    measures["stage3_native_files"] = len(found)
    if found != set(stage3_rows):
        problems.append(f"stage-3 grids: {len(found - stage3_rows)} unexpected, {len(stage3_rows - found)} missing")
    for r in sorted(found & stage3_rows):
        grid = np.load(grid_dir / f"{r}.npy", mmap_mode="r")
        if not _expect(grid, (*stage3_hw, d3), np.float16, f"stage3_native/{r}", problems):
            break
        if not np.isfinite(grid).all():
            problems.append(f"stage3_native/{r}: non-finite values")
        # The sampled tokens and the full grid are float16 copies of one tensor, so they must agree bit for bit.
        sample = arrays["stage3_sample"][0]
        if pos.shape == (n, n_stage3) and sample.shape[0] == n and \
                not np.array_equal(np.asarray(grid).reshape(-1, d3)[pos[r]], sample[r]):
            problems.append(f"stage3_sample of row {r} differs from its stored grid")
    return {"passed": not problems, "problems": problems, "measures": measures}


def stray_files(root: Path) -> list[str]:
    """Files under ``root`` whose suffix is neither ``.npy`` nor ``.json`` (source images must not be in outputs)."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() not in ALLOWED_SUFFIXES)


@torch.no_grad()
def stage_identity(features: torch.nn.Module, folder: Path, rows: list[int]) -> dict:
    """Run ``features[6]`` and ``features[7]`` on stored stage-3 grids and compare with the stored native stage-4 map.

    Both stored maps are float16, so the comparison measures the agreement after storage, not the exact identity
    the forward pass has in memory (build spec section 4). Returns, over ``rows``, the largest absolute difference
    and the lowest per-token cosine.
    """
    native = np.load(folder / "tokens_native.npy", mmap_mode="r")
    max_abs, min_cos = 0.0, 1.0
    for r in rows:
        stage3 = torch.from_numpy(np.load(folder / "stage3_native" / f"{r}.npy").astype(np.float32))[None]
        stage4 = features[7](features[6](stage3))[0].reshape(-1, native.shape[-1])
        stored = torch.from_numpy(native[r].astype(np.float32))
        max_abs = max(max_abs, float((stage4 - stored).abs().max()))
        min_cos = min(min_cos, float(torch.nn.functional.cosine_similarity(stage4, stored, dim=-1).min()))
    return {"rows": len(rows), "max_abs": max_abs, "min_token_cos": min_cos}


def compare_rerun(rerun: Path, reference: Path, chunk: int = 256) -> dict:
    """Compare a rerun of the first images of one dataset with the stored harvest of that dataset (build spec WP2a
    acceptance: "a rerun of 50 images gives identical files").

    Every ``.npy`` file of ``rerun`` is compared with the file of the same relative path in ``reference``. Arrays with
    one row per image (the top-level files) are compared on the rerun's rows, which must be the first rows of the
    reference; per-image files (``stage3_native/<row>.npy``, ``mlp_hidden/<row>.npy``) are compared whole.

    Args:
        rerun: ``<rerun harvest>/<dataset>/``.
        reference: ``<full harvest>/<dataset>/``.
        chunk: rows read at once.

    Returns:
        ``{"identical": bool, "n_rows": int, "files": {relative path: {"identical", "max_abs", "missing"}}}``.
        ``identical`` is true only if every rerun file exists in the reference and matches it bit for bit.

    Raises:
        ValueError: if the rerun's ``rows.npy`` is not ``0..n-1`` (the comparison assumes a prefix of the harvest).

    Reads the rerun once and the matching prefix of the reference once.
    """
    rows = np.load(rerun / "rows.npy")
    n = len(rows)
    if not np.array_equal(rows, np.arange(n)):
        raise ValueError(f"{rerun}: rows.npy is not 0..{n - 1}; a rerun must cover the first images")
    files: dict[str, dict] = {}
    for path in sorted(rerun.rglob("*.npy")):
        rel = path.relative_to(rerun).as_posix()
        ref_path = reference / rel
        if not ref_path.exists():
            files[rel] = {"identical": False, "max_abs": None, "missing": True}
            continue
        new, old = np.load(path, mmap_mode="r"), np.load(ref_path, mmap_mode="r")
        per_image = path.parent != rerun
        if per_image:
            new_parts, old_parts = [new], [old]
        else:
            new_parts = [new[i:i + chunk] for i in range(0, n, chunk)]
            old_parts = [old[i:min(i + chunk, n)] for i in range(0, n, chunk)]
        same, max_abs = True, 0.0
        for a, b in zip(new_parts, old_parts):
            if a.shape != b.shape or a.dtype != b.dtype:
                same, max_abs = False, float("inf")
                break
            same &= bool(np.array_equal(a, b))
            if np.issubdtype(a.dtype, np.number) and a.size:
                max_abs = max(max_abs, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))))
        files[rel] = {"identical": same, "max_abs": max_abs, "missing": False}
    return {"identical": all(f["identical"] for f in files.values()) and bool(files), "n_rows": n, "files": files}
