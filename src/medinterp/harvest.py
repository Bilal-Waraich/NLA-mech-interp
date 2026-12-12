"""Activation harvest of one encoder over a list of images (build spec WP2a items 6-8, section 3.2).

Per dataset the harvest writes, in the order of the given image list, into ``<out>/<dataset>/``:

==========================  ===========================================  =====================================
file                        content                                      when
==========================  ===========================================  =====================================
``rows.npy``                int64 row index of each image in its dataset always
``tokens.npy``              float16 ``[n, 49, d]``, raw final map pooled always
                            to 7 x 7 by adaptive average
``pooled.npy``              float32 ``[n, d]``, mean of the 49 tokens    always
``tokens_native.npy``       float16 ``[n, H * W, d]``, raw native map    ``native=True``
``squeezed.npy``            float32 ``[n, 512]``, UMedPT's squeezer      a squeezer is given
``stage3_sample.npy``       float16 ``[n, 64, d3]`` stage-3 tokens at    ``stage3_tokens > 0``
                            positions ``default_rng([seed, row])`` draws
``stage3_sample_pos.npy``   int32 ``[n, 64]`` those positions            ``stage3_tokens > 0``
``stage3_native/<row>.npy`` float16 ``[H3, W3, d3]``                     row in ``stage3_native_rows``
``mlp_hidden/<row>.npy``    float16 ``[blocks, H, W, 4 d]``               row in ``mlp_rows`` (WP11 option)
==========================  ===========================================  =====================================

Nothing is normalised or centred (that happens at load time with train statistics, protocol section 2).

Resuming: arrays are memory-mapped ``.npy`` files written batch by batch; ``progress.json`` records how many images
are done and is updated only after a batch is flushed, so a cut-off run repeats at most one batch. When the time
budget runs out, ``harvest_dataset`` returns ``False`` and the caller writes ``STATE.json``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from numpy.lib.format import open_memmap

from .encoders.umedpt import GRID, Squeezer, UMedPTTap, pool_grid

STAGE3_SAMPLE_TOKENS = 64


@dataclass
class HarvestSpec:
    """What to store; see the module docstring for the files each option adds."""

    native: bool = True
    stage3_tokens: int = STAGE3_SAMPLE_TOKENS
    stage3_native_rows: set[int] = field(default_factory=set)
    mlp_rows: set[int] = field(default_factory=set)
    seed: int = 0
    batch_size: int = 16


def stage3_positions(seed: int, row: int, n_positions: int, n_tokens: int) -> np.ndarray:
    """Sorted, distinct stage-3 token positions for one image, reproducible from ``(seed, row)`` alone."""
    rng = np.random.default_rng([seed, row])
    return np.sort(rng.choice(n_positions, size=n_tokens, replace=False)).astype(np.int32)


def _log_flushed(message: str) -> None:
    # Kaggle pipes the script's stdout to a file, which buffers it; without the flush the live log stays empty
    # for hours and the progress of a running harvest cannot be followed (2026-12-12).
    print(message, flush=True)


def _open(path: Path, shape: tuple[int, ...], dtype, resume: bool) -> np.memmap:
    if resume and path.exists():
        arr = open_memmap(path, mode="r+")
        if arr.shape != shape or arr.dtype != np.dtype(dtype):
            raise ValueError(f"{path}: found {arr.shape} {arr.dtype}, expected {shape} {np.dtype(dtype)}")
        return arr
    return open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def harvest_dataset(tap: UMedPTTap, squeezer: Squeezer | None, rows: np.ndarray,
                    load_input: Callable[[int], torch.Tensor], out_dir: Path, spec: HarvestSpec,
                    device: str = "cpu", deadline: float | None = None,
                    log: Callable[[str], None] = _log_flushed) -> bool:
    """Harvest the images ``rows`` of one dataset into ``out_dir``; returns True when all are done.

    Parameters:
      load_input  maps a dataset row to its ``[3, S, S]`` model input (``images.clean_input`` / ``thesis_input``)
      deadline    ``time.time()`` value after which no new batch is started
    Raises ValueError if existing files disagree with this call (other rows or shapes), and whatever
    ``load_input`` raises for an unreadable image (no silent skips).
    Complexity: one forward pass per image; memory is one batch plus the memory maps.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.json"
    rows = np.asarray(rows, dtype=np.int64)
    n = rows.size
    done = 0
    if progress_path.exists():
        done = int(json.loads(progress_path.read_text())["done"])
        if not np.array_equal(np.load(out_dir / "rows.npy"), rows):
            raise ValueError(f"{out_dir}: an earlier run harvested other rows")
    else:
        np.save(out_dir / "rows.npy", rows)
    if done >= n:
        return True

    tap = tap.to(device)
    squeezer = squeezer.to(device) if squeezer is not None else None
    arrays: dict[str, np.memmap] = {}
    for start in range(done, n, spec.batch_size):
        if deadline is not None and time.time() > deadline:
            log(f"{out_dir.name}: time budget used up at {done} / {n} images")
            return False
        batch_rows = rows[start:start + spec.batch_size]
        x = torch.stack([load_input(int(r)) for r in batch_rows]).to(device)
        taps = tap(x, record_mlp=bool(spec.mlp_rows & set(batch_rows.tolist())))
        stage4, stage3 = taps.stage4.float(), taps.stage3.float()
        tokens = pool_grid(stage4, GRID)
        if not arrays:
            # Shapes are taken from the first batch, i.e. from the model and the input size actually used.
            d, h4, w4 = stage4.shape[-1], stage4.shape[1], stage4.shape[2]
            resume = done > 0
            arrays["tokens"] = _open(out_dir / "tokens.npy", (n, GRID * GRID, d), np.float16, resume)
            arrays["pooled"] = _open(out_dir / "pooled.npy", (n, d), np.float32, resume)
            if spec.native:
                arrays["native"] = _open(out_dir / "tokens_native.npy", (n, h4 * w4, d), np.float16, resume)
            if squeezer is not None:
                arrays["squeezed"] = _open(out_dir / "squeezed.npy", (n, squeezer.conv.out_channels),
                                           np.float32, resume)
            if spec.stage3_tokens > 0:
                d3 = stage3.shape[-1]
                arrays["stage3"] = _open(out_dir / "stage3_sample.npy", (n, spec.stage3_tokens, d3),
                                         np.float16, resume)
                arrays["stage3_pos"] = _open(out_dir / "stage3_sample_pos.npy", (n, spec.stage3_tokens),
                                             np.int32, resume)
        end = start + len(batch_rows)
        arrays["tokens"][start:end] = tokens.cpu().numpy().astype(np.float16)
        # The image vector is the mean of the 49 pooled tokens (protocol section 2), computed in float32.
        arrays["pooled"][start:end] = tokens.mean(dim=1).cpu().numpy()
        if "native" in arrays:
            arrays["native"][start:end] = stage4.flatten(1, 2).cpu().numpy().astype(np.float16)
        if "squeezed" in arrays:
            with torch.no_grad():
                arrays["squeezed"][start:end] = squeezer(stage4.permute(0, 3, 1, 2)).cpu().numpy()
        if "stage3" in arrays:
            h3, w3 = stage3.shape[1], stage3.shape[2]
            flat3 = stage3.flatten(1, 2).cpu().numpy()
            for i, r in enumerate(batch_rows):
                pos = stage3_positions(spec.seed, int(r), h3 * w3, spec.stage3_tokens)
                arrays["stage3_pos"][start + i] = pos
                arrays["stage3"][start + i] = flat3[i, pos].astype(np.float16)
        for i, r in enumerate(batch_rows):
            if int(r) in spec.stage3_native_rows:
                (out_dir / "stage3_native").mkdir(exist_ok=True)
                np.save(out_dir / "stage3_native" / f"{int(r)}.npy", stage3[i].cpu().numpy().astype(np.float16))
            if int(r) in spec.mlp_rows:
                (out_dir / "mlp_hidden").mkdir(exist_ok=True)
                hidden = torch.stack([h[i] for h in taps.mlp_hidden]).cpu().numpy().astype(np.float16)
                np.save(out_dir / "mlp_hidden" / f"{int(r)}.npy", hidden)
        for arr in arrays.values():
            arr.flush()
        done = end
        progress_path.write_text(json.dumps({"done": done, "n": n}))
        if done % (spec.batch_size * 50) < spec.batch_size or done == n:
            log(f"{out_dir.name}: {done} / {n} images")
    return True


def stage3_native_selection(table, n_total: int = 4_000, seed: int = 0) -> list[str]:
    """Image ids whose full stage-3 grid is stored (build spec WP2a item 8).

    Every test image with at least one box, then a seeded sample of test images of the opacity contrast
    (opacity 0 or 1) without boxes, up to ``n_total``. Raises ValueError if the boxed test images alone exceed it.
    """
    test = table[table["split"] == "test"]
    boxed = test[test["boxes"].apply(len) > 0]["image_id"].tolist()
    if len(boxed) > n_total:
        raise ValueError(f"{len(boxed)} boxed test images exceed the {n_total} stage-3 grids")
    rest = test[(test["boxes"].apply(len) == 0) & test["opacity"].isin([0, 1])]["image_id"].to_numpy()
    rng = np.random.default_rng(seed)
    extra = rng.choice(np.sort(rest), size=min(n_total - len(boxed), rest.size), replace=False)
    return boxed + sorted(extra.tolist())


def tap_agreement(harvested: np.ndarray, archived: np.ndarray) -> dict[str, np.ndarray]:
    """Per-image agreement of harvested and archived tokens, both ``[n, 49, d]`` (build spec WP2a acceptance).

    Cosine is scale-free, so the thesis's per-token RMS normalisation need not be redone; the archived side must
    be uncentred (``ArchivedActivations(centred=False)``), because centring changes directions.
    Returns ``mean_cos`` and ``min_cos`` per image.
    """
    a = torch.from_numpy(np.asarray(harvested, dtype=np.float32))
    b = torch.from_numpy(np.asarray(archived, dtype=np.float32))
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return {"mean_cos": cos.mean(dim=1).numpy(), "min_cos": cos.min(dim=1).values.numpy()}
