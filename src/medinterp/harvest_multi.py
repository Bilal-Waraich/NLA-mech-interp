"""Harvest of several encoders in one pass over the images (build spec WP2a "Extension harvest" and WP2b).

Each image is decoded once; every encoder gets the common view at its own size (``images.common_view``), and the
harvest stores per encoder and dataset, in ``<out>/<encoder>/<dataset>/``:

==================  ===========================================  ======
file                content                                      when
==================  ===========================================  ======
``rows.npy``        int64 row index of each image in its list    always
``tokens.npy``      float16 ``[n, 49, d]``, final map pooled to  always
                    7 x 7 by adaptive average
``pooled.npy``      float32 ``[n, d]``, mean of the 49 tokens    always
==================  ===========================================  ======

Nothing is normalised or centred (protocol section 2: that happens at load time with core train statistics).
Resuming: ``<out>/<dataset>.progress.json`` records how many images are done for all encoders together and is
written only after every encoder's batch is flushed, so a cut-off run repeats at most one batch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from medinterp.data.images import common_view
from medinterp.encoders.umedpt import GRID, pool_grid
from medinterp.encoders.zoo import MapEncoder
from medinterp.harvest import _open


def harvest_multi(encoders: Sequence[MapEncoder], rows: np.ndarray, load_grey: Callable[[int], np.ndarray],
                  out: Path, dataset: str, *, view: str = "crop", batch_size: int = 16, device: str = "cpu",
                  deadline: float | None = None, log: Callable[[str], None] = print) -> bool:
    """Harvest ``rows`` of one dataset with every encoder; returns True when all are done.

    Args:
        encoders: built encoders (``zoo.build_encoder``); their names become folder names.
        rows: row indices into the dataset's image list, in harvest order.
        load_grey: row -> decoded grey image ``[H, W]`` float32 in [0, 1] (``images.decode_clean``).
        out: harvest root; dataset: folder name under each encoder.
        view: common view (``crop`` or ``squash``, protocol section 2).
        deadline: ``time.time()`` after which no new batch is started.

    Raises:
        ValueError: if an earlier run of the same root harvested other rows or other shapes; whatever ``load_grey``
            raises for an unreadable image (no silent skips).

    One decode per image and one forward pass per image and encoder; memory is one batch plus the memory maps.
    """
    rows = np.asarray(rows, dtype=np.int64)
    n = rows.size
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / f"{dataset}.progress.json"
    done = int(json.loads(progress_path.read_text())["done"]) if progress_path.exists() else 0
    folders = {e.name: out / e.name / dataset for e in encoders}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "rows.npy").exists():
            if not np.array_equal(np.load(folder / "rows.npy"), rows):
                raise ValueError(f"{folder}: an earlier run harvested other rows")
        else:
            np.save(folder / "rows.npy", rows)
    if done >= n:
        return True

    encoders = [e.to(device) for e in encoders]
    arrays: dict[str, dict[str, np.memmap]] = {}
    for start in range(done, n, batch_size):
        if deadline is not None and time.time() > deadline:
            log(f"{dataset}: time budget used up at {done} / {n} images")
            return False
        batch_rows = rows[start:start + batch_size]
        greys = [load_grey(int(r)) for r in batch_rows]
        end = start + len(batch_rows)
        for enc in encoders:
            view_batch = torch.stack([common_view(g, view, enc.size)[:1] for g in greys]).to(device)
            tokens = pool_grid(enc(view_batch).float(), GRID)
            if enc.name not in arrays:
                d = tokens.shape[-1]
                folder = folders[enc.name]
                arrays[enc.name] = {
                    "tokens": _open(folder / "tokens.npy", (n, GRID * GRID, d), np.float16, done > 0),
                    "pooled": _open(folder / "pooled.npy", (n, d), np.float32, done > 0)}
            arrays[enc.name]["tokens"][start:end] = tokens.cpu().numpy().astype(np.float16)
            arrays[enc.name]["pooled"][start:end] = tokens.mean(dim=1).cpu().numpy()
        for per_encoder in arrays.values():
            for arr in per_encoder.values():
                arr.flush()
        done = end
        progress_path.write_text(json.dumps({"done": done, "n": n}))
        if done % (batch_size * 50) < batch_size or done == n:
            log(f"{dataset}: {done} / {n} images")
    return True
