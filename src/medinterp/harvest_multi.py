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

Images left out because their source file is damaged (``drop_unreadable``) are listed under ``unreadable`` in the
progress file (as rows of the original list) and have no row in any array. Once the dataset is finished, ``rows.npy``
counts in the list without them, so a full harvest keeps rows ``0..n-1`` as ``HarvestActivations`` requires; the caller
must remove the same images from its list.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

from medinterp.data.images import UnreadableAtSourceError, common_view
from medinterp.encoders.umedpt import GRID, pool_grid
from medinterp.encoders.zoo import MapEncoder
from medinterp.harvest import _open

# Single damaged files are expected in a shard of 25,000; more than this many points to a fault in the source or the
# decoder, and the run stops instead of thinning the shard.
MAX_UNREADABLE = 25


def _truncate_npy(path: Path, n: int) -> None:
    """Shorten an ``.npy`` file to its first ``n`` rows in place (a copy would need gigabytes of extra disk).

    Does nothing if it already has ``n`` rows. Raises ValueError if it has fewer, or if the header would change length.
    """
    arr = np.load(path, mmap_mode="r")
    shape, dtype, offset = arr.shape, arr.dtype, arr.offset
    del arr
    if shape[0] == n:
        return
    if shape[0] < n:
        raise ValueError(f"{path}: has {shape[0]} rows, cannot keep {n}")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": np.lib.format.dtype_to_descr(dtype),
                                                  "fortran_order": False, "shape": (n, *shape[1:])})
    if header.tell() != offset:
        raise ValueError(f"{path}: the header for {n} rows has another length")
    with open(path, "r+b") as f:
        f.write(header.getvalue())
        f.truncate(offset + n * int(np.prod(shape[1:])) * dtype.itemsize)


def _renumbered(rows: np.ndarray, unreadable: list[int]) -> np.ndarray:
    """The readable ``rows``, as indices into the image list without the unreadable images."""
    kept = rows[~np.isin(rows, unreadable)]
    return kept - np.searchsorted(np.sort(unreadable), kept)


def _leave_out(folders: Iterable[Path], rows: np.ndarray, unreadable: list[int]) -> None:
    """Give every file of a finished dataset exactly the readable rows; safe to repeat after a cut-off."""
    kept = _renumbered(rows, unreadable)
    for folder in folders:
        for name in ("tokens.npy", "pooled.npy"):
            _truncate_npy(folder / name, kept.size)
        np.save(folder / "rows.npy", kept)


def harvest_multi(encoders: Sequence[MapEncoder], rows: np.ndarray, load_grey: Callable[[int], np.ndarray],
                  out: Path, dataset: str, *, view: str = "crop", batch_size: int = 16, device: str = "cpu",
                  deadline: float | None = None, drop_unreadable: bool = False,
                  log: Callable[[str], None] = print) -> bool:
    """Harvest ``rows`` of one dataset with every encoder; returns True when all are done.

    Args:
        encoders: built encoders (``zoo.build_encoder``); their names become folder names.
        rows: row indices into the dataset's image list, in harvest order.
        load_grey: row -> decoded grey image ``[H, W]`` float32 in [0, 1] (``images.decode_clean``).
        out: harvest root; dataset: folder name under each encoder.
        view: common view (``crop`` or ``squash``, protocol section 2).
        deadline: ``time.time()`` after which no new batch is started.
        drop_unreadable: leave out (and list) images for which ``load_grey`` raises ``UnreadableAtSourceError``, up
            to ``MAX_UNREADABLE``. Every other error still stops the run.

    Raises:
        ValueError: if an earlier run of the same root harvested other rows or other shapes; whatever ``load_grey``
            raises for an unreadable image that is not left out (no silent skips).

    One decode per image and one forward pass per image and encoder; memory is one batch plus the memory maps.
    """
    rows = np.asarray(rows, dtype=np.int64)
    n = rows.size
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / f"{dataset}.progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"done": 0}
    done, unreadable = int(progress["done"]), list(progress.get("unreadable", []))
    folders = {e.name: out / e.name / dataset for e in encoders}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "rows.npy").exists():
            found = np.load(folder / "rows.npy")
            # A finished dataset with left-out images holds only the readable rows.
            if not (np.array_equal(found, rows)
                    or (done >= n and unreadable and np.array_equal(found, _renumbered(rows, unreadable)))):
                raise ValueError(f"{folder}: an earlier run harvested other rows")
        else:
            np.save(folder / "rows.npy", rows)
    if done >= n:
        if unreadable:
            _leave_out(folders.values(), rows, unreadable)
        return True

    encoders = [e.to(device) for e in encoders]
    arrays: dict[str, dict[str, np.memmap]] = {}
    for start in range(done, n, batch_size):
        if deadline is not None and time.time() > deadline:
            log(f"{dataset}: time budget used up at {done} / {n} images")
            return False
        batch_rows = rows[start:start + batch_size]
        first = start - len(unreadable)     # left-out images take no position in the arrays
        greys = []
        for r in batch_rows:
            try:
                greys.append(load_grey(int(r)))
            except UnreadableAtSourceError as exc:
                if not drop_unreadable or len(unreadable) >= MAX_UNREADABLE:
                    raise
                unreadable.append(int(r))
                log(f"{dataset}: row {int(r)} left out: {exc}")
        end = first + len(greys)
        for enc in encoders if greys else ():
            view_batch = torch.stack([common_view(g, view, enc.size)[:1] for g in greys]).to(device)
            tokens = pool_grid(enc(view_batch).float(), GRID)
            if enc.name not in arrays:
                d = tokens.shape[-1]
                folder = folders[enc.name]
                arrays[enc.name] = {
                    "tokens": _open(folder / "tokens.npy", (n, GRID * GRID, d), np.float16, done > 0),
                    "pooled": _open(folder / "pooled.npy", (n, d), np.float32, done > 0)}
            arrays[enc.name]["tokens"][first:end] = tokens.cpu().numpy().astype(np.float16)
            arrays[enc.name]["pooled"][first:end] = tokens.mean(dim=1).cpu().numpy()
        for per_encoder in arrays.values():
            for arr in per_encoder.values():
                arr.flush()
        done = start + len(batch_rows)
        progress_path.write_text(json.dumps({"done": done, "n": n,
                                             **({"unreadable": unreadable} if unreadable else {})}))
        if done % (batch_size * 50) < batch_size or done == n:
            log(f"{dataset}: {done} / {n} images")
    arrays.clear()      # close the memory maps before the files are shortened
    if unreadable:
        _leave_out(folders.values(), rows, unreadable)
    return True
