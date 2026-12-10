"""Reader of the clean harvest (build spec section 3.2): the same interface as ``ArchivedActivations``, with the
normalisation of protocol section 2 applied at load time from train-split statistics.

Layout read: ``<root>/<dataset>/tokens.npy`` (float16 ``[n_images, 49, d]``, raw final map pooled to 7 x 7) or, with
``grid="native"``, ``tokens_native.npy`` (``[n_images, H * W, d]``), plus ``rows.npy`` (the dataset rows harvested,
which must be all of them, in order).

Normalisations (protocol section 2, 2026-11-25):

``rms_dataset``   every token scaled to norm d (as the thesis harvest: its archived tokens have norm 1024 exactly,
                  checked 2026-12-10), then the mean of the train images' tokens of the token's own dataset
                  subtracted. Primary for UMedPT's RQ1 analyses.
``scale_global``  one scale per encoder, so that the mean norm of the train tokens is sqrt(d), then the mean of all
                  train tokens (pooled over datasets) subtracted. Primary for P2.2 and across encoders.
``raw``           the stored values, for checks.

Only train images enter the statistics, so the val and test images do not shape their own centring (the thesis
harvest centred with every image of a dataset, which made a dataset-identity probe anti-predict on val; track A
notes, 2026-11-25). The statistics are computed in float64 in one pass at construction and kept in ``stats``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .archive import DatasetBlock

NORMALISATIONS = ("rms_dataset", "scale_global", "raw")
GRIDS = {"pooled": "tokens.npy", "native": "tokens_native.npy"}


class HarvestActivations:
    """Lazy, chunked reader over a clean harvest, normalised with train statistics.

    ``splits`` maps each dataset to ``{"train": bool[n_images], ...}`` aligned to dataset rows (``split_masks``); it is
    needed for every normalisation but ``raw``. Raises ValueError for an unknown normalisation or grid, a harvest that
    is not complete and in row order, or masks of the wrong length; FileNotFoundError for a missing token file.
    Complexity: one pass over the train images at construction; reads afterwards are chunked memory-map slices.
    """

    def __init__(self, root: Path | str, splits: dict[str, dict[str, np.ndarray]] | None = None,
                 normalisation: str = "rms_dataset", grid: str = "pooled", datasets: list[str] | None = None,
                 chunk_images: int = 512) -> None:
        if normalisation not in NORMALISATIONS:
            raise ValueError(f"normalisation must be one of {NORMALISATIONS}, got {normalisation!r}")
        if grid not in GRIDS:
            raise ValueError(f"grid must be one of {tuple(GRIDS)}, got {grid!r}")
        if normalisation != "raw" and splits is None:
            raise ValueError(f"normalisation {normalisation!r} needs the split masks")
        self.root, self.normalisation, self.grid = Path(root), normalisation, grid
        names = datasets or sorted(p.name for p in self.root.iterdir() if (p / GRIDS[grid]).exists())
        self._tokens: dict[str, np.ndarray] = {}
        self.blocks: dict[str, DatasetBlock] = {}
        start = 0
        for index, name in enumerate(names):
            tokens = np.load(self.root / name / GRIDS[grid], mmap_mode="r")
            rows = np.load(self.root / name / "rows.npy")
            if not np.array_equal(rows, np.arange(tokens.shape[0])):
                raise ValueError(f"{name}: the harvest must hold every row of the dataset in order")
            if splits is not None and len(splits[name]["train"]) != tokens.shape[0]:
                raise ValueError(f"{name}: {tokens.shape[0]} harvested images, {len(splits[name]['train'])} in the split")
            self._tokens[name] = tokens
            n_tokens = tokens.shape[0] * tokens.shape[1]
            self.blocks[name] = DatasetBlock(name, index, start, start + n_tokens, tokens.shape[1])
            start += n_tokens
        first = next(iter(self._tokens.values()))
        self.n_patches, self.d_model = int(first.shape[1]), int(first.shape[2])
        self.dataset_names = names
        self.stats = self._statistics(splits, chunk_images)

    # ------------------------------------------------------------------ statistics

    def _raw_chunks(self, name: str, images: np.ndarray, chunk_images: int) -> Iterator[np.ndarray]:
        for i in range(0, images.size, chunk_images):
            sel = images[i:i + chunk_images]
            yield np.asarray(self._tokens[name][sel], dtype=np.float64).reshape(-1, self.d_model)

    def _statistics(self, splits, chunk_images: int) -> dict:
        d = self.d_model
        if self.normalisation == "raw":
            return {"normalisation": "raw"}
        train = {n: np.flatnonzero(splits[n]["train"]) for n in self.dataset_names}
        if self.normalisation == "rms_dataset":
            means = {}
            for name in self.dataset_names:
                total, count = np.zeros(d), 0
                for x in self._raw_chunks(name, train[name], chunk_images):
                    total += (x * (d / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12))).sum(axis=0)
                    count += x.shape[0]
                means[name] = (total / max(count, 1)).astype(np.float32)
            return {"normalisation": "rms_dataset", "token_norm": float(d), "means": means}
        norm_sum, total, count = 0.0, np.zeros(d), 0
        for name in self.dataset_names:
            for x in self._raw_chunks(name, train[name], chunk_images):
                norm_sum += float(np.linalg.norm(x, axis=1).sum())
                total += x.sum(axis=0)
                count += x.shape[0]
        scale = np.sqrt(d) / (norm_sum / max(count, 1))
        return {"normalisation": "scale_global", "scale": float(scale),
                "mean": (scale * total / max(count, 1)).astype(np.float32)}

    # ------------------------------------------------------------------ reading

    def normalise(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Apply this reader's normalisation to raw tokens ``x [n, d]`` of dataset ``name``."""
        if self.normalisation == "raw":
            return x
        if self.normalisation == "rms_dataset":
            x = x * (self.d_model / x.norm(dim=1, keepdim=True).clamp_min(1e-12))
            return x - torch.from_numpy(self.stats["means"][name])
        return x * self.stats["scale"] - torch.from_numpy(self.stats["mean"])

    def iter_token_chunks(self, dataset: str, images_per_chunk: int = 512) -> Iterator[tuple[int, torch.Tensor]]:
        """Yield ``(first_image_index, tokens[n_img * n_patches, d_model])``, image-aligned, float32, normalised."""
        tokens = self._tokens[dataset]
        for img0 in range(0, tokens.shape[0], images_per_chunk):
            raw = torch.from_numpy(np.asarray(tokens[img0:img0 + images_per_chunk], dtype=np.float32))
            yield img0, self.normalise(dataset, raw.reshape(-1, self.d_model))

    def tokens(self, dataset: str, rows) -> torch.Tensor:
        """Normalised tokens of the given image rows, ``[len(rows) * n_patches, d_model]``."""
        rows = np.asarray(rows)
        raw = torch.from_numpy(np.asarray(self._tokens[dataset][rows], dtype=np.float32))
        return self.normalise(dataset, raw.reshape(-1, self.d_model))
