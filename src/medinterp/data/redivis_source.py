"""Full-resolution CheXpert images from CheXpert Plus on Redivis, read inside the harvest run (protocol section 2,
build spec WP2a; agreement reading in framing section 10).

Layout (checked 2026-12-10 through the API, file index only): dataset ``aimi.chexpert_plus:5yyj:v1_0``, file-index
table ``png_train:s6cj`` with 223,228 PNG files named ``patientXXXXX/studyN/viewN_frontal.png`` (no ``train/``
prefix), 8-bit grey, about 2,500-2,800 px wide and 3 MB each. 9,990 of the harvest's 10,000 CheXpert images are
there (about 22 GB); the other 10 are in neither the PNG nor the DICOM tables. ``REDIVIS_API_TOKEN`` must be set.

Agreement rules this module keeps: files are fetched one by one into a scratch folder that is not the run's output
folder and each is deleted as soon as it is decoded, so no CheXpert Plus file is stored as a Kaggle dataset or left
in a run's output.

The Redivis client is imported only when a table is opened, so the rest of the package does not need it.
"""
from __future__ import annotations

import re
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

ORGANIZATION = "aimi"
DATASET = "chexpert_plus:5yyj:v1_0"
PNG_TABLE = "png_train:s6cj"

_KEY = re.compile(r"(patient\d+/study\d+/view\d+_[a-z]+)(?:\.\w+)?$")


def chexpert_key(path: str) -> str:
    """``patientXXXXX/studyN/viewN_frontal`` from any CheXpert path (Kaggle copy, CheXpert Plus, CheXthought form
    with slashes). Raises ValueError for a path without that tail."""
    match = _KEY.search(path.replace("\\", "/"))
    if match is None:
        raise ValueError(f"not a CheXpert image path: {path!r}")
    return match.group(1)


def open_png_table():
    """The CheXpert Plus PNG file-index table (needs the ``redivis`` package and ``REDIVIS_API_TOKEN``)."""
    import redivis

    return redivis.organization(ORGANIZATION).dataset(DATASET).table(PNG_TABLE)


def list_png_files(table) -> dict[str, str]:
    """``{chexpert_key: file_name}`` of every file in the table. ``progress=False`` because the client's progress
    bar fails on this table (redivis 0.22.3: tqdm raises on an unknown total)."""
    frame = table.to_pandas_dataframe(variables=["file_name"], progress=False)
    return {chexpert_key(str(name)): str(name) for name in frame["file_name"].tolist()}


def redivis_fetcher(table, attempts: int = 3, wait_seconds: float = 5.0) -> Callable[[str, Path], None]:
    """``fetch(file_name, dest)`` that streams one file of ``table`` to ``dest``, retrying network errors.
    Raises the last error after ``attempts`` failures."""
    def fetch(name: str, dest: Path) -> None:
        for attempt in range(attempts):
            try:
                stream = table.file(name).stream()
                with open(dest, "wb") as out:
                    shutil.copyfileobj(stream, out, length=1 << 20)
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
                return
            except Exception:  # noqa: BLE001  (network errors of several libraries)
                dest.unlink(missing_ok=True)
                if attempt == attempts - 1:
                    raise
                time.sleep(wait_seconds * (attempt + 1))
    return fetch


class PrefetchedFiles:
    """Files fetched ahead of use, in the order the harvest reads them.

    ``names[i]`` is the file of position ``i`` (``None``: not fetched here). ``get(i)`` returns the local path of
    position ``i`` once it is downloaded and schedules positions ``i + 1 .. i + ahead``; ``release(i)`` deletes it.
    The harvest reads rows in increasing order from wherever it resumes, so the first ``get`` may be at any ``i``.
    ``fetch(name, dest)`` does the download (``redivis_fetcher``; a stub in tests). Downloads overlap the GPU work;
    at most ``ahead`` files sit in ``scratch`` at once. Errors of a download are raised by the ``get`` of its
    position, naming the file.
    """

    def __init__(self, names: list[str | None], fetch: Callable[[str, Path], None], scratch: Path,
                 workers: int = 8, ahead: int = 64):
        self.names, self.fetch, self.ahead = names, fetch, ahead
        self.scratch = Path(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futures: dict[int, Future] = {}

    def _dest(self, i: int) -> Path:
        return self.scratch / f"{i:06d}{Path(self.names[i]).suffix}"

    def _schedule(self, i: int) -> None:
        for j in range(i, min(i + self.ahead + 1, len(self.names))):
            if j not in self.futures and self.names[j] is not None:
                self.futures[j] = self.pool.submit(self.fetch, self.names[j], self._dest(j))

    def get(self, i: int) -> Path:
        if self.names[i] is None:
            raise KeyError(f"position {i} has no file in this source")
        self._schedule(i)
        try:
            self.futures[i].result()
        except Exception as exc:
            raise OSError(f"download of {self.names[i]} failed: {exc}") from exc
        return self._dest(i)

    def release(self, i: int) -> None:
        self.futures.pop(i, None)
        self._dest(i).unlink(missing_ok=True)

    def close(self) -> None:
        """Stop the downloads and delete every fetched file."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self.scratch, ignore_errors=True)
