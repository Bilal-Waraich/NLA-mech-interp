"""Full-resolution CheXpert through Redivis (``medinterp.data.redivis_source``), with the network stubbed."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from medinterp.data.images import ImageReadError, UnreadableAtSourceError, decode_clean  # noqa: E402
from medinterp.data.redivis_source import PrefetchedFiles, chexpert_key, read_with_refetch  # noqa: E402

IDS, LABELS = REPO / "data/harvest_ids", REPO / "data/labels"


def test_chexpert_key_is_the_same_for_every_source_form():
    for path in ("CheXpert-v1.0-small/train/patient00005/study2/view1_frontal.jpg",
                 "patient00005/study2/view1_frontal.png", "train/patient00005/study2/view1_frontal"):
        assert chexpert_key(path) == "patient00005/study2/view1_frontal"
    with pytest.raises(ValueError):
        chexpert_key("rsna/abc.dcm")


def _writer(log: list, lock=threading.Lock(), fail: str | None = None):
    def fetch(name: str, dest: Path) -> None:
        if name == fail:
            raise ConnectionError("reset")
        with lock:
            log.append(name)
        dest.write_bytes(name.encode())
    return fetch


def test_prefetch_reads_ahead_from_a_resume_point_and_deletes_after_use(tmp_path):
    names = [f"f{i}.png" for i in range(10)]
    names[4] = None
    fetched: list = []
    files = PrefetchedFiles(names, _writer(fetched), tmp_path / "scratch", workers=2, ahead=3)
    path = files.get(2)                                   # a resumed harvest starts in the middle
    assert path.read_bytes() == b"f2.png"
    files.release(2)
    assert not path.exists()
    files.get(3)
    files.close()
    assert "f0.png" not in fetched and "f1.png" not in fetched and len(fetched) <= 5
    assert not (tmp_path / "scratch").exists()
    with pytest.raises(KeyError):
        PrefetchedFiles(names, _writer([]), tmp_path / "s2").get(4)


def test_prefetch_failure_names_the_file(tmp_path):
    files = PrefetchedFiles(["a.png", "b.png"], _writer([], fail="b.png"), tmp_path / "s", ahead=1)
    files.get(0)
    with pytest.raises(OSError, match="b.png"):
        files.get(1)
    files.close()


@pytest.mark.parametrize("damage, outcome", [("once", None), ("always_same", UnreadableAtSourceError),
                                             ("always_different", ImageReadError)])
def test_undecodable_download_is_fetched_again(tmp_path, damage, outcome):
    pixels = np.random.default_rng(0).integers(0, 256, size=(300, 240), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "good.png")
    good, calls = (tmp_path / "good.png").read_bytes(), []

    def fetch(name: str, dest: Path) -> None:
        calls.append(name)
        if damage == "once" and len(calls) > 1:
            dest.write_bytes(good)
            return
        start = 20_000 + (1_000 * len(calls) if damage == "always_different" else 0)
        dest.write_bytes(good[:start] + bytes(4096) + good[start + 4096:])      # a lost block, as in shard chexpert-5

    files = PrefetchedFiles(["a.png"], fetch, tmp_path / "scratch")
    if outcome is None:
        assert read_with_refetch(files, 0, decode_clean).shape == pixels.shape
    else:
        with pytest.raises(ImageReadError) as caught:
            read_with_refetch(files, 0, decode_clean)
        assert type(caught.value) is outcome
    assert len(calls) == (4 if damage == "always_different" else 2)
    files.close()


def test_sixteen_bit_png_is_scaled_not_clipped(tmp_path):
    pixels = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 16)
    path = tmp_path / "deep.png"
    Image.fromarray(pixels).save(path)
    grey = decode_clean(path)
    assert grey.min() == 0.0 and grey.max() == 1.0 and len(np.unique(grey)) > 256


def _harvest_module():
    spec = importlib.util.spec_from_file_location("harvest_script", REPO / "scripts/harvest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not (IDS / "chexpert.txt").exists() or not (LABELS / "chexpert").exists(),
                    reason="needs data/harvest_ids and data/labels")
def test_harvest_reads_redivis_files_and_falls_back_only_for_missing_images(tmp_path, monkeypatch):
    harvest = _harvest_module()
    paths = [line.strip() for line in (IDS / "chexpert.txt").read_text().splitlines()[:3]]
    keys = [chexpert_key(p) for p in paths]
    rng = np.random.default_rng(0)

    def fake_png(dest: Path) -> None:
        Image.fromarray(rng.integers(0, 256, size=(300, 240), dtype=np.uint8)).save(dest, format="PNG")

    # Images 0 and 1 are on "Redivis"; image 2 only in the fallback copy.
    monkeypatch.setattr(harvest, "open_png_table", lambda: object())
    monkeypatch.setattr(harvest, "list_png_files", lambda table: {k: f"{k}.png" for k in keys[:2]})
    monkeypatch.setattr(harvest, "redivis_fetcher", lambda table: lambda name, dest: fake_png(dest))
    fallback = tmp_path / "small"
    (fallback / Path(paths[2]).parent).mkdir(parents=True)
    Image.fromarray(rng.integers(0, 256, size=(320, 390), dtype=np.uint8)).save(fallback / paths[2])
    out, scratch = tmp_path / "out", tmp_path / "scratch"

    def argv(scratch_dir: Path, out_dir: Path, with_fallback: bool = True) -> list[str]:
        args = ["harvest.py", "--encoder", "umedpt_random", "--preprocess", "clean", "--view", "crop",
                "--size", "224", "--ids-dir", str(IDS), "--label-dir", str(LABELS), "--source", "chexpert=redivis",
                "--datasets", "chexpert", "--limit", "3", "--no-native", "--stage3-tokens", "0", "--device", "cpu",
                "--scratch", str(scratch_dir), "--out", str(out_dir)]
        return [*args, "--chexpert-fallback", str(fallback)] if with_fallback else args

    monkeypatch.setattr(sys, "argv", argv(scratch, out, with_fallback=False))
    with pytest.raises(SystemExit, match="not on Redivis"):
        harvest.main()

    monkeypatch.setattr(sys, "argv", argv(scratch, out))
    harvest.main()
    sources = json.loads((out / "chexpert/sources.json").read_text())
    assert sources["redivis"] == 2 and sources["fallback"] == [paths[2]]
    assert np.load(out / "chexpert/tokens.npy").shape == (3, 49, 1024)
    assert not scratch.exists() and not list(out.rglob("*.png"))

    monkeypatch.setattr(sys, "argv", argv(tmp_path / "o2" / "tmp", tmp_path / "o3"))
    harvest.main()                                        # scratch inside another folder is fine
    monkeypatch.setattr(sys, "argv", argv(tmp_path / "o4" / "tmp", tmp_path / "o4"))
    with pytest.raises(SystemExit, match="outside --out"):
        harvest.main()
