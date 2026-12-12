"""Export UMedPT's released encoder (and optionally its squeezer) as plain safetensors, without the ``mmm`` package.

Moved from ``docs/snippets/export_umedpt_state.py`` (build spec WP2a item 6). Unpickling the release normally
needs the whole ``mmm`` package; classes that cannot be imported are replaced by empty ``nn.Module`` stand-ins,
which is enough to restore parameters and buffers. The stand-ins accept any constructor arguments because some
pickled objects (configuration enums of the squeezer) are rebuilt by calling their class.

Run:  python -I scripts/export_umedpt_state.py <encoder.pt> <encoder.safetensors> [--squeezer <squeezer.pt> <out>]
      [--expect-sha256 <hex of encoder.pt>]
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import shutil
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

STUBBED: set[str] = set()


def _stub_init(self, *args, **kwargs) -> None:
    nn.Module.__init__(self)


class _StubMeta(type):
    """Metaclass so that ``getattr(StubClass, "Nested")`` (used by pickle for nested classes) also yields a stub."""

    def __getattr__(cls, attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        STUBBED.add(f"{cls.__module__}.{cls.__name__}.{attr}")
        nested = _StubMeta(attr, (nn.Module,), {"__module__": cls.__module__, "__init__": _stub_init})
        setattr(cls, attr, nested)
        return nested


class StubUnpickler(pickle.Unpickler):
    """Unpickler that substitutes an empty ``nn.Module`` subclass for any class it cannot import."""

    def find_class(self, module_name: str, name: str):
        try:
            return super().find_class(module_name, name)
        except (ImportError, AttributeError):
            STUBBED.add(f"{module_name}.{name}")
            return _StubMeta(name, (nn.Module,), {"__module__": module_name, "__init__": _stub_init})


stub_pickle = types.ModuleType("stub_pickle")
stub_pickle.Unpickler = StubUnpickler
stub_pickle.load = lambda f, **kw: StubUnpickler(f, **kw).load()
stub_pickle.__name__ = "pickle"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export_encoder(src: str, dst: str) -> None:
    encoder = torch.load(src, map_location="cpu", weights_only=False, pickle_module=stub_pickle)
    out = {"features." + k.split(".features.", 1)[1]: v.contiguous()
           for k, v in encoder.state_dict().items() if ".features." in k}
    print("encoder tensors:", len(out), "parameters:", sum(v.numel() for v in out.values()))
    save_file(out, dst)


def export_squeezer(src: str, dst: str) -> None:
    squeezer = torch.load(src, map_location="cpu", weights_only=False, pickle_module=stub_pickle)
    state = {k: v.contiguous() for k, v in squeezer.state_dict().items()}
    expected = {"conv.weight", "conv.bias", "norm.weight", "norm.bias"}
    if set(state) != expected:
        sys.exit(f"unexpected squeezer keys {sorted(state)}")
    if not isinstance(squeezer.norm, nn.GroupNorm) or squeezer.norm.num_groups != 1:
        sys.exit(f"squeezer norm is {squeezer.norm!r}, expected GroupNorm(1, C) (framing section 10)")
    print("squeezer:", {k: tuple(v.shape) for k, v in state.items()})
    save_file(state, dst)


def _find_one(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name))
    if len(hits) != 1:
        raise ValueError(f"expected one {name} in the release, found {len(hits)}")
    return hits[0]


def fetch_release(url: str, workdir: Path, encoder_sha256: str,
                  squeezer_sha256: str | None = None) -> tuple[Path, Path | None]:
    """Download the public UMedPT release zip, check its files and export them as safetensors.

    Used inside Kaggle runs (build spec WP2a item 6), where the weights must not be uploaded as a dataset: the zip,
    the unpacked release and the exports stay in ``workdir``, which the caller keeps outside the run's output.

    Args:
        url: the release zip (``https://...`` or ``file://...``).
        workdir: scratch folder; created if needed.
        encoder_sha256: SHA-256 that ``encoder.pt`` must have.
        squeezer_sha256: if given, ``squeezer.pt`` is checked against it and exported too.

    Returns:
        Paths of the exported encoder and (or ``None``) squeezer safetensors.

    Raises:
        ValueError: a file's SHA-256 differs from the expected one, or the zip does not hold exactly one
            ``encoder.pt`` (or ``squeezer.pt``).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    archive = workdir / "release.zip"
    if not archive.exists():
        # The release server answers 403 to urllib's default "Python-urllib" User-Agent (seen 2026-12-12).
        request = urllib.request.Request(url, headers={"User-Agent": "medinterp-harvest"})
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(request) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        partial.rename(archive)
    unpacked = workdir / "release"
    if not unpacked.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)
    encoder_pt = _find_one(unpacked, "encoder.pt")
    if sha256(str(encoder_pt)) != encoder_sha256:
        raise ValueError("encoder.pt SHA-256 differs from the expected release")
    encoder_out = workdir / "encoder.safetensors"
    export_encoder(str(encoder_pt), str(encoder_out))
    squeezer_out = None
    if squeezer_sha256 is not None:
        squeezer_pt = _find_one(unpacked, "squeezer.pt")
        if sha256(str(squeezer_pt)) != squeezer_sha256:
            raise ValueError("squeezer.pt SHA-256 differs from the expected release")
        squeezer_out = workdir / "squeezer.safetensors"
        export_squeezer(str(squeezer_pt), str(squeezer_out))
    return encoder_out, squeezer_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder_pt")
    ap.add_argument("encoder_out")
    ap.add_argument("--squeezer", nargs=2, metavar=("SQUEEZER_PT", "OUT"))
    ap.add_argument("--expect-sha256", help="refuse to export if encoder.pt has another SHA-256")
    args = ap.parse_args()
    if args.expect_sha256 and sha256(args.encoder_pt) != args.expect_sha256:
        sys.exit("encoder.pt SHA-256 differs from the expected release")
    export_encoder(args.encoder_pt, args.encoder_out)
    if args.squeezer:
        export_squeezer(*args.squeezer)
    print("stubbed classes:", len(STUBBED))


if __name__ == "__main__":
    main()
