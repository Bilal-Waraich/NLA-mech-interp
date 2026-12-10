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
import sys
import types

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
