import hashlib
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_umedpt_state import fetch_release  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path):
    """A miniature release zip laid out like the public one (files inside an ``encoder-1.0.4.pt/`` folder)."""
    folder = tmp_path / "src" / "encoder-1.0.4.pt"
    folder.mkdir(parents=True)
    encoder = nn.ModuleDict({"backbone": nn.ModuleDict({"features": nn.Sequential(nn.Linear(3, 2))}),
                             "head": nn.Linear(2, 1)})
    squeezer = nn.ModuleDict({"conv": nn.Conv2d(4, 2, 1), "norm": nn.GroupNorm(1, 2)})
    torch.save(encoder, folder / "encoder.pt")
    torch.save(squeezer, folder / "squeezer.pt")
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in folder.iterdir():
            z.write(f, f"encoder-1.0.4.pt/{f.name}")
    return archive, _sha(folder / "encoder.pt"), _sha(folder / "squeezer.pt"), encoder


def test_fetch_release_exports_features_and_squeezer(release, tmp_path):
    archive, enc_sha, sq_sha, encoder = release
    enc_out, sq_out = fetch_release(archive.as_uri(), tmp_path / "w", enc_sha, sq_sha)
    state = load_file(enc_out)
    assert set(state) == {"features.0.weight", "features.0.bias"}
    assert torch.equal(state["features.0.weight"], encoder["backbone"]["features"][0].weight.detach())
    assert set(load_file(sq_out)) == {"conv.weight", "conv.bias", "norm.weight", "norm.bias"}


def test_fetch_release_refuses_other_encoder(release, tmp_path):
    archive, _, sq_sha, _ = release
    with pytest.raises(ValueError, match="encoder.pt SHA-256"):
        fetch_release(archive.as_uri(), tmp_path / "w", "0" * 64, sq_sha)
    assert not (tmp_path / "w" / "encoder.safetensors").exists()


def test_fetch_release_refuses_other_squeezer(release, tmp_path):
    archive, enc_sha, _, _ = release
    with pytest.raises(ValueError, match="squeezer.pt SHA-256"):
        fetch_release(archive.as_uri(), tmp_path / "w", enc_sha, "0" * 64)
