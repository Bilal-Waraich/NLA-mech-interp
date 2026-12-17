"""Checks of the real encoders against their releases (need the packages and the public weights; skipped otherwise)."""
import numpy as np
import pytest
import torch

from medinterp.data.images import common_view

pytest.importorskip("transformers")
pytest.importorskip("torchxrayvision")
pytest.importorskip("open_clip")

from medinterp.encoders.zoo import build_encoder  # noqa: E402


def smooth_grey(h: int = 700, w: int = 600) -> np.ndarray:
    """A grey test image with large-scale shading and fine texture. A featureless image is a bad probe: on it
    RAD-DINO's tokens change with any perturbation, even rounding to 8 bits (checked 2026-12-17), while on textured
    images 8-bit rounding leaves every token at cosine >= 0.997."""
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    texture = 0.05 * np.random.default_rng(0).standard_normal((h, w))
    return (0.5 + 0.25 * np.sin(6 * x) * np.cos(4 * y) + 0.2 * x + texture).clip(0, 1).astype(np.float32)


def view(enc, grey):
    return common_view(grey, "crop", enc.size)[:1][None]


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.flatten(1, 2), b.flatten(1, 2), dim=-1)


@pytest.fixture(scope="module")
def grey():
    return smooth_grey()


def build_or_skip(name):
    try:
        return build_encoder(name)
    except OSError as exc:  # weights not cached and no network
        pytest.skip(f"{name}: {exc}")


@pytest.mark.parametrize("name,grid,d", [("raddino", 37, 768), ("txrv", 7, 1024), ("biomedclip", 14, 768)])
def test_final_map_shapes_and_random_copies_differ(name, grid, d, grey):
    enc, rnd = build_or_skip(name), build_or_skip(name + "_random")
    a, b = enc(view(enc, grey)), rnd(view(rnd, grey))
    assert a.shape == b.shape == (1, grid, grid, d)
    assert torch.isfinite(a).all() and not torch.allclose(a, b)
    again = build_or_skip(name + "_random")
    assert torch.equal(b, again(view(again, grey)))


def test_raddino_matches_its_own_processor(grey):
    from PIL import Image
    from transformers import AutoImageProcessor

    enc = build_or_skip("raddino")
    side = min(grey.shape)
    y0, x0 = (grey.shape[0] - side) // 2, (grey.shape[1] - side) // 2
    crop = grey[y0:y0 + side, x0:x0 + side]
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    x = proc(images=Image.fromarray((crop * 255).round().astype(np.uint8)).convert("RGB"),
             return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        ref = enc.final_map(enc.model, x)
    assert cosine(enc(view(enc, grey)), ref).min() > 0.98


def test_biomedclip_matches_its_own_transform(grey):
    import open_clip
    from PIL import Image

    enc = build_or_skip("biomedclip")
    _, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    side = min(grey.shape)
    y0, x0 = (grey.shape[0] - side) // 2, (grey.shape[1] - side) // 2
    crop = grey[y0:y0 + side, x0:x0 + side]
    x = preprocess(Image.fromarray((crop * 255).round().astype(np.uint8)).convert("RGB"))[None]
    with torch.no_grad():
        ref = enc.final_map(enc.model, x)
    assert cosine(enc(view(enc, grey)), ref).min() > 0.98


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        build_encoder("chexzero")
    with pytest.raises(ValueError):
        build_encoder("umedpt")
