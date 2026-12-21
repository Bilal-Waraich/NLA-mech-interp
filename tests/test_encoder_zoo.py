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
    except OSError as exc:  # weights not cached, no network, or a gated repository without access
        pytest.skip(f"{name}: {exc}")


@pytest.mark.parametrize("name,grid,d", [("raddino", 37, 768), ("txrv", 7, 1024), ("biomedclip", 14, 768),
                                          ("dinov2", 37, 768), ("medsiglip", 32, 1152)])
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


def test_dinov2_matches_its_own_processor_at_518(grey):
    from PIL import Image
    from transformers import AutoImageProcessor

    enc = build_or_skip("dinov2")
    side = min(grey.shape)
    y0, x0 = (grey.shape[0] - side) // 2, (grey.shape[1] - side) // 2
    crop = grey[y0:y0 + side, x0:x0 + side]
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    x = proc(images=Image.fromarray((crop * 255).round().astype(np.uint8)).convert("RGB"),
             size={"shortest_edge": 518}, crop_size={"height": 518, "width": 518}, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        ref = enc.final_map(enc.model, x)
    # The processor resizes an 8-bit PIL image; we resize floats with torch's bicubic kernel. On 2026-12-21 that left
    # 6 of 1,369 tokens below cosine 0.99 (lowest 0.979); 8-bit rounding alone gives a lowest of 0.994. So the bound is
    # on the 1st percentile, with a looser floor for the few tokens the resampling kernels treat differently.
    c = cosine(enc(view(enc, grey)), ref)
    assert c.quantile(0.01) > 0.99 and c.min() > 0.97


def test_siglip_wrapper_keeps_every_token_as_a_patch():
    """MedSigLIP itself is gated; a tiny SigLIP vision tower checks the wrapper: no class token, grid from config."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    from medinterp.encoders.zoo import siglip_map_encoder

    torch.manual_seed(0)
    cfg = SiglipVisionConfig(image_size=32, patch_size=8, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2)
    enc = siglip_map_encoder("tiny", SiglipVisionModel(cfg), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    view_ = torch.rand(2, 1, 32, 32)
    out = enc(view_)
    assert enc.size == 32 and out.shape == (2, 4, 4, 16)
    with torch.no_grad():
        tokens = enc.model(pixel_values=enc.prepare(view_)).last_hidden_state
    assert torch.equal(out.reshape(2, 16, 16), tokens)
    with pytest.raises(ValueError, match="multiple of patch size"):
        siglip_map_encoder("bad", SiglipVisionModel(SiglipVisionConfig(
            image_size=30, patch_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2)), (0.5,) * 3, (0.5,) * 3)


def test_medsiglip_matches_its_own_processor(grey):
    from PIL import Image
    from transformers import AutoImageProcessor

    enc = build_or_skip("medsiglip")
    side = min(grey.shape)
    y0, x0 = (grey.shape[0] - side) // 2, (grey.shape[1] - side) // 2
    crop = grey[y0:y0 + side, x0:x0 + side]
    proc = AutoImageProcessor.from_pretrained("google/medsiglip-448")
    x = proc(images=Image.fromarray((crop * 255).round().astype(np.uint8)).convert("RGB"),
             return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        ref = enc.final_map(enc.model, x)
    assert cosine(enc(view(enc, grey)), ref).min() > 0.98
