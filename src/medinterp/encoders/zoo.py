"""The encoders of the clean harvest behind one interface (build spec WP2b; protocol sections 2 and 6).

Every encoder receives the same common view (the largest centred square of the decoded grey image, ``images.
common_view``), resized to its own input size with the same bicubic kernel, then normalised the way its release
does. It returns its final map as ``[B, H, W, d]``, which the harvest pools to the common 7 x 7 grid.

Facts this relies on (read from the packages and checkpoints on 2026-12-17, framing section 10):
- UMedPT: ``medinterp.encoders.umedpt`` (stage 4 before the final norm), 512 px, [0, 1] on three channels.
- RAD-DINO (``microsoft/rad-dino``, ``Dinov2Model``): 518 px, ``last_hidden_state`` of 1 + 37 x 37 tokens (no register
  tokens), after the final LayerNorm; its processor normalises with mean 0.5307 and std 0.2583 on every channel.
- TorchXRayVision (``densenet121-res224-all``): 224 px, one channel scaled to [-1024, 1024]
  (``xrv.utils.normalize``); ``model.features`` gives 1024 x 7 x 7 and ends with ``norm5`` (BatchNorm), before the
  ReLU that the package's own read-out (``features2``) applies.
- BiomedCLIP (``microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224``, open_clip with a timm ViT-B/16 trunk):
  224 px, CLIP mean and std, ``trunk.forward_features`` gives 1 class token + 14 x 14 patch tokens after the final
  LayerNorm.
- DINOv2 (``facebook/dinov2-base``, Apache 2.0, ``Dinov2Model``; added 2026-12-21): RAD-DINO's starting weights, run
  at RAD-DINO's 518 px so the two give the same 1 + 37 x 37 tokens; ImageNet mean and std per channel (its
  processor's values). Its processor resizes to 256 and crops 224 by default; 518 is our choice, so the pair differs
  only in the chest X-ray training.
- MedSigLIP (``google/medsiglip-448``, gated, Health AI Developer Foundations terms; added 2026-12-21): the vision
  tower of a SigLIP model, loaded as ``SiglipVisionModel``. SigLIP has no class token (it pools with an attention
  head), so every token of ``last_hidden_state`` (after the post-LayerNorm) is a patch token. Input side, patch size
  and normalisation are read from the checkpoint at build time, not fixed here: its config and processor were not
  readable on 2026-12-21 (gated; the token lives only in Kaggle). The SigLIP processor default is mean 0.5, std 0.5.
- CheXzero is not built here until its weight terms are clear (framing section 15).

Random-weight copies (protocol section 6) use the same architecture, freshly initialised under ``torch.manual_seed``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn

ENCODERS = ("umedpt", "raddino", "txrv", "biomedclip", "dinov2", "medsiglip")
RADDINO_ID = "microsoft/rad-dino"
RADDINO_MEAN, RADDINO_STD = 0.5307, 0.2583
BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TXRV_WEIGHTS = "densenet121-res224-all"
DINOV2_ID = "facebook/dinov2-base"
DINOV2_SIZE = 518  # RAD-DINO's input side, so both give a 37 x 37 grid
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEDSIGLIP_ID = "google/medsiglip-448"


@dataclass
class MapEncoder:
    """One frozen encoder: ``final_map(prepare(view))`` with ``view`` a ``[B, 1, size, size]`` grey batch in [0, 1].

    Attributes:
        name: e.g. ``raddino`` or ``raddino_random``.
        size: side of the common view this encoder takes.
        model: the network (moved with ``to``).
        prepare: grey view -> model input (channels and normalisation of the release).
        final_map: (model, input) -> ``[B, H, W, d]``.
    """
    name: str
    size: int
    model: nn.Module
    prepare: Callable[[torch.Tensor], torch.Tensor]
    final_map: Callable[[nn.Module, torch.Tensor], torch.Tensor]

    def to(self, device: str) -> "MapEncoder":
        self.model = self.model.to(device)
        return self

    @torch.no_grad()
    def __call__(self, view: torch.Tensor) -> torch.Tensor:
        out = self.final_map(self.model, self.prepare(view))
        if out.ndim != 4:
            raise ValueError(f"{self.name}: final map must be [B, H, W, d], got {tuple(out.shape)}")
        return out


def _three_channels(view: torch.Tensor) -> torch.Tensor:
    return view.expand(-1, 3, -1, -1)


def _tokens_to_grid(tokens: torch.Tensor, prefix: int) -> torch.Tensor:
    """Drop ``prefix`` leading tokens and reshape the rest to a square grid ``[B, s, s, d]``."""
    patches = tokens[:, prefix:]
    side = int(round(patches.shape[1] ** 0.5))
    if side * side != patches.shape[1]:
        raise ValueError(f"{patches.shape[1]} patch tokens do not form a square grid")
    return patches.reshape(patches.shape[0], side, side, patches.shape[2])


def build_umedpt(weights: Path | None, random: bool = False, init_seed: int = 0) -> MapEncoder:
    from medinterp.encoders.umedpt import UMedPTTap, build_swin

    if random:
        torch.manual_seed(init_seed)
    tap = UMedPTTap(build_swin(None if random else weights))
    return MapEncoder("umedpt_random" if random else "umedpt", 512, tap, _three_channels,
                      lambda m, x: m(x).stage4)


def build_raddino(random: bool = False, init_seed: int = 0) -> MapEncoder:
    from transformers import AutoConfig, AutoModel

    if random:
        torch.manual_seed(init_seed)
        model = AutoModel.from_config(AutoConfig.from_pretrained(RADDINO_ID))
    else:
        model = AutoModel.from_pretrained(RADDINO_ID)
    if getattr(model.config, "num_register_tokens", 0):
        raise ValueError("RAD-DINO config has register tokens; the grid reshape assumes only a class token")

    def prepare(view: torch.Tensor) -> torch.Tensor:
        return _three_channels((view - RADDINO_MEAN) / RADDINO_STD)

    return MapEncoder("raddino_random" if random else "raddino", 518, model.eval(), prepare,
                      lambda m, x: _tokens_to_grid(m(pixel_values=x).last_hidden_state, prefix=1))


def build_txrv(random: bool = False, init_seed: int = 0) -> MapEncoder:
    import torchxrayvision as xrv

    if random:
        torch.manual_seed(init_seed)
        model = xrv.models.DenseNet(weights=None)
    else:
        model = xrv.models.DenseNet(weights=TXRV_WEIGHTS)

    def prepare(view: torch.Tensor) -> torch.Tensor:
        # xrv.utils.normalize(img, maxval) = (2 * img / maxval - 1) * 1024; our view is already img / maxval.
        return (2.0 * view - 1.0) * 1024.0

    return MapEncoder("txrv_random" if random else "txrv", 224, model.eval(), prepare,
                      lambda m, x: m.features(x).permute(0, 2, 3, 1))


def build_biomedclip(random: bool = False, init_seed: int = 0) -> MapEncoder:
    import open_clip

    clip_model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_ID)
    trunk = clip_model.visual.trunk
    if random:
        trunk = copy.deepcopy(trunk)
        torch.manual_seed(init_seed)
        trunk.init_weights()
    if getattr(trunk, "num_prefix_tokens", 1) != 1:
        raise ValueError("BiomedCLIP trunk has more than a class token; the grid reshape assumes one")
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)

    def prepare(view: torch.Tensor) -> torch.Tensor:
        return (_three_channels(view) - mean.to(view.device)) / std.to(view.device)

    return MapEncoder("biomedclip_random" if random else "biomedclip", 224, trunk.eval(), prepare,
                      lambda m, x: _tokens_to_grid(m.forward_features(x), prefix=1))


def build_dinov2(random: bool = False, init_seed: int = 0) -> MapEncoder:
    from transformers import AutoConfig, AutoModel

    if random:
        torch.manual_seed(init_seed)
        model = AutoModel.from_config(AutoConfig.from_pretrained(DINOV2_ID))
    else:
        model = AutoModel.from_pretrained(DINOV2_ID)
    if getattr(model.config, "num_register_tokens", 0):
        raise ValueError("DINOv2 config has register tokens; the grid reshape assumes only a class token")
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def prepare(view: torch.Tensor) -> torch.Tensor:
        return (_three_channels(view) - mean.to(view.device)) / std.to(view.device)

    return MapEncoder("dinov2_random" if random else "dinov2", DINOV2_SIZE, model.eval(), prepare,
                      lambda m, x: _tokens_to_grid(m(pixel_values=x).last_hidden_state, prefix=1))


def siglip_map_encoder(name: str, model: nn.Module, mean: tuple[float, ...], std: tuple[float, ...]) -> MapEncoder:
    """Wrap a ``SiglipVisionModel``: input side from its config, every output token a patch token.

    Raises ValueError if the config's image size is not a multiple of its patch size (the grid would not be square).
    """
    cfg = model.config
    if cfg.image_size % cfg.patch_size:
        raise ValueError(f"{name}: image size {cfg.image_size} is not a multiple of patch size {cfg.patch_size}")
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    def prepare(view: torch.Tensor) -> torch.Tensor:
        return (_three_channels(view) - mean_t.to(view.device)) / std_t.to(view.device)

    return MapEncoder(name, cfg.image_size, model.eval(), prepare,
                      lambda m, x: _tokens_to_grid(m(pixel_values=x).last_hidden_state, prefix=0))


def build_medsiglip(random: bool = False, init_seed: int = 0) -> MapEncoder:
    """MedSigLIP's vision tower. Needs access to the gated repository (``HF_TOKEN`` in the environment)."""
    from transformers import AutoImageProcessor, SiglipVisionConfig, SiglipVisionModel

    processor = AutoImageProcessor.from_pretrained(MEDSIGLIP_ID)
    if random:
        torch.manual_seed(init_seed)
        model = SiglipVisionModel(SiglipVisionConfig.from_pretrained(MEDSIGLIP_ID))
    else:
        model = SiglipVisionModel.from_pretrained(MEDSIGLIP_ID)
    side = processor.size.get("height", model.config.image_size)
    if side != model.config.image_size:
        raise ValueError(f"MedSigLIP processor size {side} differs from its config {model.config.image_size}")
    return siglip_map_encoder("medsiglip_random" if random else "medsiglip", model,
                              tuple(processor.image_mean), tuple(processor.image_std))


def build_encoder(name: str, umedpt_weights: Path | None = None, init_seed: int = 0) -> MapEncoder:
    """Build ``name`` (one of ``ENCODERS``, optionally with the suffix ``_random``).

    Raises ValueError for an unknown name, or for trained UMedPT without ``umedpt_weights``.
    """
    base, _, suffix = name.partition("_")
    random = suffix == "random"
    if base not in ENCODERS or suffix not in ("", "random"):
        raise ValueError(f"unknown encoder {name!r}; known: {ENCODERS} and their *_random copies")
    if base == "umedpt":
        if not random and umedpt_weights is None:
            raise ValueError("trained UMedPT needs its exported weights")
        return build_umedpt(umedpt_weights, random, init_seed)
    builders = {"raddino": build_raddino, "txrv": build_txrv, "biomedclip": build_biomedclip,
                "dinov2": build_dinov2, "medsiglip": build_medsiglip}
    return builders[base](random, init_seed)
