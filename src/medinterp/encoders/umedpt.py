"""UMedPT's encoder as torchvision ``swin_v2_b`` with the exported weights, and the taps the harvest stores.

Facts this relies on (build spec section 4, framing section 10):
- The released encoder is ``swin_v2_b`` without its head; the thesis layer ("stage 4") is the output of
  ``features[7]`` before the final ``norm``. Stage 3 is the output of ``features[5]``.
- The exported state dict (``docs/snippets/export_umedpt_state.py``, now ``scripts/export_umedpt_state.py``) holds
  only ``features.*``; ``norm.*`` and ``head.*`` stay missing, and the taps do not use them.
- UMedPT's squeezer (``squeezer.pt`` of the same release, read 2026-12-10 from the archived file and the archived
  ``mmm/mtl_modules/shared_blocks/Squeezer.py``): ``GELU(GroupNorm(1, 512)(Conv2d(1024 -> 512, 1 x 1)(stage 4)))``,
  then global average pooling, so its image vector has 512 dimensions. The source builds ``BatchNorm2d``, which
  the package converts to the stored ``GroupNorm``.

Dimensions are read from the loaded model and asserted, never assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

STAGE3_INDEX = 5
STAGE4_INDEX = 7
GRID = 7  # common token grid of every encoder (protocol section 2)


def build_swin(weights: Path | None) -> nn.Module:
    """``swin_v2_b`` with UMedPT's exported ``features.*`` weights, in eval mode.

    ``weights=None`` gives randomly initialised weights (tests and the random-weight floor).
    Raises ValueError if the state dict leaves anything other than ``norm.*`` / ``head.*`` unloaded, or holds
    unexpected keys.
    """
    from torchvision.models import swin_v2_b

    model = swin_v2_b(weights=None)
    if weights is not None:
        from safetensors.torch import load_file

        missing, unexpected = model.load_state_dict(load_file(str(weights)), strict=False)
        stray = [k for k in missing if not k.startswith(("norm.", "head."))]
        if stray or unexpected:
            raise ValueError(f"UMedPT weights do not fit swin_v2_b: missing {stray[:5]}, unexpected {unexpected[:5]}")
    return model.eval()


class Squeezer(nn.Module):
    """UMedPT's squeezer on the stage-4 map (module docstring). Input and output channels-first."""

    def __init__(self, in_channels: int = 1024, out_channels: int = 512) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(1, out_channels)
        self.activation = nn.GELU()

    def forward(self, stage4_nchw: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(stage4_nchw))).mean(dim=(2, 3))


def load_squeezer(path: Path) -> Squeezer:
    """Squeezer from a safetensors file with ``conv.weight, conv.bias, norm.weight, norm.bias``.

    ``scripts/export_umedpt_state.py --squeezer`` writes that file from the released ``squeezer.pt``.
    """
    from safetensors.torch import load_file

    state = load_file(str(path))
    out_channels, in_channels = state["conv.weight"].shape[:2]
    squeezer = Squeezer(in_channels, out_channels)
    squeezer.load_state_dict(state, strict=True)
    return squeezer.eval()


@dataclass
class Taps:
    """One forward pass, channels last: ``stage3 [B, H3, W3, 512]``, ``stage4 [B, H4, W4, 1024]``,
    ``mlp_hidden`` (only if requested) one ``[B, H4, W4, 4096]`` tensor per stage-4 block."""

    stage3: torch.Tensor
    stage4: torch.Tensor
    mlp_hidden: list[torch.Tensor] = field(default_factory=list)


class UMedPTTap(nn.Module):
    """Runs ``features[0..7]`` and returns stage 3, stage 4 and, optionally, the stage-4 MLP hidden activations.

    The MLP hidden activation of a Swin block is the GELU output inside ``block.mlp`` (``mlp[1]``), the
    ``4 * d`` -wide layer before the down projection; it is recorded with forward hooks for the WP11 pilot
    (framing decision log, 2026-11-24). The main harvest leaves it off.
    """

    def __init__(self, swin: nn.Module) -> None:
        super().__init__()
        self.features = swin.features
        self.stage4_blocks = list(self.features[STAGE4_INDEX])
        self.d_stage3 = self.features[STAGE3_INDEX][-1].mlp[3].out_features
        self.d_model = self.stage4_blocks[-1].mlp[3].out_features
        self.d_mlp = self.stage4_blocks[-1].mlp[0].out_features

    @torch.no_grad()
    def forward(self, x: torch.Tensor, record_mlp: bool = False) -> Taps:
        hidden: list[torch.Tensor] = []
        handles = []
        if record_mlp:
            for block in self.stage4_blocks:
                handles.append(block.mlp[1].register_forward_hook(lambda _m, _i, out: hidden.append(out)))
        try:
            h = x
            stage3 = None
            for index, layer in enumerate(self.features):
                h = layer(h)
                if index == STAGE3_INDEX:
                    stage3 = h
        finally:
            for handle in handles:
                handle.remove()
        assert stage3 is not None and stage3.shape[-1] == self.d_stage3, "stage-3 width differs from the model"
        assert h.shape[-1] == self.d_model, "stage-4 width differs from the model"
        return Taps(stage3=stage3, stage4=h, mlp_hidden=hidden)


def pool_grid(native: torch.Tensor, grid: int = GRID) -> torch.Tensor:
    """Adaptive average of a channels-last map ``[B, H, W, d]`` to ``[B, grid * grid, d]`` in row-major order.

    At 224 px UMedPT's stage 4 is already 7 x 7 and this is the identity.
    """
    pooled = F.adaptive_avg_pool2d(native.permute(0, 3, 1, 2), grid)
    return pooled.flatten(2).transpose(1, 2).contiguous()
