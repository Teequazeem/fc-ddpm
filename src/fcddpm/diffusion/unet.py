"""Noise-prediction U-Net shared by U-DDPM and FC-DDPM.

Attribute names are part of the checkpoint format: the released weights are
loaded by key, so renaming a layer here breaks compatibility.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        rate = math.log(10000.0) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device) * -rate)
        angles = t[:, None].float() * freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv residual block with an additive time embedding."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.down = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class Up(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class UNet(nn.Module):
    """Three-level encoder-decoder with widths ``base * (1, 2, 4)``.

    Parameters
    ----------
    in_ch
        Channels of the noisy image (1 for post-stack seismic).
    cond_ch
        Channels of the conditioning image concatenated to the input. Zero
        gives the unconditional model; one gives the fault-conditioned model.
    base
        Width of the first level. ``base=96`` gives 17.4 M parameters.
    time_dim
        Width of the timestep embedding.

    Input height and width must be divisible by 8.
    """

    def __init__(
        self, in_ch: int = 1, cond_ch: int = 0, base: int = 96, time_dim: int = 256, groups: int = 8
    ):
        super().__init__()
        self.in_ch = in_ch
        self.cond_ch = cond_ch
        self.base = base
        self.time_dim = time_dim

        self.t_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(in_ch + cond_ch, base, 3, padding=1)

        self.rb1 = ResBlock(base, base, time_dim, groups)
        self.down1 = Down(base)
        self.rb2 = ResBlock(base, base * 2, time_dim, groups)
        self.down2 = Down(base * 2)
        self.rb3 = ResBlock(base * 2, base * 4, time_dim, groups)
        self.down3 = Down(base * 4)

        self.mid1 = ResBlock(base * 4, base * 4, time_dim, groups)
        self.mid2 = ResBlock(base * 4, base * 4, time_dim, groups)

        self.up3 = Up(base * 4)
        self.rb4 = ResBlock(base * 8, base * 2, time_dim, groups)
        self.up2 = Up(base * 2)
        self.rb5 = ResBlock(base * 4, base, time_dim, groups)
        self.up1 = Up(base)
        self.rb6 = ResBlock(base * 2, base, time_dim, groups)

        self.out_norm = nn.GroupNorm(groups, base)
        self.out_conv = nn.Conv2d(base, in_ch, 3, padding=1)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict the noise in ``x`` at timestep ``t``.

        For a conditional model, ``cond=None`` is the unconditional branch and
        is equivalent to passing an all-zero mask.
        """
        if self.cond_ch > 0:
            if cond is None:
                cond = x.new_zeros(x.size(0), self.cond_ch, x.size(2), x.size(3))
            x = torch.cat([x, cond], dim=1)
        elif cond is not None:
            raise ValueError("this model was built without a conditioning channel")

        emb = self.t_embed(t)

        h1 = self.rb1(self.in_conv(x), emb)
        h2 = self.rb2(self.down1(h1), emb)
        h3 = self.rb3(self.down2(h2), emb)

        h = self.mid2(self.mid1(self.down3(h3), emb), emb)

        h = self.rb4(torch.cat([self.up3(h), h3], dim=1), emb)
        h = self.rb5(torch.cat([self.up2(h), h2], dim=1), emb)
        h = self.rb6(torch.cat([self.up1(h), h1], dim=1), emb)

        return self.out_conv(F.silu(self.out_norm(h)))


def load_pretrained_backbone(model: UNet, state: dict[str, torch.Tensor]) -> UNet:
    """Initialise a conditional U-Net from unconditional weights.

    Every tensor is copied except the first convolution, whose kernel gains
    ``cond_ch`` input channels. The slice acting on the seismic channel is
    copied and the slice acting on the mask is set to zero, so the model
    reproduces the unconditional prediction until fine-tuning moves it.
    """
    target = model.state_dict()
    missing = sorted(set(target) - set(state))
    unexpected = sorted(set(state) - set(target))
    if missing or unexpected:
        raise KeyError(f"state dict mismatch: missing={missing}, unexpected={unexpected}")

    for key, value in state.items():
        if value.shape == target[key].shape:
            target[key] = value.clone()
        elif key == "in_conv.weight" and value.shape[1] < target[key].shape[1]:
            inflated = torch.zeros_like(target[key])
            inflated[:, : value.shape[1]] = value
            target[key] = inflated
        else:
            raise ValueError(
                f"shape mismatch for '{key}': checkpoint {tuple(value.shape)} "
                f"vs model {tuple(target[key].shape)}"
            )
    model.load_state_dict(target)
    return model
