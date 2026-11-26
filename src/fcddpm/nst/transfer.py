"""Neural style transfer from field to synthetic seismic images.

Follows Park et al. (2022): the synthetic image supplies the content
(structure) target and a field patch supplies the style (texture) target,
both measured on VGG-19 activations. A spectral term keeps the
frequency-wavenumber amplitude spectrum of the result close to that of the
content image so reflector and fault geometry are not displaced.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from torch import nn
from tqdm.auto import tqdm

from ..config import StyleTransferConfig
from ..utils import as_2d

# Slices of torchvision's VGG-19 ``features`` ending at relu1_1 ... relu5_1.
_VGG_SLICES = ((0, 2), (2, 7), (7, 12), (12, 21), (21, 30))
_CONTENT_LAYER = 3
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGFeatures(nn.Module):
    """Frozen VGG-19 returning activations at five depths."""

    def __init__(self, weights: str = "imagenet"):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:
            raise ImportError(
                "style transfer needs torchvision; install with `pip install fc-ddpm[nst]`"
            ) from exc

        if weights == "imagenet":
            vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        else:
            vgg = models.vgg19(weights=None)
            if weights != "none":
                vgg.load_state_dict(
                    torch.load(Path(weights), map_location="cpu", weights_only=True)
                )
        layers = list(vgg.features.eval().children())
        self.slices = nn.ModuleList(nn.Sequential(*layers[a:b]) for a, b in _VGG_SLICES)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        for block in self.slices:
            x = block(x)
            feats.append(x)
        return feats


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    flat = feat.view(b, c, h * w)
    return flat @ flat.transpose(1, 2) / (c * h * w)


def fk_log_amplitude(x: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.fftshift(torch.fft.fft2(x[:, 0]), dim=(-2, -1))
    return torch.log1p(spectrum.abs())


class StyleTransfer:
    """Reusable style-transfer operator bound to one style target."""

    def __init__(self, cfg: StyleTransferConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.vgg = VGGFeatures(cfg.vgg_weights).to(self.device).eval()
        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.style_grams: list[torch.Tensor] | None = None

    def to_vgg_input(self, image: np.ndarray) -> torch.Tensor:
        """AGC, robust rescaling to [0, 1], resampling and ImageNet normalisation."""
        image = as_2d(image).astype(np.float32)
        if self.cfg.agc_window > 0:
            envelope = uniform_filter1d(np.abs(image), size=self.cfg.agc_window, axis=0)
            image = image / np.maximum(envelope, 1e-8)
        lo, hi = np.percentile(image, [2, 98])
        image = (np.clip(image, lo, hi) - lo) / (hi - lo + 1e-8)
        x = torch.from_numpy(image.astype(np.float32))[None, None].to(self.device)
        size = (self.cfg.size, self.cfg.size)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std

    def from_vgg_output(self, x: torch.Tensor) -> np.ndarray:
        image = (x.detach() * self.std + self.mean)[0, 0].cpu().numpy()
        lo, hi = np.percentile(image, [2, 98])
        return (2 * (np.clip(image, lo, hi) - lo) / (hi - lo + 1e-8) - 1).astype(np.float32)

    @torch.no_grad()
    def set_style(self, references: list[np.ndarray]) -> None:
        """Average the Gram matrices of one or more field reference images."""
        total = None
        for ref in references:
            grams = [gram_matrix(f) for f in self.vgg(self.to_vgg_input(ref))]
            total = grams if total is None else [a + b for a, b in zip(total, grams)]
        self.style_grams = [g / len(references) for g in total]

    def __call__(self, content: np.ndarray, style_weight: float | None = None) -> np.ndarray:
        """Stylize one synthetic image; returns a (size, size) array in [-1, 1]."""
        if self.style_grams is None:
            raise RuntimeError("call set_style() before stylizing")
        cfg = self.cfg
        style_weight = cfg.style_weight if style_weight is None else style_weight

        content_x = self.to_vgg_input(content)
        with torch.no_grad():
            content_feat = self.vgg(content_x)[_CONTENT_LAYER]
            content_fk = fk_log_amplitude(content_x)

        output = content_x.clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS([output], lr=1.0, max_iter=cfg.lbfgs_inner)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            feats = self.vgg(output)
            loss = cfg.content_weight * F.mse_loss(feats[_CONTENT_LAYER], content_feat)
            style = sum(F.mse_loss(gram_matrix(f), g) for f, g in zip(feats, self.style_grams))
            loss = loss + style_weight * style / len(self.style_grams)
            loss = loss + cfg.fk_weight * F.mse_loss(fk_log_amplitude(output), content_fk)
            if cfg.tv_weight > 0:
                tv = (output[..., :, 1:] - output[..., :, :-1]).abs().sum() + (
                    output[..., 1:, :] - output[..., :-1, :]
                ).abs().sum()
                loss = loss + cfg.tv_weight * tv
            loss.backward()
            return loss

        for _ in range(cfg.outer_iterations):
            optimizer.step(closure)
        return self.from_vgg_output(output)


def stylize_stack(
    content: np.ndarray,
    style_references: list[np.ndarray],
    cfg: StyleTransferConfig,
    device: torch.device | str = "cpu",
    style_weight: float | None = None,
    progress: bool = True,
) -> np.ndarray:
    """Stylize every image of an (N, H, W) stack against the same style target."""
    transfer = StyleTransfer(cfg, device)
    transfer.set_style(style_references)
    out = np.empty((len(content), cfg.size, cfg.size), dtype=np.float32)
    for i in tqdm(range(len(content)), desc="style transfer", disable=not progress):
        out[i] = transfer(content[i], style_weight)
    return out
