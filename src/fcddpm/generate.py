"""Batch generation with trained models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import RunConfig
from .diffusion.checkpoint import load_model
from .diffusion.sampling import sample
from .diffusion.schedule import cosine_schedule
from .utils import as_stack, resize_stack, resolve_device


def _setup(cfg: RunConfig, checkpoint: str | Path):
    device = resolve_device(cfg.device)
    d = cfg.diffusion
    schedule = cosine_schedule(d.timesteps, d.cosine_offset, d.beta_min, d.beta_max).to(device)
    model = load_model(checkpoint, device=device, weights="ema")
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    return device, schedule, model, generator


def generate_unconditional(
    cfg: RunConfig, checkpoint: str | Path, n: int, batch_size: int = 8
) -> np.ndarray:
    """Draw ``n`` unconditional samples; returns an (n, H, W) float32 array."""
    device, schedule, model, generator = _setup(cfg, checkpoint)
    size = cfg.image_size
    out = []
    for start in tqdm(range(0, n, batch_size), desc="U-DDPM"):
        b = min(batch_size, n - start)
        x = sample(model, schedule, (b, size, size), generator=generator)
        out.append(x[:, 0].cpu().numpy())
    return np.concatenate(out)


def prepare_masks(masks: np.ndarray, size: int) -> np.ndarray:
    """Binary (N, size, size) masks from arbitrary-resolution labels."""
    masks = (as_stack(masks) > 0.5).astype(np.float32)
    return (resize_stack(masks, size, mode="nearest") > 0.5).astype(np.float32)


def generate_conditional(
    cfg: RunConfig,
    checkpoint: str | Path,
    masks: np.ndarray,
    batch_size: int = 64,
    guidance_scale: float | None = None,
    progress: bool = True,
) -> np.ndarray:
    """One realization per fault mask; returns an (N, H, W) float32 array.

    Repeat a mask along the first axis to obtain several realizations of the
    same fault geometry.
    """
    device, schedule, model, generator = _setup(cfg, checkpoint)
    if model.cond_ch == 0:
        raise ValueError(f"{checkpoint} holds an unconditional model")
    size = cfg.image_size
    masks = prepare_masks(masks, size)
    scale = cfg.guidance.scale if guidance_scale is None else guidance_scale
    out = []
    for start in tqdm(range(0, len(masks), batch_size), desc="FC-DDPM", disable=not progress):
        cond = torch.from_numpy(masks[start : start + batch_size])[:, None].to(device)
        x = sample(
            model,
            schedule,
            (len(cond), size, size),
            cond=cond,
            guidance_scale=scale,
            generator=generator,
        )
        out.append(x[:, 0].cpu().numpy())
    return np.concatenate(out)
