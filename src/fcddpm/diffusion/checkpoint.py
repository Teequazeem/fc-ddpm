"""Checkpoint reading and writing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..config import RunConfig
from ..utils import ensure_dir
from .unet import UNet


def save_checkpoint(
    path: str | Path,
    step: int,
    model: UNet,
    ema_state: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: RunConfig,
) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "ema": ema_state,
        "opt": optimizer.state_dict(),
        "in_ch": model.in_ch,
        "cond_ch": model.cond_ch,
        "base": model.base,
        "time_dim": model.time_dim,
        "config": config.to_dict(),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def read_checkpoint(path: str | Path, map_location="cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not hold a checkpoint dictionary")
    if "model" not in payload and "ema" not in payload:
        # A bare state dict.
        payload = {"model": payload}
    return payload


def load_model(
    path: str | Path,
    device: torch.device | str = "cpu",
    weights: str = "ema",
) -> UNet:
    """Rebuild a U-Net from a checkpoint and put it in eval mode.

    ``weights`` selects the EMA parameters (default, used for all sampling in
    the paper) or the raw training parameters (``"model"``). The architecture
    is read from the tensor shapes, so checkpoints written before the
    metadata fields existed load as well.
    """
    payload = read_checkpoint(path)
    if weights not in ("ema", "model"):
        raise ValueError("weights must be 'ema' or 'model'")
    state = payload.get(weights) or payload.get("model") or payload.get("ema")

    kernel = state["in_conv.weight"]
    out_ch = state["out_conv.weight"].shape[0]
    model = UNet(
        in_ch=out_ch,
        cond_ch=kernel.shape[1] - out_ch,
        base=kernel.shape[0],
        time_dim=state["t_embed.1.weight"].shape[0],
    )
    model.load_state_dict(state)
    return model.to(device).eval()
