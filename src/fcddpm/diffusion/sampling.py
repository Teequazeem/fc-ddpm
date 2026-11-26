"""Ancestral sampling for U-DDPM and FC-DDPM (Algorithms 5 and 6)."""

from __future__ import annotations

import torch
from tqdm.auto import tqdm

from .schedule import NoiseSchedule
from .unet import UNet


@torch.no_grad()
def sample(
    model: UNet,
    schedule: NoiseSchedule,
    shape: tuple[int, int, int],
    cond: torch.Tensor | None = None,
    guidance_scale: float = 3.0,
    generator: torch.Generator | None = None,
    progress: bool = False,
) -> torch.Tensor:
    """Run the reverse process from Gaussian noise.

    Parameters
    ----------
    model
        Network holding the EMA parameters, in eval mode.
    shape
        ``(n, height, width)`` of the batch to generate.
    cond
        Fault masks of shape ``(n, 1, height, width)``. If given, the noise
        estimate is the classifier-free combination
        ``eps_u + s * (eps_c - eps_u)``; otherwise sampling is unconditional.
    guidance_scale
        ``s`` in the expression above. ``s = 1`` is plain conditional sampling.
    generator
        Source of randomness on the model's device, for repeatable draws.

    Returns
    -------
    Tensor of shape ``(n, 1, height, width)`` clipped to ``[-1, 1]``.
    """
    device = next(model.parameters()).device
    n, height, width = shape
    if cond is not None and cond.shape[0] != n:
        raise ValueError(f"got {cond.shape[0]} masks for a batch of {n}")

    def randn() -> torch.Tensor:
        return torch.randn(n, model.in_ch, height, width, device=device, generator=generator)

    x = randn()
    steps = range(schedule.timesteps - 1, -1, -1)
    for i in tqdm(steps, disable=not progress, leave=False, desc="sampling"):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        if cond is None:
            eps = model(x, t)
        else:
            eps_u = model(x, t, None)
            eps_c = model(x, t, cond)
            eps = eps_u + guidance_scale * (eps_c - eps_u)

        beta, alpha, alpha_bar = schedule.betas[i], schedule.alphas[i], schedule.alpha_bar[i]
        mean = (x - beta / (1 - alpha_bar).sqrt() * eps) / alpha.sqrt()
        x = mean + beta.sqrt() * randn() if i > 0 else mean
    return x.clamp(-1, 1)
