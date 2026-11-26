"""Forward-process noise schedule (Algorithms 1 and 2 of the paper)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NoiseSchedule:
    """Per-timestep variances; index ``t - 1`` holds the value for timestep ``t``."""

    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bar: torch.Tensor

    @property
    def timesteps(self) -> int:
        return self.betas.numel()

    def to(self, device) -> NoiseSchedule:
        return NoiseSchedule(
            self.betas.to(device), self.alphas.to(device), self.alpha_bar.to(device)
        )


def cosine_schedule(
    timesteps: int = 1000,
    offset: float = 0.008,
    beta_min: float = 1e-4,
    beta_max: float = 0.02,
) -> NoiseSchedule:
    """Cosine schedule of Nichol and Dhariwal (2021) with clipped betas.

    The betas implied by the cosine curve are clipped to ``[beta_min,
    beta_max]`` and the cumulative product is recomputed from the clipped
    values, so ``alpha_bar`` is exactly consistent with the betas used by the
    reverse process.
    """
    steps = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    curve = torch.cos(((steps / timesteps) + offset) / (1 + offset) * math.pi / 2) ** 2
    betas = (1 - curve[1:] / curve[:-1]).clamp(beta_min, beta_max).float()
    alphas = 1.0 - betas
    return NoiseSchedule(betas=betas, alphas=alphas, alpha_bar=torch.cumprod(alphas, dim=0))


def q_sample(
    x0: torch.Tensor,
    t: torch.Tensor,
    schedule: NoiseSchedule,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``x_t ~ q(x_t | x_0)`` in closed form and return ``(x_t, noise)``."""
    if noise is None:
        noise = torch.randn_like(x0)
    a = schedule.alpha_bar[t].view(-1, 1, 1, 1).clamp(1e-5, 1 - 1e-5)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise, noise
