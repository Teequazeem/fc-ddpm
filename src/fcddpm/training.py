"""Training loops for U-DDPM (Algorithm 3) and FC-DDPM (Algorithm 4)."""

from __future__ import annotations

import csv
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import RunConfig
from .data.datasets import FaultPairDataset, FieldPatchDataset
from .diffusion.checkpoint import load_model, read_checkpoint, save_checkpoint
from .diffusion.ema import EMA
from .diffusion.schedule import NoiseSchedule, cosine_schedule, q_sample
from .diffusion.unet import UNet, load_pretrained_backbone
from .utils import ensure_dir, get_logger, resolve_device, seed_everything

log = get_logger(__name__)


def denoising_loss(
    model: UNet, x0: torch.Tensor, schedule: NoiseSchedule, cond: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean-squared error between the injected and the predicted noise."""
    t = torch.randint(0, schedule.timesteps, (x0.size(0),), device=x0.device)
    xt, noise = q_sample(x0, t, schedule)
    return F.mse_loss(model(xt, t, cond), noise)


def drop_condition(mask: torch.Tensor, p_uncond: float, per: str = "batch") -> torch.Tensor | None:
    """Replace the fault mask by the null condition with probability ``p_uncond``.

    ``per="batch"`` draws once per minibatch, which is how the models in the
    paper were trained; ``per="sample"`` draws independently for every image.
    """
    if per == "batch":
        return None if torch.rand(()) < p_uncond else mask
    if per == "sample":
        keep = (torch.rand(mask.size(0), 1, 1, 1, device=mask.device) >= p_uncond).to(mask.dtype)
        return mask * keep
    raise ValueError("per must be 'batch' or 'sample'")


def _cycle(loader: DataLoader) -> Iterator:
    while True:
        yield from loader


def _loader(dataset: Dataset, cfg: RunConfig, device: torch.device, seed: int) -> Iterator:
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.optim.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.optim.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    if len(loader) == 0:
        raise ValueError(
            f"dataset of {len(dataset)} items is smaller than the batch size "
            f"({cfg.optim.batch_size})"
        )
    return _cycle(loader)


class _Session:
    """Optimiser, EMA, mixed precision, logging and checkpoints for one run."""

    def __init__(self, model: UNet, cfg: RunConfig, out_dir: Path, tag: str, device: torch.device):
        self.model, self.cfg, self.tag, self.device = model, cfg, tag, device
        self.out_dir = ensure_dir(out_dir)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self.ema = EMA(model, cfg.optim.ema_decay)
        self.use_amp = cfg.optim.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.step = 0
        self.log_path = self.out_dir / f"{tag}_loss.csv"

    def resume(self, path: Path) -> None:
        payload = read_checkpoint(path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
        self.ema.load_state_dict(payload["ema"])
        self.optimizer.load_state_dict(payload["opt"])
        self.step = int(payload["step"])
        log.info("resumed %s from %s at iteration %d", self.tag, path, self.step)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp)

    def update(self, loss: torch.Tensor) -> None:
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at iteration {self.step}")
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.update(self.model)
        self.step += 1

    def save(self, name: str) -> Path:
        return save_checkpoint(
            self.out_dir / name,
            self.step,
            self.model,
            self.ema.state_dict(),
            self.optimizer,
            self.cfg,
        )

    def run(self, compute_loss) -> Path:
        cfg = self.cfg.optim
        fresh = self.step == 0
        with open(self.log_path, "w" if fresh else "a", newline="") as fh:
            writer = csv.writer(fh)
            if fresh:
                writer.writerow(["iteration", "loss"])
            running, tick = 0.0, time.time()
            self.model.train()
            while self.step < cfg.iterations:
                with self.autocast():
                    loss = compute_loss()
                self.update(loss)
                running += loss.item()

                if self.step % cfg.log_every == 0:
                    mean = running / cfg.log_every
                    rate = cfg.log_every / (time.time() - tick)
                    log.info(
                        "%s  iteration %6d/%d  loss %.4f  %.1f it/s",
                        self.tag,
                        self.step,
                        cfg.iterations,
                        mean,
                        rate,
                    )
                    writer.writerow([self.step, f"{mean:.6f}"])
                    fh.flush()
                    running, tick = 0.0, time.time()
                if self.step % cfg.save_every == 0 and self.step < cfg.iterations:
                    self.save(f"{self.tag}_step_{self.step:06d}.pt")
        final = self.save(f"{self.tag}.pt")
        log.info("%s finished after %d iterations -> %s", self.tag, self.step, final)
        return final


def train_unconditional(
    cfg: RunConfig, patches: np.ndarray, out_dir: str | Path, resume: str | Path | None = None
) -> Path:
    """Stage 1: train U-DDPM on unlabelled field patches."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    schedule = _schedule(cfg).to(device)
    model = _unet(cfg, cond_ch=0).to(device)
    session = _Session(model, cfg, Path(out_dir), "uddpm", device)
    if resume:
        session.resume(Path(resume))

    batches = _loader(FieldPatchDataset(patches, cfg.image_size), cfg, device, cfg.seed)

    def compute_loss() -> torch.Tensor:
        x0 = next(batches).to(device, non_blocking=True)
        return denoising_loss(model, x0, schedule)

    return session.run(compute_loss)


def train_conditional(
    cfg: RunConfig,
    seismic: np.ndarray,
    fault: np.ndarray,
    out_dir: str | Path,
    pretrained: str | Path | None = None,
    field_patches: np.ndarray | None = None,
    resume: str | Path | None = None,
) -> Path:
    """Stage 2: fine-tune FC-DDPM on stylized pairs with classifier-free guidance.

    When ``field_patches`` are supplied, each step also evaluates the
    unconditional loss on a batch of field data and the two terms are
    combined as ``w * L_field + (1 - w) * L_cond`` with
    ``w = cfg.guidance.field_weight``. The field term keeps the unconditional
    branch anchored to field texture while the mask channel is being learned.
    """
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    schedule = _schedule(cfg).to(device)
    model = _unet(cfg, cond_ch=1)
    if pretrained:
        source = load_model(pretrained, weights="ema")
        load_pretrained_backbone(model, source.state_dict())
        log.info("initialised from %s", pretrained)
    else:
        log.warning("no pretrained U-DDPM given; fine-tuning starts from random weights")
    model.to(device)

    session = _Session(model, cfg, Path(out_dir), "fcddpm", device)
    if resume:
        session.resume(Path(resume))

    guide = cfg.guidance
    pairs = _loader(FaultPairDataset(seismic, fault, cfg.image_size), cfg, device, cfg.seed)
    use_field = field_patches is not None and guide.field_weight > 0
    field = (
        _loader(FieldPatchDataset(field_patches, cfg.image_size), cfg, device, cfg.seed + 1)
        if use_field
        else None
    )

    def compute_loss() -> torch.Tensor:
        x0, mask = next(pairs)
        x0 = torch.nan_to_num(x0.to(device, non_blocking=True))
        mask = mask.to(device, non_blocking=True)
        cond = drop_condition(mask, guide.p_uncond, guide.drop_per)
        loss = denoising_loss(model, x0, schedule, cond)
        if field is None:
            return loss
        x_field = torch.nan_to_num(next(field).to(device, non_blocking=True))
        loss_field = denoising_loss(model, x_field, schedule, None)
        return guide.field_weight * loss_field + (1 - guide.field_weight) * loss

    return session.run(compute_loss)


def _schedule(cfg: RunConfig) -> NoiseSchedule:
    d = cfg.diffusion
    return cosine_schedule(d.timesteps, d.cosine_offset, d.beta_min, d.beta_max)


def _unet(cfg: RunConfig, cond_ch: int) -> UNet:
    m = cfg.model
    return UNet(
        in_ch=1, cond_ch=cond_ch, base=m.base_channels, time_dim=m.time_dim, groups=m.groups
    )
