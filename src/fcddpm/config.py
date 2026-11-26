"""Typed run configuration.

Every stage reads one YAML file. Sections map onto the dataclasses below and
unknown keys raise, so a typo in a config cannot silently fall back to a
default. Individual values can be overridden from the command line with
``--set section.key=value``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    cosine_offset: float = 0.008
    beta_min: float = 1e-4
    beta_max: float = 0.02


@dataclass
class ModelConfig:
    base_channels: int = 96
    time_dim: int = 256
    groups: int = 8


@dataclass
class OptimConfig:
    iterations: int = 50_000
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    amp: bool = True
    log_every: int = 200
    save_every: int = 5000
    num_workers: int = 0


@dataclass
class GuidanceConfig:
    p_uncond: float = 0.2
    drop_per: str = "batch"  # "batch" or "sample"
    field_weight: float = 0.7
    scale: float = 3.0


@dataclass
class PatchConfig:
    size: int = 256
    stride: int = 128
    quantile: float = 99.0
    scale_samples: int = 50_000
    min_live_fraction: float = 0.7
    min_signal_fraction: float = 0.2
    planes: tuple[str, ...] = ("inline", "crossline")
    max_per_survey: int | None = None


@dataclass
class StyleTransferConfig:
    size: int = 128
    content_weight: float = 100.0
    style_weight: float = 1e7
    fk_weight: float = 50.0
    tv_weight: float = 0.0
    outer_iterations: int = 300
    lbfgs_inner: int = 20
    agc_window: int = 50
    vgg_weights: str = "imagenet"  # "imagenet", "none", or a path to a state dict


@dataclass
class DetectorConfig:
    epochs: int = 25
    batch_size: int = 16
    dropout: float = 0.25
    val_fraction: float = 0.2
    split_seed: int = 1296
    threshold: float = 0.4
    seeds: tuple[int, ...] = (0,)


@dataclass
class RunConfig:
    seed: int = 1212
    device: str = "auto"
    image_size: int = 256
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    patches: PatchConfig = field(default_factory=PatchConfig)
    nst: StyleTransferConfig = field(default_factory=StyleTransferConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls, values: dict[str, Any], where: str):
    defaults = cls()
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise KeyError(f"unknown key(s) {unknown} in config section '{where}'")
    kwargs = {}
    for name, value in values.items():
        default = getattr(defaults, name)
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), value or {}, f"{where}.{name}")
        elif isinstance(default, tuple) and value is not None:
            kwargs[name] = tuple(value)
        elif isinstance(default, float) and isinstance(value, (int, str)):
            # PyYAML reads "2e-4" as a string; accept it as a number.
            kwargs[name] = float(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _apply_override(tree: dict[str, Any], assignment: str) -> None:
    if "=" not in assignment:
        raise ValueError(f"override '{assignment}' is not of the form key=value")
    dotted, raw = assignment.split("=", 1)
    *parents, leaf = dotted.strip().split(".")
    node = tree
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> RunConfig:
    """Read a YAML config and apply ``key=value`` overrides on top of it."""
    tree: dict[str, Any] = {}
    if path is not None:
        with open(path) as fh:
            tree = yaml.safe_load(fh) or {}
    for assignment in overrides or []:
        _apply_override(tree, assignment)
    return _build(RunConfig, tree, "root")
