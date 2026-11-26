"""Field-data preparation: robust scaling, patch extraction, filtering.

Each survey is divided by its own robust amplitude scale and clipped to
[-1, 1] before patches are cut, so surveys with very different absolute
amplitudes contribute comparably to training while relative amplitudes
within a survey are preserved.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..config import PatchConfig
from ..utils import get_logger
from .volumes import read_volume

log = get_logger(__name__)


def robust_scale(
    volume: np.ndarray,
    live: np.ndarray,
    quantile: float = 99.0,
    n_samples: int = 50_000,
    seed: int = 0,
) -> float:
    """Percentile of absolute amplitude over randomly drawn live samples.

    One time sample is drawn from each of ``n_samples`` random trace
    positions; dead traces are discarded. Sampling keeps the estimate cheap
    for volumes that do not fit in memory twice.
    """
    rng = np.random.default_rng(seed)
    ni, nx, nt = volume.shape
    ii = rng.integers(0, ni, size=n_samples)
    xx = rng.integers(0, nx, size=n_samples)
    keep = live[ii, xx]
    ii, xx = ii[keep], xx[keep]
    if ii.size == 0:
        return 1.0
    tt = rng.integers(0, nt, size=ii.size)
    values = np.abs(volume[ii, xx, tt])
    values = values[np.isfinite(values)]
    scale = float(np.percentile(values, quantile)) if values.size else 0.0
    return scale if scale > 0 else 1.0


def normalize_volume(volume: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(volume / scale, -1.0, 1.0).astype(np.float32)


def extract_patches(
    section: np.ndarray,
    live: np.ndarray,
    size: int,
    stride: int,
    min_live_fraction: float = 0.7,
    min_signal_fraction: float = 0.2,
) -> Iterator[np.ndarray]:
    """Yield square patches of a 2-D section that pass the quality filter.

    Parameters
    ----------
    section
        Array of shape (trace, time).
    live
        Boolean array of shape (trace,), False for padded traces.
    min_live_fraction
        Minimum fraction of the patch covered by live traces.
    min_signal_fraction
        Minimum fraction of non-zero samples in the patch.
    """
    n_trace, n_time = section.shape
    for i in range(0, n_trace - size + 1, stride):
        if live[i : i + size].mean() < min_live_fraction:
            continue
        for j in range(0, n_time - size + 1, stride):
            patch = section[i : i + size, j : j + size]
            if np.count_nonzero(patch) / patch.size >= min_signal_fraction:
                yield patch.copy()


def survey_patches(
    volume: np.ndarray, live: np.ndarray, cfg: PatchConfig, seed: int = 0
) -> np.ndarray:
    """All accepted patches of one normalised survey, in shuffled section order."""
    rng = np.random.default_rng(seed)
    patches: list[np.ndarray] = []
    for plane in cfg.planes:
        if plane not in ("inline", "crossline"):
            raise ValueError(f"unknown plane '{plane}'")
        axis = 0 if plane == "inline" else 1
        for index in rng.permutation(volume.shape[axis]):
            section = volume[index] if axis == 0 else volume[:, index]
            trace_live = live[index] if axis == 0 else live[:, index]
            patches.extend(
                extract_patches(
                    section,
                    trace_live,
                    cfg.size,
                    cfg.stride,
                    cfg.min_live_fraction,
                    cfg.min_signal_fraction,
                )
            )
            if cfg.max_per_survey and len(patches) >= cfg.max_per_survey:
                return np.stack(patches[: cfg.max_per_survey])
    if not patches:
        return np.empty((0, cfg.size, cfg.size), dtype=np.float32)
    return np.stack(patches)


def interleave(stacks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Round-robin merge of per-survey stacks.

    Returns the merged stack and the index of the source survey for every
    patch. Surveys with fewer patches simply drop out of the rotation.
    """
    order: list[tuple[int, int]] = []
    for k in range(max(len(s) for s in stacks)):
        order.extend((s, k) for s in range(len(stacks)) if k < len(stacks[s]))
    merged = np.stack([stacks[s][k] for s, k in order])
    return merged, np.array([s for s, _ in order], dtype=np.int16)


def prepare_field_patches(
    surveys: list[dict], cfg: PatchConfig, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Scale each survey, cut patches and merge them.

    ``surveys`` is a list of mappings with keys ``name``, ``path`` and,
    for SEG-Y input, ``iline_byte`` and ``xline_byte``.
    """
    stacks, scales = [], {}
    for k, survey in enumerate(surveys):
        volume, live = read_volume(
            Path(survey["path"]),
            survey.get("iline_byte", 189),
            survey.get("xline_byte", 193),
        )
        scale = robust_scale(volume, live, cfg.quantile, cfg.scale_samples, seed + k)
        stack = survey_patches(normalize_volume(volume, scale), live, cfg, seed + k)
        log.info(
            "%s: volume %s, scale %.4g, %d patches", survey["name"], volume.shape, scale, len(stack)
        )
        scales[survey["name"]] = scale
        stacks.append(stack)

    stacks = [s for s in stacks if len(s)]
    if not stacks:
        raise RuntimeError("no patch passed the quality filter")
    patches, source = interleave(stacks)
    return patches, source, scales
