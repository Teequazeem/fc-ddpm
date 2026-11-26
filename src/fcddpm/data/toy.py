"""Small synthetic stand-ins for the real inputs.

These exist so that every stage of the pipeline can be exercised in minutes
on a laptop, in the test suite and in the smoke test. They are not a
substitute for the field surveys or for FaultSeg3D and nothing in the paper
was computed from them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from ..utils import ensure_dir


def ricker(peak_frequency: float, dt: float = 0.004, length: float = 0.128) -> np.ndarray:
    t = np.arange(-length / 2, length / 2 + dt, dt)
    arg = (np.pi * peak_frequency * t) ** 2
    return (1 - 2 * arg) * np.exp(-arg)


def _layered_section(rng: np.random.Generator, n_time: int, n_trace: int, f0: float) -> np.ndarray:
    """Convolutional section with gently folded layering; shape (time, trace)."""
    pad = n_time // 2
    reflectivity = rng.normal(size=n_time + 2 * pad) * (rng.random(n_time + 2 * pad) < 0.25)
    x = np.linspace(0, 1, n_trace)
    fold = sum(
        rng.uniform(2, 0.08 * n_time)
        * np.sin(2 * np.pi * (rng.uniform(0.3, 1.5) * x + rng.random()))
        for _ in range(2)
    )
    rows = np.arange(n_time)[:, None] + pad + fold[None, :]
    section = np.interp(rows.ravel(), np.arange(reflectivity.size), reflectivity).reshape(
        rows.shape
    )
    wavelet = ricker(f0)
    return np.apply_along_axis(lambda tr: np.convolve(tr, wavelet, mode="same"), 0, section)


def faulted_pair(
    rng: np.random.Generator, size: int = 64, n_faults: tuple[int, int] = (1, 3)
) -> tuple[np.ndarray, np.ndarray]:
    """One synthetic section with planar normal faults and its fault mask."""
    section = _layered_section(rng, size, size, f0=rng.uniform(25, 40))
    mask = np.zeros((size, size), dtype=np.float32)
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float32)
    for _ in range(rng.integers(n_faults[0], n_faults[1] + 1)):
        x0 = rng.uniform(0.15, 0.85) * size
        slope = np.tan(np.deg2rad(rng.uniform(-30, 30)))
        throw = rng.uniform(3, 8) * rng.choice([-1, 1])
        trace = x0 + slope * (rows - size / 2)
        hanging = cols > trace
        section = map_coordinates(section, [rows - throw * hanging, cols], order=1, mode="nearest")
        mask[np.abs(cols - trace) < 0.75] = 1.0
    section = section / (np.quantile(np.abs(section), 0.99) + 1e-8)
    return np.clip(section, -1, 1).astype(np.float32), mask


def field_like_volume(
    rng: np.random.Generator, shape: tuple[int, int, int], gain: float, noise: float
) -> np.ndarray:
    """Volume of shape (inline, crossline, time) with band-limited noise."""
    ni, nx, nt = shape
    f0 = rng.uniform(20, 35)
    base = _layered_section(rng, nt, nx, f0).T  # (crossline, time)
    drift = gaussian_filter(rng.normal(size=(ni, nx)), 6) * 6
    volume = np.empty(shape, dtype=np.float32)
    samples = np.arange(nt)
    for i in range(ni):
        for j in range(nx):
            volume[i, j] = np.interp(samples + drift[i, j], samples, base[j])
    volume += noise * gaussian_filter(rng.normal(size=shape), (0.5, 0.5, 1.0)).astype(np.float32)
    return (gain * volume).astype(np.float32)


def write_toy_inputs(out_dir: str | Path, size: int = 64, n_pairs: int = 96, seed: int = 0) -> Path:
    """Write three toy volumes, a labelled synthetic set and a labelled test set."""
    out_dir = ensure_dir(out_dir)
    rng = np.random.default_rng(seed)

    surveys = {"alpha": (1.0, 0.15), "beta": (40.0, 0.3), "gamma": (2.5e3, 0.2)}
    lines = ["surveys:"]
    for name, (gain, noise) in surveys.items():
        volume = field_like_volume(rng, (12, 2 * size + 8, 2 * size), gain, noise)
        np.save(out_dir / f"{name}.npy", volume)
        lines += [f"  - name: {name}", f"    path: {out_dir / (name + '.npy')}"]
    (out_dir / "surveys.yaml").write_text("\n".join(lines) + "\n")

    pairs = [faulted_pair(rng, size) for _ in range(n_pairs)]
    np.savez_compressed(
        out_dir / "synthetic_pairs.npz",
        data=np.stack([p[0] for p in pairs]),
        labels=np.stack([p[1] for p in pairs]),
    )

    test = [faulted_pair(rng, 2 * size) for _ in range(4)]
    noisy = [s + 0.2 * gaussian_filter(rng.normal(size=s.shape), 1.0) for s, _ in test]
    np.savez_compressed(
        out_dir / "labelled_sections.npz",
        seismic=np.stack(noisy).astype(np.float32),
        fault=np.stack([m for _, m in test]),
    )
    return out_dir
