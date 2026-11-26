"""Datasets for the two training stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..utils import as_stack

SEISMIC_KEYS = ("seismic", "data")
FAULT_KEYS = ("fault", "labels")


def _first_present(archive, keys: tuple[str, ...], path) -> np.ndarray:
    for key in keys:
        if key in archive:
            return archive[key]
    raise KeyError(f"{path} has none of the arrays {keys}; found {list(archive.keys())}")


def load_field_patches(path: str | Path) -> np.ndarray:
    """Field patches as a float32 (N, H, W) stack scaled to [-1, 1]."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as archive:
            patches = _first_present(archive, ("patches",) + SEISMIC_KEYS, path)
    else:
        patches = np.load(path)
    return np.nan_to_num(as_stack(patches).astype(np.float32))


def load_fault_pairs(path: str | Path) -> dict[str, np.ndarray]:
    """Seismic/fault pairs from an ``.npz`` archive.

    Accepts the key names used by the archived files (``seismic``/``fault``
    for stylized and generated sets, ``data``/``labels`` for the FaultSeg3D
    slices). A stylized archive also carries the synthetic ``original``.
    """
    with np.load(path) as archive:
        out = {
            "seismic": as_stack(_first_present(archive, SEISMIC_KEYS, path)).astype(np.float32),
            "fault": (as_stack(_first_present(archive, FAULT_KEYS, path)) > 0.5).astype(np.float32),
        }
        if "original" in archive:
            out["original"] = as_stack(archive["original"]).astype(np.float32)
    if len(out["seismic"]) != len(out["fault"]):
        raise ValueError(f"{path}: {len(out['seismic'])} images but {len(out['fault'])} masks")
    return out


class FieldPatchDataset(Dataset):
    """Unlabelled field patches, optionally resampled to ``size``."""

    def __init__(self, patches: np.ndarray, size: int | None = None):
        self.patches = as_stack(patches)
        self.size = size

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(self.patches[index])).float()[None]
        if self.size is not None and x.shape[-1] != self.size:
            x = F.interpolate(
                x[None], size=(self.size, self.size), mode="bilinear", align_corners=False
            )[0]
        return x


class FaultPairDataset(Dataset):
    """Stylized seismic patches with their fault masks.

    Images are resampled to ``size`` (bilinear for seismic, nearest for the
    mask), divided by their 99.5th amplitude percentile and clipped to
    [-1, 1]. Masks are returned as {0, 1} floats.
    """

    def __init__(self, seismic: np.ndarray, fault: np.ndarray, size: int = 128):
        self.seismic = as_stack(seismic)
        self.fault = as_stack(fault)
        if len(self.seismic) != len(self.fault):
            raise ValueError("seismic and fault stacks differ in length")
        self.size = size

    def __len__(self) -> int:
        return len(self.seismic)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(self.seismic[index])).float()[None, None]
        m = torch.from_numpy(np.ascontiguousarray(self.fault[index])).float()[None, None]
        shape = (self.size, self.size)
        if x.shape[-2:] != shape:
            x = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
            m = F.interpolate(m, size=shape, mode="nearest")
        scale = torch.quantile(x.flatten(), 0.995).clamp(min=1e-6)
        x = (x / scale).clamp(-1, 1)
        return x[0], (m[0] > 0.5).float()
