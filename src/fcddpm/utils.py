"""Small helpers shared across the package."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch

LOG_FORMAT = "%(asctime)s  %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")
    return logger


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch.

    Bitwise reproducibility across GPU models or library versions is not
    guaranteed; fixing the seed makes runs on one machine repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_jsonable)
        fh.write("\n")


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")


def as_2d(array: np.ndarray) -> np.ndarray:
    """Drop singleton channel axes from a single image."""
    array = np.asarray(array)
    if array.ndim == 3:
        array = array[0] if array.shape[0] == 1 else array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {array.shape}")
    return array


def as_stack(array: np.ndarray) -> np.ndarray:
    """Return an (N, H, W) stack from (N, H, W), (N, 1, H, W) or (N, H, W, 1)."""
    array = np.asarray(array)
    if array.ndim == 4:
        if array.shape[1] == 1:
            array = array[:, 0]
        elif array.shape[-1] == 1:
            array = array[..., 0]
    if array.ndim != 3:
        raise ValueError(f"expected an image stack, got shape {array.shape}")
    return array


def resize_stack(stack: np.ndarray, size: int, mode: str = "bilinear") -> np.ndarray:
    """Resample an (N, H, W) stack to (N, size, size)."""
    stack = as_stack(stack)
    if stack.shape[1] == size and stack.shape[2] == size:
        return stack.astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))[:, None]
    kwargs = {} if mode == "nearest" else {"align_corners": False}
    out = torch.nn.functional.interpolate(tensor, size=(size, size), mode=mode, **kwargs)
    return out[:, 0].numpy()
