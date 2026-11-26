"""Reading post-stack volumes."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_volume(
    path: str | Path, iline_byte: int = 189, xline_byte: int = 193
) -> tuple[np.ndarray, np.ndarray]:
    """Load a 3-D post-stack volume.

    Returns
    -------
    amplitude : float32 array of shape (inline, crossline, time)
    live : bool array of shape (inline, crossline), False for padded traces

    ``.npy`` files are read as they are. SEG-Y files need the optional
    ``segyio`` dependency and the trace-header byte positions of the inline
    and crossline numbers, which differ between surveys.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        amplitude = np.load(path, mmap_mode="r")
        if amplitude.ndim != 3:
            raise ValueError(f"{path} holds an array of shape {amplitude.shape}, expected 3-D")
        amplitude = np.asarray(amplitude, dtype=np.float32)
    elif suffix in (".sgy", ".segy"):
        amplitude = _read_segy(path, iline_byte, xline_byte)
    else:
        raise ValueError(f"unsupported volume format: {path.name}")

    amplitude = np.nan_to_num(amplitude, nan=0.0, posinf=0.0, neginf=0.0)
    live = np.any(amplitude != 0, axis=-1)
    return amplitude, live


def _read_segy(path: Path, iline_byte: int, xline_byte: int) -> np.ndarray:
    try:
        import segyio
    except ImportError as exc:
        raise ImportError(
            "reading SEG-Y needs segyio; install with `pip install fc-ddpm[segy]`"
        ) from exc

    with segyio.open(str(path), "r", iline=iline_byte, xline=xline_byte, strict=False) as f:
        if f.ilines is None or f.xlines is None:
            raise ValueError(
                f"could not infer a regular geometry for {path.name} with inline byte "
                f"{iline_byte} and crossline byte {xline_byte}; check the header positions"
            )
        return segyio.tools.cube(f).astype(np.float32)
