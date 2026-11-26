"""Frequency-wavenumber (F-K) diagnostics.

The F-K distance of an image to field data is the mean squared difference
between its log-amplitude spectrum and the mean log-amplitude spectrum of a
set of field patches. All images are brought to a common grid and a common
amplitude scale first, so the measure reflects spectral shape rather than
gain.
"""

from __future__ import annotations

import numpy as np

from ..utils import as_2d, as_stack, resize_stack


def quantile_normalize(image: np.ndarray, q: float = 0.99) -> np.ndarray:
    """Divide by the q-quantile of absolute amplitude and clip to [-1, 1]."""
    image = np.asarray(image, dtype=np.float32)
    scale = max(float(np.quantile(np.abs(image), q)), 1e-6)
    return np.clip(image / scale, -1.0, 1.0)


def fk_amplitude(image: np.ndarray, dt: float = 1.0, dx: float = 1.0):
    """Centred 2-D amplitude spectrum of an image.

    Returns ``(k0, k1, amplitude)`` where ``k0`` and ``k1`` are the frequency
    axes associated with the first and second image axis.
    """
    image = as_2d(image)
    amplitude = np.abs(np.fft.fftshift(np.fft.fft2(image)))
    k0 = np.fft.fftshift(np.fft.fftfreq(image.shape[0], d=dt))
    k1 = np.fft.fftshift(np.fft.fftfreq(image.shape[1], d=dx))
    return k0, k1, amplitude


def _log_spectra(stack: np.ndarray, size: int, normalize: bool) -> np.ndarray:
    stack = as_stack(stack)
    if normalize:
        stack = np.stack([quantile_normalize(img) for img in stack])
    stack = resize_stack(stack, size)
    amplitude = np.abs(np.fft.fftshift(np.fft.fft2(stack), axes=(-2, -1)))
    return np.log1p(amplitude)


def field_reference(
    field_patches: np.ndarray, n: int = 256, size: int = 128, normalize: bool = True
) -> np.ndarray:
    """Mean log-amplitude F-K spectrum of the first ``n`` field patches."""
    return _log_spectra(field_patches[:n], size, normalize).mean(axis=0)


def fk_distance(
    images: np.ndarray, reference: np.ndarray, n: int | None = 400, normalize: bool = True
) -> np.ndarray:
    """Per-image F-K distance to a field reference spectrum."""
    images = as_stack(images)
    if n is not None:
        images = images[:n]
    spectra = _log_spectra(images, reference.shape[-1], normalize)
    return ((spectra - reference) ** 2).mean(axis=(1, 2))
