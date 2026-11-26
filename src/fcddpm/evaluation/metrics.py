"""Image-domain metrics used in the paper's tables."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.stats import kurtosis, wasserstein_distance
from skimage.metrics import structural_similarity

from ..utils import as_2d, as_stack
from .spectral import quantile_normalize


def _minmax(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    return (image - image.min()) / (np.ptp(image) + 1e-8)


def ssim_decomposition(reference: np.ndarray, test: np.ndarray, sigma: float = 4.0):
    """SSIM of the low-pass and high-pass parts of two images.

    A Gaussian of width ``sigma`` splits each image into large-scale
    structure and fine texture; the two bands are compared separately.
    Returns ``(ssim_low, ssim_high)``.
    """
    ref, tst = _minmax(as_2d(reference)), _minmax(as_2d(test))
    ref_low, tst_low = gaussian_filter(ref, sigma), gaussian_filter(tst, sigma)
    low = structural_similarity(_minmax(ref_low), _minmax(tst_low), data_range=1.0)
    high = structural_similarity(_minmax(ref - ref_low), _minmax(tst - tst_low), data_range=1.0)
    return float(low), float(high)


def amplitude_statistics(images: np.ndarray, field: np.ndarray, n: int = 256) -> dict[str, float]:
    """Amplitude-distribution agreement between a set of images and field data."""
    a = np.concatenate([quantile_normalize(x).ravel() for x in as_stack(images)[:n]])
    f = np.concatenate([quantile_normalize(x).ravel() for x in as_stack(field)[:n]])
    return {
        "wasserstein_to_field": float(wasserstein_distance(f, a)),
        "excess_kurtosis": float(kurtosis(a)),
        "field_excess_kurtosis": float(kurtosis(f)),
        "std": float(a.std()),
        "field_std": float(f.std()),
    }


def dice(probability: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> float:
    p = (probability >= threshold).astype(np.float32)
    g = (mask > 0.5).astype(np.float32)
    return float((2 * (p * g).sum() + 1e-6) / (p.sum() + g.sum() + 1e-6))


def segmentation_scores(probability: np.ndarray, mask: np.ndarray, threshold: float):
    """Pixel-wise IoU, Dice, precision and recall pooled over all images."""
    p = (np.asarray(probability) >= threshold).ravel()
    g = (np.asarray(mask) > 0.5).ravel()
    tp = float(np.count_nonzero(p & g))
    fp = float(np.count_nonzero(p & ~g))
    fn = float(np.count_nonzero(~p & g))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return {
        "iou": tp / (tp + fp + fn + 1e-8),
        "dice": 2 * precision * recall / (precision + recall + 1e-8),
        "precision": precision,
        "recall": recall,
    }


def texture_energy(image: np.ndarray, sigma: float = 3.0, window: int = 9) -> np.ndarray:
    """Local RMS amplitude of the high-pass part of an image."""
    image = as_2d(image).astype(np.float32)
    high = image - gaussian_filter(image, sigma)
    return np.sqrt(uniform_filter(high**2, window))


def zscore(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    return (image - image.mean()) / max(float(image.std()), 1e-8)
