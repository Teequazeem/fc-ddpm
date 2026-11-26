"""Lightweight U-Net fault detector used to test the augmentation.

The detector is written against Keras 3. Keras fixes its backend at import
time; because this package already depends on PyTorch, the torch backend is
selected unless ``KERAS_BACKEND`` is set. The experiments in the paper were
run on the TensorFlow backend (``KERAS_BACKEND=tensorflow``).
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

try:
    import keras
    from keras import layers
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "the downstream experiment needs Keras 3; install with `pip install fc-ddpm[downstream]`"
    ) from exc

import numpy as np

from ..evaluation.metrics import dice
from ..utils import as_stack


def build_detector(dropout: float = 0.25) -> keras.Model:
    """Three-level U-Net (16-32-64, bottleneck 128) with a sigmoid output."""

    def conv_pair(x, filters):
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        return layers.Conv2D(filters, 3, activation="relu", padding="same")(x)

    inputs = keras.Input((None, None, 1))
    skips, x = [], inputs
    for filters in (16, 32, 64):
        x = layers.Dropout(dropout)(conv_pair(x, filters))
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(conv_pair(x, 128))
    for filters, skip in zip((64, 32, 16), reversed(skips)):
        x = layers.Concatenate()([layers.UpSampling2D(2)(x), skip])
        x = conv_pair(x, filters)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs)


def standardize(images: np.ndarray) -> np.ndarray:
    """Per-image z-score; returns (N, H, W, 1) float32."""
    images = as_stack(images).astype(np.float32)
    mean = images.mean(axis=(1, 2), keepdims=True)
    std = np.maximum(images.std(axis=(1, 2), keepdims=True), 1e-8)
    return ((images - mean) / std)[..., None]


def crop_to_multiple(stack: np.ndarray, multiple: int = 16) -> np.ndarray:
    """Trim the two image axes of an (N, H, W, ...) array to a multiple of ``multiple``."""
    h = stack.shape[1] // multiple * multiple
    w = stack.shape[2] // multiple * multiple
    return stack[:, :h, :w]


def fit_detector(
    x: np.ndarray,
    y: np.ndarray,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    epochs: int = 25,
    batch_size: int = 16,
    dropout: float = 0.25,
    seed: int = 0,
    verbose: int = 0,
):
    """Train a detector with Adam and binary cross-entropy.

    ``x`` is the output of :func:`standardize`; ``y`` holds {0, 1} masks of
    shape (N, H, W, 1). Returns the model and the Keras history dictionary.
    """
    keras.utils.set_random_seed(seed)
    model = build_detector(dropout)
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    history = model.fit(
        x, y, validation_data=validation, epochs=epochs, batch_size=batch_size, verbose=verbose
    )
    return model, {k: [float(v) for v in vals] for k, vals in history.history.items()}


def predict(model: keras.Model, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Fault probability for a stack of raw images; returns (N, H, W)."""
    x = crop_to_multiple(standardize(images))
    return model.predict(x, batch_size=batch_size, verbose=0)[..., 0]


def fault_adherence(model: keras.Model, images: np.ndarray, masks: np.ndarray) -> float:
    """Dice between detected and imposed faults, at the best common threshold.

    The detector is applied to each image and the mean Dice against the
    conditioning masks is evaluated on a grid of probability thresholds;
    the maximum over the grid is returned.
    """
    probability = predict(model, images)
    masks = crop_to_multiple(as_stack(masks))
    thresholds = np.linspace(0.05, 0.7, 14)
    return max(
        float(np.mean([dice(p, m, t) for p, m in zip(probability, masks)])) for t in thresholds
    )
