"""Baseline-versus-augmented fault-detection comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import DetectorConfig
from ..evaluation.metrics import segmentation_scores
from ..utils import as_stack, ensure_dir, get_logger, write_json
from .detector import crop_to_multiple, fit_detector, predict, standardize

log = get_logger(__name__)


def _split(n: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    train, val = train_test_split(
        np.arange(n), test_size=val_fraction, random_state=seed, shuffle=True
    )
    return train, val


def _field_scores(probability: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score

    scores = segmentation_scores(probability, labels, threshold)
    scores["pr_auc"] = float(average_precision_score((labels > 0.5).ravel(), probability.ravel()))
    return scores


def run_comparison(
    synthetic: dict[str, np.ndarray],
    generated: dict[str, np.ndarray],
    cfg: DetectorConfig,
    out_dir: str | Path,
    field: dict[str, np.ndarray] | None = None,
    extra_sections: dict[str, np.ndarray] | None = None,
    n_labeled: int | None = None,
) -> dict:
    """Train a baseline and an augmented detector and score both.

    Protocol
    --------
    The labelled synthetic set is split once into training and validation
    parts. The baseline is trained on the synthetic training part; the
    augmented model on the same part plus all generated pairs. Both are
    validated on the same synthetic hold-out, which contains no generated
    data. If labelled field sections are given, both models are scored on
    them at ``cfg.threshold`` and with the threshold-free PR-AUC.

    ``n_labeled`` restricts the synthetic training part to a random subset,
    for the low-label regime. Every seed in ``cfg.seeds`` gives one pair of
    models; metrics are reported per seed and as mean and standard deviation.
    The models and predictions of the first seed are written to ``out_dir``.
    """
    out_dir = ensure_dir(out_dir)
    x_syn, y_syn = standardize(synthetic["seismic"]), as_stack(synthetic["fault"])[..., None]
    x_gen, y_gen = standardize(generated["seismic"]), as_stack(generated["fault"])[..., None]
    if x_syn.shape[1:3] != x_gen.shape[1:3]:
        raise ValueError(
            f"synthetic patches are {x_syn.shape[1:3]} but generated patches are {x_gen.shape[1:3]}"
        )

    train_idx, val_idx = _split(len(x_syn), cfg.val_fraction, cfg.split_seed)
    validation = (x_syn[val_idx], y_syn[val_idx])
    field_labels = None
    if field is not None and "fault" in field:
        field_labels = crop_to_multiple(as_stack(field["fault"]))

    runs = []
    for k, seed in enumerate(cfg.seeds):
        subset = train_idx
        if n_labeled is not None and n_labeled < len(train_idx):
            subset = np.random.default_rng(1000 + seed).choice(train_idx, n_labeled, replace=False)
        training_sets = {
            "baseline": (x_syn[subset], y_syn[subset]),
            "augmented": (
                np.concatenate([x_syn[subset], x_gen]),
                np.concatenate([y_syn[subset], y_gen]),
            ),
        }
        run = {"seed": int(seed), "n_labeled": int(len(subset)), "n_generated": int(len(x_gen))}
        for name, (x, y) in training_sets.items():
            log.info("seed %d: training %s detector on %d patches", seed, name, len(x))
            model, history = fit_detector(
                x, y, validation, cfg.epochs, cfg.batch_size, cfg.dropout, seed
            )
            val_prob = model.predict(validation[0], verbose=0)[..., 0]
            entry = {
                "history": history,
                "validation": segmentation_scores(val_prob, validation[1][..., 0], 0.5),
            }
            if field is not None:
                prob = predict(model, field["seismic"])
                if field_labels is not None:
                    entry["field"] = _field_scores(prob, field_labels, cfg.threshold)
                if k == 0:
                    np.save(out_dir / f"field_probability_{name}.npy", prob.astype(np.float16))
            if k == 0:
                model.save(out_dir / f"detector_{name}.keras")
                for tag, sections in (extra_sections or {}).items():
                    np.save(
                        out_dir / f"{tag}_probability_{name}.npy",
                        predict(model, sections).astype(np.float16),
                    )
            run[name] = entry
        runs.append(run)

    summary = {"config": vars(cfg) | {"seeds": list(cfg.seeds)}, "runs": runs, "summary": {}}
    for name in ("baseline", "augmented"):
        for part in ("validation", "field"):
            if part not in runs[0][name]:
                continue
            for metric in runs[0][name][part]:
                values = [r[name][part][metric] for r in runs]
                summary["summary"][f"{name}/{part}/{metric}"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                }
    write_json(summary, out_dir / "downstream_metrics.json")
    return summary
