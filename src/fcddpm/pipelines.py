"""File-level stages behind the command-line interface.

Each function reads its inputs from disk, calls into the library and writes
its outputs, so that a stage can be rerun on its own. Nothing here holds
state between calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from .config import RunConfig
from .data.datasets import load_fault_pairs, load_field_patches
from .data.preprocess import prepare_field_patches
from .evaluation.metrics import amplitude_statistics, ssim_decomposition
from .evaluation.spectral import field_reference, fk_distance
from .generate import generate_conditional, generate_unconditional, prepare_masks
from .utils import ensure_dir, get_logger, resize_stack, resolve_device, write_json

log = get_logger(__name__)


def prepare_field(cfg: RunConfig, surveys_file: Path, out: Path) -> Path:
    """Cut normalised training patches from the surveys listed in a YAML file."""
    with open(surveys_file) as fh:
        surveys = yaml.safe_load(fh)["surveys"]
    patches, source, scales = prepare_field_patches(surveys, cfg.patches, cfg.seed)
    ensure_dir(out.parent)
    np.savez_compressed(
        out,
        patches=patches,
        source=source,
        surveys=np.array([s["name"] for s in surveys]),
        scales=np.array([scales[s["name"]] for s in surveys]),
    )
    counts = {s["name"]: int((source == k).sum()) for k, s in enumerate(surveys)}
    log.info("wrote %d patches to %s %s", len(patches), out, counts)
    return out


def stylize(
    cfg: RunConfig,
    synthetic_file: Path,
    field_file: Path,
    out: Path,
    style_indices: list[int],
    limit: int | None = None,
) -> Path:
    """Apply neural style transfer to the synthetic set and save the pairs."""
    from .nst import stylize_stack

    pairs = load_fault_pairs(synthetic_file)
    field = load_field_patches(field_file)
    content, fault = pairs["seismic"][:limit], pairs["fault"][:limit]
    stylized = stylize_stack(
        content, [field[i] for i in style_indices], cfg.nst, resolve_device(cfg.device)
    )
    ensure_dir(out.parent)
    np.savez_compressed(
        out,
        seismic=stylized,
        fault=prepare_masks(fault, cfg.nst.size),
        original=resize_stack(content, cfg.nst.size),
    )
    log.info("wrote %d stylized pairs to %s", len(stylized), out)
    return out


def sample_unconditional(
    cfg: RunConfig, checkpoint: Path, n: int, out: Path, batch_size: int
) -> Path:
    samples = generate_unconditional(cfg, checkpoint, n, batch_size)
    ensure_dir(out.parent)
    np.save(out, samples)
    log.info("wrote %d unconditional samples to %s", n, out)
    return out


def generate_dataset(
    cfg: RunConfig,
    checkpoint: Path,
    mask_file: Path,
    n: int,
    out: Path,
    batch_size: int,
    indices: list[int] | None = None,
) -> Path:
    """Generate ``n`` labelled patches from masks drawn with replacement.

    With ``indices`` the given masks are used in order instead, repeating the
    list until ``n`` images exist; a single index gives one-to-many sampling.
    """
    masks = load_fault_pairs(mask_file)["fault"]
    if indices:
        picks = np.resize(np.asarray(indices), n)
    else:
        picks = np.random.default_rng(cfg.seed).choice(len(masks), n, replace=True)
    chosen = prepare_masks(masks[picks], cfg.image_size)
    seismic = generate_conditional(cfg, checkpoint, chosen, batch_size)
    ensure_dir(out.parent)
    np.savez_compressed(out, seismic=seismic, fault=chosen, mask_index=picks)
    log.info("wrote %d generated pairs to %s", n, out)
    return out


def evaluate(
    cfg: RunConfig,
    field_file: Path,
    stylized_file: Path,
    generated_file: Path | None,
    detector_file: Path | None,
    out: Path,
    n_generated: int = 256,
) -> dict:
    """Quantitative tables: style-transfer assessment and generation quality."""
    field = load_field_patches(field_file)
    stylized = load_fault_pairs(stylized_file)
    if "original" not in stylized:
        raise KeyError(f"{stylized_file} has no 'original' array with the synthetic content")
    reference = field_reference(field)
    original, styl = stylized["original"], stylized["seismic"]

    ssim = np.array([ssim_decomposition(o, s) for o, s in zip(original, styl)])
    d_syn = float(fk_distance(original, reference).mean())
    d_sty = float(fk_distance(styl, reference).mean())
    report: dict = {
        "style_transfer": {
            "n_pairs": int(len(styl)),
            "ssim_low_pass": {"mean": float(ssim[:, 0].mean()), "std": float(ssim[:, 0].std())},
            "ssim_high_pass": {"mean": float(ssim[:, 1].mean()), "std": float(ssim[:, 1].std())},
            "fk_distance_synthetic": d_syn,
            "fk_distance_stylized": d_sty,
            "fk_reduction_percent": 100 * (d_syn - d_sty) / d_syn,
        }
    }

    if generated_file is not None:
        generated = load_fault_pairs(generated_file)
        gen, masks = generated["seismic"][:n_generated], generated["fault"][:n_generated]
        quality = {
            "n_generated": int(len(gen)),
            "fk_distance_synthetic": d_syn,
            "fk_distance_generated": float(fk_distance(gen, reference, n=None).mean()),
            **amplitude_statistics(gen, field),
        }
        if detector_file is not None:
            from .downstream.detector import fault_adherence, keras

            detector = keras.saving.load_model(detector_file)
            quality["fault_adherence_dice"] = fault_adherence(detector, gen, masks)
            with np.load(generated_file) as archive:
                if "mask_index" in archive:
                    idx = archive["mask_index"][:n_generated]
                    ref = resize_stack(styl[idx], gen.shape[-1])
                    quality["training_data_dice"] = fault_adherence(detector, ref, masks)
        report["generation_quality"] = quality

    write_json(report, out)
    log.info("wrote %s", out)
    return report


def sweep_guidance(
    cfg: RunConfig,
    checkpoint: Path,
    mask_file: Path,
    field_file: Path,
    detector_file: Path | None,
    out: Path,
    scales: list[float],
    n_eval: int = 64,
) -> dict:
    """Fault adherence and F-K distance as functions of the guidance scale."""
    masks = load_fault_pairs(mask_file)["fault"]
    picks = np.random.default_rng(cfg.seed).choice(len(masks), n_eval, replace=False)
    chosen = prepare_masks(masks[picks], cfg.image_size)
    reference = field_reference(load_field_patches(field_file))

    detector = None
    if detector_file is not None:
        from .downstream.detector import fault_adherence, keras

        detector = keras.saving.load_model(detector_file)

    rows = []
    for s in scales:
        gen = generate_conditional(
            cfg, checkpoint, chosen, n_eval, guidance_scale=s, progress=False
        )
        row = {"scale": float(s), "fk_distance": float(fk_distance(gen, reference, n=None).mean())}
        if detector is not None:
            row["fault_adherence_dice"] = fault_adherence(detector, gen, chosen)
        log.info("guidance sweep: %s", row)
        rows.append(row)
    result = {"n_eval": n_eval, "rows": rows}
    write_json(result, out)
    return result


def sweep_style_weight(
    cfg: RunConfig,
    synthetic_file: Path,
    field_file: Path,
    out: Path,
    weights: list[float],
    style_indices: list[int],
    n_eval: int = 60,
) -> dict:
    """Structure preservation and F-K distance as functions of the style weight."""
    from .nst import StyleTransfer

    content = load_fault_pairs(synthetic_file)["seismic"][:n_eval]
    field = load_field_patches(field_file)
    reference = field_reference(field)
    transfer = StyleTransfer(cfg.nst, resolve_device(cfg.device))
    transfer.set_style([field[i] for i in style_indices])
    content_resized = resize_stack(content, cfg.nst.size)

    rows = []
    for weight in weights:
        styl = np.stack([transfer(c, style_weight=weight) for c in content])
        low = [ssim_decomposition(c, s)[0] for c, s in zip(content_resized, styl)]
        row = {
            "style_weight": float(weight),
            "ssim_low_pass": float(np.mean(low)),
            "fk_distance": float(fk_distance(styl, reference, n=None).mean()),
        }
        log.info("style-weight sweep: %s", row)
        rows.append(row)
    result = {
        "n_eval": int(len(content)),
        "outer_iterations": cfg.nst.outer_iterations,
        "rows": rows,
    }
    write_json(result, out)
    return result


def downstream(
    cfg: RunConfig,
    synthetic_file: Path,
    generated_file: Path,
    out_dir: Path,
    field_file: Path | None = None,
    extra: dict[str, Path] | None = None,
    extra_time_limit: int | None = None,
    n_labeled: int | None = None,
) -> dict:
    """Train and score the baseline and augmented fault detectors.

    ``extra`` maps a tag to an archive of unlabelled sections (for example
    another survey) on which both detectors are applied for a qualitative
    comparison; ``extra_time_limit`` keeps only their first time samples.
    """
    from .downstream.experiment import run_comparison

    def sections(path: Path) -> dict[str, np.ndarray]:
        with np.load(path) as archive:
            return {key: archive[key] for key in ("seismic", "fault") if key in archive}

    return run_comparison(
        load_fault_pairs(synthetic_file),
        load_fault_pairs(generated_file),
        cfg.detector,
        out_dir,
        field=sections(field_file) if field_file else None,
        extra_sections={
            tag: sections(p)["seismic"][:, :extra_time_limit] for tag, p in (extra or {}).items()
        },
        n_labeled=n_labeled,
    )


def read_json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)
