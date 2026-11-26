"""Command-line interface: ``fcddpm <stage> [options]``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .config import load_config


def _keyed_paths(items: list[str] | None) -> dict[str, Path]:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"expected NAME=PATH, got '{item}'")
        name, path = item.split("=", 1)
        out[name] = Path(path)
    return out


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="YAML configuration file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set optim.iterations=1000 (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fcddpm",
        description="Fault-conditioned seismic image generation (U-DDPM / FC-DDPM).",
    )
    parser.add_argument("--version", action="version", version=f"fc-ddpm {__version__}")
    sub = parser.add_subparsers(dest="stage", required=True, metavar="STAGE")

    def stage(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        _add_common(p)
        return p

    p = sub.add_parser("toy-data", help="write small synthetic inputs for a quick end-to-end run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--pairs", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)

    p = stage("prepare-field", "scale field surveys and cut training patches")
    p.add_argument("--surveys", type=Path, required=True, help="YAML list of survey volumes")
    p.add_argument("--out", type=Path, required=True)

    p = stage("train-uddpm", "stage 1: unconditional pretraining on field patches")
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="run directory")
    p.add_argument("--resume", type=Path)

    p = stage("stylize", "neural style transfer of the synthetic set")
    p.add_argument("--synthetic", type=Path, required=True)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--style-index",
        type=int,
        nargs="+",
        default=[0],
        help="field patches used as style reference",
    )
    p.add_argument("--limit", type=int, help="stylize only the first N images")

    p = stage("train-fcddpm", "stage 2: fault-conditioned fine-tuning")
    p.add_argument("--pairs", type=Path, required=True, help="stylized seismic/fault pairs")
    p.add_argument("--pretrained", type=Path, help="U-DDPM checkpoint")
    p.add_argument("--field", type=Path, help="field patches for the field-texture term")
    p.add_argument("--out", type=Path, required=True, help="run directory")
    p.add_argument("--resume", type=Path)

    p = stage("sample", "draw unconditional samples from U-DDPM")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)

    p = stage("generate", "generate labelled patches with FC-DDPM")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="archive holding fault masks")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--mask-index", type=int, nargs="+", help="use these masks instead of random draws"
    )
    p.add_argument("--out", type=Path, required=True)

    p = stage("downstream", "train baseline and augmented fault detectors")
    p.add_argument("--synthetic", type=Path, required=True)
    p.add_argument("--generated", type=Path, required=True)
    p.add_argument("--field-sections", type=Path, help="labelled field sections")
    p.add_argument(
        "--extra",
        action="append",
        metavar="NAME=PATH",
        help="unlabelled sections of another survey (repeatable)",
    )
    p.add_argument("--extra-time-limit", type=int)
    p.add_argument("--n-labeled", type=int, help="use only N labelled synthetic patches")
    p.add_argument("--out", type=Path, required=True)

    p = stage("evaluate", "style-transfer and generation-quality tables")
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--stylized", type=Path, required=True)
    p.add_argument("--generated", type=Path)
    p.add_argument("--detector", type=Path, help="baseline detector for fault adherence")
    p.add_argument("--n-generated", type=int, default=256)
    p.add_argument("--out", type=Path, required=True)

    p = stage("sweep-guidance", "sensitivity to the guidance scale")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--detector", type=Path)
    p.add_argument("--scales", type=float, nargs="+", default=[1, 2, 3, 5, 7])
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)

    p = stage("sweep-style", "sensitivity to the style weight")
    p.add_argument("--synthetic", type=Path, required=True)
    p.add_argument("--field", type=Path, required=True)
    p.add_argument("--weights", type=float, nargs="+", default=[1e6, 1e7, 5e7])
    p.add_argument("--style-index", type=int, nargs="+", default=[0])
    p.add_argument("--n-eval", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)

    p = stage("figures", "draw the paper figures from stage outputs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--field", type=Path)
    p.add_argument("--stylized", type=Path)
    p.add_argument("--uddpm-samples", type=Path)
    p.add_argument("--generated", type=Path)
    p.add_argument("--one-to-many", type=Path)
    p.add_argument("--guidance", type=Path)
    p.add_argument("--style-weight", type=Path)
    p.add_argument("--downstream", type=Path, help="output directory of the downstream stage")
    p.add_argument("--field-sections", type=Path)
    p.add_argument("--extra", action="append", metavar="NAME=PATH")
    p.add_argument(
        "--field-layout",
        choices=["trace_time", "time_trace"],
        default="trace_time",
        help="axis order of the field patches (affects display only)",
    )
    p.add_argument("--format", default="png", choices=["png", "pdf"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.stage == "toy-data":
        from .data.toy import write_toy_inputs

        print(write_toy_inputs(args.out, args.size, args.pairs, args.seed))
        return 0

    cfg = load_config(args.config, args.overrides)
    # Heavy imports are deferred so that `fcddpm --help` stays fast.
    from . import pipelines

    if args.stage == "prepare-field":
        pipelines.prepare_field(cfg, args.surveys, args.out)
    elif args.stage == "train-uddpm":
        from .data.datasets import load_field_patches
        from .training import train_unconditional

        train_unconditional(cfg, load_field_patches(args.field), args.out, args.resume)
    elif args.stage == "stylize":
        pipelines.stylize(cfg, args.synthetic, args.field, args.out, args.style_index, args.limit)
    elif args.stage == "train-fcddpm":
        from .data.datasets import load_fault_pairs, load_field_patches
        from .training import train_conditional

        pairs = load_fault_pairs(args.pairs)
        field = load_field_patches(args.field) if args.field else None
        train_conditional(
            cfg, pairs["seismic"], pairs["fault"], args.out, args.pretrained, field, args.resume
        )
    elif args.stage == "sample":
        pipelines.sample_unconditional(cfg, args.checkpoint, args.n, args.out, args.batch_size)
    elif args.stage == "generate":
        pipelines.generate_dataset(
            cfg, args.checkpoint, args.masks, args.n, args.out, args.batch_size, args.mask_index
        )
    elif args.stage == "downstream":
        summary = pipelines.downstream(
            cfg,
            args.synthetic,
            args.generated,
            args.out,
            args.field_sections,
            _keyed_paths(args.extra),
            args.extra_time_limit,
            args.n_labeled,
        )
        for key, value in summary["summary"].items():
            print(f"{key:36s} {value['mean']:.3f} +/- {value['std']:.3f}")
    elif args.stage == "evaluate":
        pipelines.evaluate(
            cfg,
            args.field,
            args.stylized,
            args.generated,
            args.detector,
            args.out,
            args.n_generated,
        )
    elif args.stage == "sweep-guidance":
        pipelines.sweep_guidance(
            cfg,
            args.checkpoint,
            args.masks,
            args.field,
            args.detector,
            args.out,
            args.scales,
            args.n_eval,
        )
    elif args.stage == "sweep-style":
        pipelines.sweep_style_weight(
            cfg, args.synthetic, args.field, args.out, args.weights, args.style_index, args.n_eval
        )
    elif args.stage == "figures":
        from .figures.build import build_figures

        build_figures(
            cfg,
            args.out,
            args.field,
            args.stylized,
            args.uddpm_samples,
            args.generated,
            args.one_to_many,
            args.guidance,
            args.style_weight,
            args.downstream,
            args.field_sections,
            _keyed_paths(args.extra),
            args.field_layout,
            args.format,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
