#!/usr/bin/env bash
# Regenerate the results of the paper from the archived data.
#
#   scripts/reproduce.sh            start from the archived checkpoints
#   TRAIN=1 scripts/reproduce.sh    also retrain U-DDPM and FC-DDPM (about 2.5 h on an A100)
#   STYLIZE=1 scripts/reproduce.sh  also redo the style transfer of the 2,000 synthetic images
#
# Expects the Zenodo archive unpacked in data/ (see data/README.md).
set -euo pipefail

data=${DATA:-data}
out=${OUT:-results}
uddpm=$data/checkpoints/uddpm.pt
fcddpm_ckpt=$data/checkpoints/fcddpm.pt

if [[ "${STYLIZE:-0}" == 1 ]]; then
  fcddpm stylize --config configs/nst.yaml --synthetic "$data/faultseg_slices.npz" \
    --field "$data/field_patches.npy" --out "$data/stylized_pairs.npz"
fi

if [[ "${TRAIN:-0}" == 1 ]]; then
  fcddpm train-uddpm --config configs/uddpm.yaml --field "$data/field_patches.npy" --out runs/uddpm
  uddpm=runs/uddpm/uddpm.pt
  fcddpm train-fcddpm --config configs/fcddpm.yaml --pairs "$data/stylized_pairs.npz" \
    --field "$data/field_patches.npy" --pretrained "$uddpm" --out runs/fcddpm
  fcddpm_ckpt=runs/fcddpm/fcddpm.pt
  fcddpm generate --config configs/fcddpm.yaml --checkpoint "$fcddpm_ckpt" \
    --masks "$data/stylized_pairs.npz" --n 20000 --out "$data/fc_generated.npz"
fi

# Figures 6 and 7: unconditional samples.
fcddpm sample --config configs/uddpm.yaml --checkpoint "$uddpm" --n 8 --out "$out/uddpm_samples.npy"

# Figure 10: several realizations of one fault mask.
fcddpm generate --config configs/fcddpm.yaml --checkpoint "$fcddpm_ckpt" \
  --masks "$data/stylized_pairs.npz" --n 4 --mask-index 0 --out "$out/one_to_many.npz"

# Table 5, Figures 14-16: downstream fault detection.
fcddpm downstream --config configs/downstream.yaml --synthetic "$data/faultseg_slices.npz" \
  --generated "$data/fc_generated.npz" --field-sections "$data/f3_eval.npz" \
  --extra kerry="$data/kerry_eval.npz" --extra-time-limit 400 --out "$out/downstream"

# Tables 3 and 4: generation quality and style-transfer assessment.
fcddpm evaluate --config configs/fcddpm.yaml --field "$data/field_patches.npy" \
  --stylized "$data/stylized_pairs.npz" --generated "$data/fc_generated.npz" \
  --detector "$out/downstream/detector_baseline.keras" --out "$out/tables.json"

# Figure 9: guidance-scale sensitivity.
fcddpm sweep-guidance --config configs/fcddpm.yaml --checkpoint "$fcddpm_ckpt" \
  --masks "$data/stylized_pairs.npz" --field "$data/field_patches.npy" \
  --detector "$out/downstream/detector_baseline.keras" --out "$out/guidance.json"

# Figure 12: style-weight sensitivity (60 images, 100 outer iterations).
fcddpm sweep-style --config configs/nst.yaml --set nst.outer_iterations=100 \
  --synthetic "$data/faultseg_slices.npz" --field "$data/field_patches.npy" \
  --out "$out/style_weight.json"

fcddpm figures --config configs/fcddpm.yaml --out figures \
  --field "$data/field_patches.npy" --stylized "$data/stylized_pairs.npz" \
  --uddpm-samples "$out/uddpm_samples.npy" --generated "$data/fc_generated.npz" \
  --one-to-many "$out/one_to_many.npz" --guidance "$out/guidance.json" \
  --style-weight "$out/style_weight.json" --downstream "$out/downstream" \
  --field-sections "$data/f3_eval.npz" --extra kerry="$data/kerry_eval.npz"
