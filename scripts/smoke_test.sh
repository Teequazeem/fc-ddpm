#!/usr/bin/env bash
# End-to-end run of every stage on toy data (CPU, a few minutes).
# Usage: scripts/smoke_test.sh [work_dir]
set -euo pipefail

work=${1:-runs/smoke}
cfg=configs/smoke.yaml
data=$work/data

fcddpm toy-data --out "$data" --size 64

fcddpm prepare-field --config $cfg --surveys "$data/surveys.yaml" --out "$data/field_patches.npz"
fcddpm train-uddpm   --config $cfg --field "$data/field_patches.npz" --out "$work/uddpm"
fcddpm sample        --config $cfg --checkpoint "$work/uddpm/uddpm.pt" --n 4 --out "$work/results/uddpm_samples.npy"

fcddpm stylize       --config $cfg --synthetic "$data/synthetic_pairs.npz" \
                     --field "$data/field_patches.npz" --out "$data/stylized_pairs.npz"
fcddpm train-fcddpm  --config $cfg --pairs "$data/stylized_pairs.npz" \
                     --field "$data/field_patches.npz" --pretrained "$work/uddpm/uddpm.pt" --out "$work/fcddpm"

fcddpm generate      --config $cfg --checkpoint "$work/fcddpm/fcddpm.pt" \
                     --masks "$data/stylized_pairs.npz" --n 32 --batch-size 16 --out "$data/fc_generated.npz"
fcddpm generate      --config $cfg --checkpoint "$work/fcddpm/fcddpm.pt" \
                     --masks "$data/stylized_pairs.npz" --n 4 --mask-index 0 --out "$work/results/one_to_many.npz"

fcddpm downstream    --config $cfg --synthetic "$data/synthetic_pairs.npz" \
                     --generated "$data/fc_generated.npz" \
                     --field-sections "$data/labelled_sections.npz" --out "$work/results/downstream"

fcddpm evaluate      --config $cfg --field "$data/field_patches.npz" --stylized "$data/stylized_pairs.npz" \
                     --generated "$data/fc_generated.npz" \
                     --detector "$work/results/downstream/detector_baseline.keras" \
                     --out "$work/results/tables.json"
fcddpm sweep-guidance --config $cfg --checkpoint "$work/fcddpm/fcddpm.pt" \
                     --masks "$data/stylized_pairs.npz" --field "$data/field_patches.npz" \
                     --detector "$work/results/downstream/detector_baseline.keras" \
                     --scales 1 3 --n-eval 8 --out "$work/results/guidance.json"
fcddpm sweep-style   --config $cfg --synthetic "$data/synthetic_pairs.npz" \
                     --field "$data/field_patches.npz" --weights 1e6 1e7 --n-eval 4 \
                     --out "$work/results/style_weight.json"

fcddpm figures       --config $cfg --out "$work/figures" \
                     --field "$data/field_patches.npz" --stylized "$data/stylized_pairs.npz" \
                     --uddpm-samples "$work/results/uddpm_samples.npy" \
                     --generated "$data/fc_generated.npz" --one-to-many "$work/results/one_to_many.npz" \
                     --guidance "$work/results/guidance.json" --style-weight "$work/results/style_weight.json" \
                     --downstream "$work/results/downstream" --field-sections "$data/labelled_sections.npz"

echo "smoke test finished: $work"
