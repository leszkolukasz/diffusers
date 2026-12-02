#!/usr/bin/env bash
#
# Generate AYS schedules and pattern samples for one PatternDataset.
#
# Usage:
#   scripts/sweep_pattern.sh DATASET MODEL_PATH [OUTPUT_DIR] [PATTERN_PATH]
#
# Example:
#   scripts/sweep_pattern.sh \
#     pattern_gaussian_8x4 \
#     models_final/exp7/exp7_x0_norm_x_predictor_edm_point_pattern_gaussian_8x4.pth \
#     generated/exp7/gauss_8x4
#
# Optional environment:
#   STEPS="5 8 10 15"   AYS output steps
#   BASE_STEPS=40       schedule used as the AYS starting checkpoint
#   N_SAMPLES=100000
#   BATCH_SIZE=10000
#   FORCE=1             overwrite existing AYS schedules/samples/plots

set -euo pipefail

DATASET=${1:?Usage: $0 DATASET MODEL_PATH [OUTPUT_DIR] [PATTERN_PATH]}
MODEL_PATH=${2:?Usage: $0 DATASET MODEL_PATH [OUTPUT_DIR] [PATTERN_PATH]}
OUTPUT_DIR=${3:-generated/exp7/$(basename "${DATASET#pattern_}")}
PATTERN_PATH=${4:-}

STEPS=${STEPS:-"5 8 10 15"}
BASE_STEPS=${BASE_STEPS:-40}
N_SAMPLES=${N_SAMPLES:-100000}
BATCH_SIZE=${BATCH_SIZE:-10000}
FORCE=${FORCE:-0}

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Model not found: $MODEL_PATH" >&2
    exit 1
fi

if [[ -z "$PATTERN_PATH" ]]; then
    PATTERN_PATH=$(uv run python - "$DATASET" <<'PY'
import sys
from src.config import DatasetType
from src.config.presets import DATASET_CONFIGS

dataset = DatasetType(sys.argv[1])
kwargs = DATASET_CONFIGS[dataset].kwargs or {}
print(kwargs["pattern_path"])
PY
)
fi

if [[ ! -f "$PATTERN_PATH" ]]; then
    echo "Pattern image not found: $PATTERN_PATH" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

run_ays() {
    local n_steps=$1
    local output=$2
    local checkpoint=${3:-}

    if [[ -f "$output" && "$FORCE" != "1" ]]; then
        echo "Skipping existing AYS schedule: $output"
        return
    fi

    local args=(
        main.py ays tune
        --n-steps "$n_steps"
        --model-path "$MODEL_PATH"
        --dataset "$DATASET"
        --initial-schedule edm
        --max-iter 100
        --max-finetune-iter 16
        --its-grid-size 4000
        --n-mc-iter 1024
        --n-candidates 11
        --candidate-spacing log
        --prefix exp7
        --output "$output"
    )
    if [[ -n "$checkpoint" ]]; then
        args+=(--checkpoint-path "$checkpoint")
    fi

    echo "AYS: n_steps=$n_steps -> $output"
    uv run "${args[@]}"
}

run_generate() {
    local schedule=$1
    local n_steps=$2
    local short_name=$schedule
    if [[ "$schedule" == "logsnr_linear" ]]; then
        short_name=logsnr
    elif [[ "$schedule" == "custom" ]]; then
        short_name=ays
    fi
    local destination="$OUTPUT_DIR/steps_${n_steps}_${short_name}_ddim.pth"
    local args=(
        main.py generate
        --model-path "$MODEL_PATH"
        --sampling-schedule "$schedule"
        --equation score_sde
        --solver stochastic_ddim
        --n-samples "$N_SAMPLES"
        --n-steps "$n_steps"
        --batch-size "$BATCH_SIZE"
        --output "$OUTPUT_DIR"
    )

    if [[ "$schedule" == "custom" ]]; then
        args+=(--sampling-timesteps-path "$OUTPUT_DIR/ays_${n_steps}.pth")
    fi

    if [[ -f "$destination" && "$FORCE" != "1" ]]; then
        echo "Skipping existing samples: $destination"
        return
    fi

    echo "Generate: schedule=$schedule, n_steps=$n_steps"
    uv run "${args[@]}"
    mv "$OUTPUT_DIR/samples_${DATASET}.pth" "$destination"
}

run_plot() {
    local sample=$1
    local output=$2

    if [[ -f "$output" && "$FORCE" != "1" ]]; then
        echo "Skipping existing plot: $output"
        return
    fi

    echo "Plot: $sample -> $output"
    uv run main.py pattern "$sample" \
        --pattern-path "$PATTERN_PATH" \
        --bins 256 \
        --output "$output"
}

echo "Dataset:      $DATASET"
echo "Model:        $MODEL_PATH"
echo "Pattern:      $PATTERN_PATH"
echo "Output:       $OUTPUT_DIR"
echo "Steps:        $STEPS"
echo "Base steps:   $BASE_STEPS"

run_ays "$BASE_STEPS" "$OUTPUT_DIR/ays_${BASE_STEPS}.pth"

for n_steps in $STEPS; do
    run_ays "$n_steps" "$OUTPUT_DIR/ays_${n_steps}.pth" "$OUTPUT_DIR/ays_${BASE_STEPS}.pth"

    run_generate edm "$n_steps"
    run_generate logsnr_linear "$n_steps"
    run_generate custom "$n_steps"

    for schedule in edm logsnr_linear custom; do
        case "$schedule" in
            logsnr_linear) short_name=logsnr ;;
            custom) short_name=ays ;;
            *) short_name=$schedule ;;
        esac
        run_plot \
            "$OUTPUT_DIR/steps_${n_steps}_${short_name}_ddim.pth" \
            "$OUTPUT_DIR/steps_${n_steps}_${short_name}.png"
    done
done

echo "Done: $OUTPUT_DIR"
