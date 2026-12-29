#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

# Use the training environment by default; override with PYTHON when needed.
PYTHON=${PYTHON:-/home/weihao/miniconda3/envs/paw310/bin/python}
CONFIG=${CONFIG:-$ROOT_DIR/diagnostics/observation_interference/config_all_checkpoints_seed0.yaml}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/outputs/observation_interference/all_checkpoints_seed0_native}
DEFAULT_OUTPUT_DIR=$ROOT_DIR/outputs/observation_interference/all_checkpoints_seed0_native
GPUS=${GPUS:-4,5}
STAGE=all
RESUME=()
EXTRA_ARGS=()
DRY_RUN=0
SKIP_COLLECT=0

MODELS=initial,grpo60,grpo140,grpo160,grpo180,grpo200,obs60,obs80,obs100,obs120,obs140,obs160,obs180,obs200

usage() {
    cat <<'EOF'
Run the one-seed cross-dataset gradient cosine experiment.

Usage:
  run_all_checkpoint_gradient_cosine.sh [options]

Options:
  --gpus GPU0,GPU1    Physical GPUs or UUIDs (default: 4,5)
  --resume            Resume completed collection/gradient units
  --stage STAGE       all, preflight, collect, gradients, or report (default: all)
  --config PATH       Experiment YAML configuration
  --output-dir PATH   Output directory
  --dry-run           Print the resolved plan without starting Ray/GPU work
  -h, --help          Show this help

Environment overrides:
  PYTHON, CONFIG, OUTPUT_DIR, GPUS
EOF
}

while (($#)); do
    case "$1" in
        --gpus)
            [[ $# -ge 2 ]] || { echo "--gpus requires a value" >&2; exit 2; }
            GPUS=$2
            shift 2
            ;;
        --resume)
            RESUME+=(--resume)
            shift
            ;;
        --stage)
            [[ $# -ge 2 ]] || { echo "--stage requires a value" >&2; exit 2; }
            STAGE=$2
            shift 2
            ;;
        --config)
            [[ $# -ge 2 ]] || { echo "--config requires a value" >&2; exit 2; }
            CONFIG=$2
            shift 2
            ;;
        --output-dir)
            [[ $# -ge 2 ]] || { echo "--output-dir requires a value" >&2; exit 2; }
            OUTPUT_DIR=$2
            shift 2
            ;;
        --dry-run)
            EXTRA_ARGS+=(--dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ -x "$PYTHON" ]] || {
    echo "Python executable is not executable: $PYTHON" >&2
    echo "Set PYTHON=/path/to/python or activate the paw310 environment." >&2
    exit 1
}
[[ -f "$CONFIG" ]] || {
    echo "Configuration file does not exist: $CONFIG" >&2
    exit 1
}

if [[ $DRY_RUN -eq 0 && ${#RESUME[@]} -eq 0 && "$STAGE" != "report" && "$STAGE" != "preflight" && -e "$OUTPUT_DIR" ]]; then
    if [[ "$OUTPUT_DIR" != "$DEFAULT_OUTPUT_DIR" ]]; then
        echo "Output directory already exists: $OUTPUT_DIR" >&2
        echo "Use --resume, choose a new --output-dir, or remove it explicitly." >&2
        exit 1
    fi
    collect_complete=1
    IFS=',' read -r -a model_names <<< "$MODELS"
    for model in "${model_names[@]}"; do
        for task in alfworld webshop; do
            batch_dir="$OUTPUT_DIR/batches/$model/$task"
            if [[ ! -f "$batch_dir/selection.json" ||
                  ! -f "$batch_dir/compute_000.pkl" ||
                  ! -f "$batch_dir/compute_000.complete.json" ]]; then
                collect_complete=0
            fi
        done
    done
    if [[ $collect_complete -eq 1 ]]; then
        echo "Complete collection found; resuming analysis: $OUTPUT_DIR" >&2
        RESUME+=(--resume)
        SKIP_COLLECT=1
    else
        echo "Removing previous partial experiment: $OUTPUT_DIR" >&2
        rm -rf -- "$OUTPUT_DIR"
    fi
fi

cd "$ROOT_DIR"
export PYTHONUNBUFFERED=1
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}

run_stage() {
    "$PYTHON" -u -m diagnostics.observation_interference.run "$1" \
        --config "$CONFIG" \
        --output-dir "$OUTPUT_DIR" \
        --models "$MODELS" \
        --replicates 1 \
        --seed 0 \
        --gpus "$GPUS" \
        "${RESUME[@]}" \
        "${EXTRA_ARGS[@]}"
}

if [[ "$STAGE" == "all" ]]; then
    # The requested experiment only needs collection, gradients, and a report.
    # The diagnostic framework's own "all" stage also runs interventions.
    if [[ $SKIP_COLLECT -eq 0 ]]; then
        run_stage collect
    fi
    # The output manifest is now initialized, so later stages must resume it.
    RESUME+=(--resume)
    run_stage gradients
    run_stage report
else
    run_stage "$STAGE"
fi
