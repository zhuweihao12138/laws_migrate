#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${RESUME_CKPT:-}" ]]; then
    echo "Set RESUME_CKPT to a mixed global_step_<number> checkpoint." >&2
    exit 2
fi

exec bash "$SCRIPT_DIR/run_random_paw_use_weight_v4_qwen2.5_1.5b_5880.sh" "$@"
