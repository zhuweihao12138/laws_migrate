#!/usr/bin/env bash
set -euo pipefail

# Resume the mixed PaW V3 run from the latest complete checkpoint.
# Usage: bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_qwen2.5_1.5b_resume.sh [vllm] [Hydra overrides...]
# total_epochs remains the final training budget; it is not added to the checkpoint step.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."

RESUME_CKPT=${RESUME_CKPT:-checkpoints/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_paw_alfworld_webshop_v3_future3_layers9-11-14-16-18_action-only_fixsplitTrue_20261102_111513/global_step_30}
RESUME_CKPT=${RESUME_CKPT%/}

if [[ ! "$(basename -- "$RESUME_CKPT")" =~ ^global_step_[0-9]+$ ]]; then
    echo "RESUME_CKPT must point to a global_step_<number> directory: $RESUME_CKPT" >&2
    exit 2
fi
if [[ ! -d "$RESUME_CKPT/actor" || ! -f "$RESUME_CKPT/data.pt" || ! -f "$RESUME_CKPT/mixed_state.pt" ]]; then
    echo "Incomplete mixed checkpoint: $RESUME_CKPT (requires actor/, data.pt and mixed_state.pt)" >&2
    exit 2
fi

export RESUME_CKPT
exec bash "$SCRIPT_DIR/run_alfworld_webshop_paw_use_weight_v3_qwen2.5_1.5b.sh" "$@"
