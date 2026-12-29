#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_RESUME_CKPT=checkpoints/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_paw_use_weight_v3_joint_alfworld_webshop_future3_layers9-11-14-16-18_action-only_pawcoef1.0_fixsplitTrue_20261120_133107/global_step_315
export RESUME_CKPT="${RESUME_CKPT:-$DEFAULT_RESUME_CKPT}"

# The default checkpoint used one training env and two validation envs per worker.
resume_path=$RESUME_CKPT
if [[ "$resume_path" != /* ]]; then
    resume_path="$SCRIPT_DIR/../../../$resume_path"
fi
if [[ -z "${RESUME_ALFWORLD_WORKER_LAYOUT:-}" && "$resume_path" -ef "$SCRIPT_DIR/../../../$DEFAULT_RESUME_CKPT" ]]; then
    export RESUME_ALFWORLD_WORKER_LAYOUT='{envs_per_worker:1,val_envs_per_worker:2}'
fi

exec bash "$SCRIPT_DIR/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_5880.sh" "$@"
