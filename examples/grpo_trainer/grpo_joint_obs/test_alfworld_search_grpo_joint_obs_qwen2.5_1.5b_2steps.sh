#!/usr/bin/env bash
set -euo pipefail

# Run the real ALFWorld/Search joint trainer for two steps and diagnose every step.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}
export RETRIEVER_GPUS=${RETRIEVER_GPUS:-$CUDA_VISIBLE_DEVICES}
export PROJECT_NAME=${PROJECT_NAME:-verl_agent_alfworld_search_qwen2.5_1.5b_diag_test}
export GRADIENT_DIAGNOSTICS_ENABLED=True
export GRADIENT_DIAGNOSTICS_INTERVAL=${GRADIENT_DIAGNOSTICS_INTERVAL:-1}
export TEST_FREQ=0
export SAVE_FREQ=0
export TEMP_SAVE_FREQ=0
export RESUME_CKPT=
export SWANLAB_MODE=${SWANLAB_MODE:-local}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-"$SCRIPT_DIR/../../../outputs/$PROJECT_NAME/swanlog"}

exec bash "$SCRIPT_DIR/run_alfworld_search_grpo_joint_obs_qwen2.5_1.5b.sh" vllm \
    trainer.resume_mode=disable \
    trainer.total_training_steps=2 \
    "$@"
