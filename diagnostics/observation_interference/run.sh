#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../.."
export PYTHONUNBUFFERED=1
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=0,1
# GPU selection and the pair's advisory locks live in the Python parent process.
exec "${PYTHON:-python3}" -u -m diagnostics.observation_interference.run "$@"
