#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."

# Physical GPU indices or UUIDs. Edit here, set GPUS, or pass --gpus.
# Explicit command-line options take priority over the defaults below.
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-6,7}}

# More environments per worker means fewer Ray processes and less host overhead.
# Keep the original defaults; try 4 / 8 / 16 below when host RAM is limited.
ALFWORLD_ENVS_PER_WORKER=${ALFWORLD_ENVS_PER_WORKER:-4}
ALFWORLD_VAL_ENVS_PER_WORKER=${ALFWORLD_VAL_ENVS_PER_WORKER:-8}
WEBSHOP_ENVS_PER_WORKER=${WEBSHOP_ENVS_PER_WORKER:-8}

export PYTHONUNBUFFERED=1
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}

export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"  # swanlab.ai -> Settings -> API Key
export SWANLAB_MODE=cloud

# Append defaults after CLI options so argparse can still read trailing overrides.
# Do not append a default for a key explicitly supplied by the caller.
worker_overrides=()
for setting in \
  "env.mixed.tasks.alfworld.env.alfworld.envs_per_worker=$ALFWORLD_ENVS_PER_WORKER" \
  "env.mixed.tasks.alfworld.env.alfworld.val_envs_per_worker=$ALFWORLD_VAL_ENVS_PER_WORKER" \
  "env.mixed.tasks.webshop.env.webshop.envs_per_worker=$WEBSHOP_ENVS_PER_WORKER"; do
  supplied=false
  for argument in "$@"; do
    key=${argument%%=*}
    key=${key#++}
    key=${key#+}
    if [[ "$key" == "${setting%%=*}" ]]; then
      supplied=true
      break
    fi
  done
  if [[ "$supplied" == false ]]; then
    worker_overrides+=("$setting")
  fi
done

# The Python entry selects/locks the pair and runs GRPO, then GRPO+obs.
# Both runs use 200 steps by default and the SwanLab configuration above.
exec "${PYTHON:-python3}" -u -m diagnostics.grpo_obs_training.run \
  --diagnostics --mode both --gpus "$GPUS" "$@" "${worker_overrides[@]}"
