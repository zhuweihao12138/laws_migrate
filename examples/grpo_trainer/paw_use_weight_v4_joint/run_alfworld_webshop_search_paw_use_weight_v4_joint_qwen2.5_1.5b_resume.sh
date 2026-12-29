#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z ${RESUME_CKPT:-} ]]; then
    echo "Set RESUME_CKPT to an ALFWorld/WebShop/Search global_step_<number> directory." >&2
    exit 2
fi
exec bash "$SCRIPT_DIR/run_alfworld_webshop_search_paw_use_weight_v4_joint_qwen2.5_1.5b.sh" "$@"
