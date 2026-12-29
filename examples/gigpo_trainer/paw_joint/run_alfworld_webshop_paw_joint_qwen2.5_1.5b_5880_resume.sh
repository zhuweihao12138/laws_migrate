#!/usr/bin/env bash
set -eo pipefail

# Resume the same PAW joint experiment; total_epochs includes completed steps.
# Configuration inspection is allowed without a checkpoint.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CONFIG_ONLY=False
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|--help|-h|--hydra-help|--version|--info|--info=*) CONFIG_ONLY=True ;;
    esac
done
if [[ "$CONFIG_ONLY" == False && -z "${RESUME_CKPT:-}" ]]; then
    echo "Set RESUME_CKPT to a PAW joint global_step_<number> directory." >&2
    exit 2
fi
exec bash "$SCRIPT_DIR/run_alfworld_webshop_paw_joint_qwen2.5_1.5b_5880.sh" "$@"
