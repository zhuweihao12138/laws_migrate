#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for script in \
    run_observation_paw_use_weight_v4_qwen2.5_1.5b.sh \
    run_token_paw_use_weight_v4_qwen2.5_1.5b.sh \
    run_global_token_paw_use_weight_v4_qwen2.5_1.5b.sh; do
    echo "[smoke] script=$script"
    bash "$SCRIPT_DIR/$script" \
        trainer.total_training_steps=2 \
        trainer.total_epochs=2 \
        trainer.save_freq=2 \
        trainer.temp_save_freq=2 \
        trainer.test_freq=2 \
        "$@"
done
