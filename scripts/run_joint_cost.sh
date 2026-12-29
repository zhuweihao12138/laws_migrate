#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0,1 GPU_RESERVE_PERCENT=0 GRADIENT_DIAGNOSTICS_ENABLED=False
unset RESUME_CKPT
root="$PWD/outputs/joint_cost/$(date +%Y%m%d_%H%M%S)_$$"
echo "Results in $root"

stop_monitor() {
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" || true
}

for algo in grpo gigpo; do
    launcher="examples/${algo}_trainer/paw_use_weight_v4_joint/run_alfworld_webshop_paw_use_weight_v4_joint_qwen2.5_1.5b.sh"
    for method in agent wm ours; do
        obs=True
        paw=False
        case "$method" in
            agent) obs=False ;;
            ours) paw=True ;;
        esac
        export OUTPUT_DIR="$root/${algo}_$method"
        mkdir -p "$OUTPUT_DIR"
        stdbuf -oL nvidia-smi -i 0,1 --query-gpu=timestamp,index,memory.used \
            --format=csv,noheader,nounits -lms 100 > "$OUTPUT_DIR/gpu.csv" &
        monitor=$!
        trap stop_monitor EXIT
        bash "$launcher" \
            actor_rollout_ref.actor.observation_prediction.enabled="$obs" \
            actor_rollout_ref.actor.paw.enabled="$paw" \
            actor_rollout_ref.actor.paw.use_weight.enabled="$paw" \
            actor_rollout_ref.actor.gradient_diagnostics.enabled=False \
            trainer.total_training_steps=5 trainer.val_before_train=False trainer.test_freq=-1 \
            trainer.save_freq=-1 trainer.temp_save_freq=-1 trainer.logger='["console"]' \
            +trainer.joint_profile_path="$OUTPUT_DIR/steps.jsonl"
        stop_monitor
        trap - EXIT
    done
done
python3 scripts/summarize_joint_cost.py "$root" | tee "$root/summary.md"
