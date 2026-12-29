#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."
ENGINE=${ENGINE:-vllm}
# An optional first positional argument selects the engine; Hydra overrides stay intact.
if [[ $# -gt 0 && "$1" != *=* && "$1" != -* ]]; then
    ENGINE=$1
    shift
fi

ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true
ulimit -Hu unlimited 2>/dev/null || true

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROJECT_NAME=${PROJECT_NAME:-verl_agent_webshop_qwen2.5_1.5b}

export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"  # swanlab.ai -> Settings -> API Key
export SWANLAB_MODE=cloud
export SWANLAB_LOG_DIR="/tmp/$USER/swanlog"
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHONUNBUFFERED=1
DATA_HOME=${DATA_HOME:-./datasets}
MODEL_HUB=${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}
MODEL_PATH=${MODEL_PATH:-"$MODEL_HUB/Qwen2.5-1.5B-Instruct"}

num_cpus_per_env_worker=0.5
FIX_GOAL_SPLIT=${FIX_GOAL_SPLIT:-True}
train_data_size=16
val_data_size=128
group_size=8

export OBSERVATION_LOSS_ENABLED=${OBSERVATION_LOSS_ENABLED:-True}
export OBSERVATION_LOSS_COEFFICIENT=${OBSERVATION_LOSS_COEFFICIENT:-1}
export OBSERVATION_TOKEN_SELECTION_RATIO=${OBSERVATION_TOKEN_SELECTION_RATIO:-1}

CONFIG_ONLY=False
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|--help|-h|--info|--info=*) CONFIG_ONLY=True ;;
    esac
done

GRADIENT_DIAGNOSTICS_ENABLED=${GRADIENT_DIAGNOSTICS_ENABLED:-True}
GRADIENT_DIAGNOSTICS_INTERVAL=${GRADIENT_DIAGNOSTICS_INTERVAL:-10}
GPU_RESERVE_PERCENT=${GPU_RESERVE_PERCENT:-0}
if [[ "$CONFIG_ONLY" == False && "$GPU_RESERVE_PERCENT" != 0 && -z "${VERL_GPU_RESERVATION_SOCKET:-}" ]]; then
    exec python3 "$SCRIPT_DIR/../../../verl/utils/gpu_reservation.py" reserve "$GPU_RESERVE_PERCENT" \
        bash "$SCRIPT_DIR/${BASH_SOURCE[0]##*/}" "$ENGINE" "$@"
fi

RESUME_ARGS=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
    checkpoint=$(cd -- "$RESUME_CKPT" && pwd)
    if [[ ! "${checkpoint##*/}" =~ ^global_step_[0-9]+$ || ! -d "$checkpoint/actor" ]]; then
        echo "RESUME_CKPT must point to a global_step_<number> directory containing actor/" >&2
        exit 2
    fi
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(bash examples/resume_experiment_name.sh "$checkpoint")}
    RESUME_ARGS=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint"
                 "trainer.default_local_dir=${checkpoint%/*}")
fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"grpo_obs_webshop_coef${OBSERVATION_LOSS_COEFFICIENT}_ratio${OBSERVATION_TOKEN_SELECTION_RATIO}_fixsplit${FIX_GOAL_SPLIT:-True}_${TIMESTAMP}"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"}
LOG_FILE="${OUTPUT_DIR}/train.log"

run_training() {
    echo "[launcher] engine=$ENGINE model=$MODEL_PATH GPUs=$CUDA_VISIBLE_DEVICES"
    echo "[launcher] log=$LOG_FILE gradient_diagnostics=$GRADIENT_DIAGNOSTICS_ENABLED"
    if [[ "$CONFIG_ONLY" == False ]]; then
        # shellcheck disable=SC1091
        source "$SCRIPT_DIR/../setup_tmpdir.sh"
        # Parquet rows specify modality/batch size; real tasks come from the environment.
        python3 -m examples.data_preprocess.prepare \
            --mode text \
            --train_data_size "$train_data_size" \
            --val_data_size "$((val_data_size * 2))" \
            --local_dir "$DATA_HOME/data/verl-agent-webshop-grpo/"
    fi

    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        actor_rollout_ref.actor.observation_prediction.enabled="$OBSERVATION_LOSS_ENABLED" \
        actor_rollout_ref.actor.observation_prediction.loss_coefficient="$OBSERVATION_LOSS_COEFFICIENT" \
        actor_rollout_ref.actor.observation_prediction.token_selection_ratio="$OBSERVATION_TOKEN_SELECTION_RATIO" \
        actor_rollout_ref.actor.gradient_diagnostics.enabled="$GRADIENT_DIAGNOSTICS_ENABLED" \
        actor_rollout_ref.actor.gradient_diagnostics.interval="$GRADIENT_DIAGNOSTICS_INTERVAL" \
        actor_rollout_ref.actor.gradient_diagnostics.output_dir="$OUTPUT_DIR" \
        actor_rollout_ref.actor.paw.enabled=False \
        actor_rollout_ref.actor.paw.use_weight.enabled=False \
        data.train_files="$DATA_HOME/data/verl-agent-webshop-grpo/text/train.parquet" \
        data.val_files="$DATA_HOME/data/verl-agent-webshop-grpo/text/test.parquet" \
        data.train_batch_size=$train_data_size \
        data.val_batch_size=$val_data_size \
        data.max_prompt_length=4096 \
        data.max_response_length=512 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.return_raw_chat=True \
        actor_rollout_ref.model.path="$MODEL_PATH" \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name="$ENGINE" \
        actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}" \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.ref.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.use_invalid_action_penalty=True \
        actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
        algorithm.use_kl_in_reward=False \
        algorithm.norm_adv_by_std_in_grpo=True \
        env.env_name=Webshop \
        env.seed=0 \
        env.max_steps=15 \
        env.rollout.n=$group_size \
        env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
        env.webshop.envs_per_worker=8 \
        env.webshop.val_envs_per_worker=8 \
        env.webshop.fix_goal_split="$FIX_GOAL_SPLIT" \
        +env.resources_per_worker.runtime_env.conda="${WEBSHOP_CONDA_ENV:-verl-agent-webshop}" \
        trainer.critic_warmup=0 \
        ray_init.num_cpus="${RAY_NUM_CPUS:-32}" \
        trainer.logger='["swanlab"]' \
        trainer.project_name="$PROJECT_NAME" \
        trainer.experiment_name="$EXPERIMENT_NAME" \
        trainer.n_gpus_per_node=2 \
        trainer.nnodes=1 \
        trainer.save_freq=10 \
        trainer.temp_save_freq=5 \
        trainer.max_actor_ckpt_to_keep=5 \
        trainer.test_freq=10 \
        trainer.total_epochs=160 \
        trainer.ray_wait_register_center_timeout=1800 \
        trainer.val_before_train=False "${RESUME_ARGS[@]}" "$@"
}

# Run in the foreground. pipefail preserves preparation/training failures through tee.
if [[ "$CONFIG_ONLY" == True ]]; then
    run_training "$@"
else
    mkdir -p -- "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"
    run_training "$@" 2>&1 | tee "$LOG_FILE"
fi
