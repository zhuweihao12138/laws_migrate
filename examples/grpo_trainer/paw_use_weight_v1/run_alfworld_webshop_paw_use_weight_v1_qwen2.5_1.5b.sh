#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."
ENGINE=${ENGINE:-vllm}
if [[ $# -gt 0 && "$1" != *=* && "$1" != -* ]]; then
    ENGINE=$1
    shift
fi

CONFIG_ONLY=False
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|--help|-h|--info|--info=*) CONFIG_ONLY=True ;;
    esac
done

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROJECT_NAME=${PROJECT_NAME:-verl_agent_alfworld_webshop_qwen2.5_1.5b}
# Edit these defaults or set environment variables; the experiment name uses the same values.
FIX_GOAL_SPLIT=${FIX_GOAL_SPLIT:-True}
PAW_SELECTION_RATIO=${PAW_SELECTION_RATIO:-0.75}
PAW_SELECTOR_VALID_ONLY=${PAW_SELECTOR_VALID_ONLY:-False}
PAW_CMAE_THRESHOLD=${PAW_CMAE_THRESHOLD:-0.2}
# Shared by both tasks. Defaults preserve the mixed V1 token-normalized loss.
# For multiplicative weighting: PAW_LOSS_FORM=mult PAW_W_AMP=0.5.
reward_adaptive=${reward_adaptive:-True}
PAW_WEIGHT_MODE=${PAW_WEIGHT_MODE:-attention}  # attention | uniform | shuffle | reverse
PAW_LOSS_FORM=${PAW_LOSS_FORM:-gce}  # gce | mult
PAW_W_AMP=${PAW_W_AMP:-0.5}  # mult only
PAW_MASS_NORM=${PAW_MASS_NORM:-token}  # sum | token
PAW_MIN_SEGMENTS=${PAW_MIN_SEGMENTS:-1}
PAW_Q_MIN=${PAW_Q_MIN:-0.3}  # gce only
PAW_BETA_MAX=${PAW_BETA_MAX:-1.0}
PAW_USE_WARMUP=${PAW_USE_WARMUP:-0.1}
if [[ "$PAW_LOSS_FORM" == mult ]]; then
    PAW_USE_SUFFIX="_use${PAW_WEIGHT_MODE}_mult_${PAW_MASS_NORM}_ms${PAW_MIN_SEGMENTS}_a${PAW_W_AMP}_b${PAW_BETA_MAX}"
else
    PAW_USE_SUFFIX="_use${PAW_WEIGHT_MODE}_gce_${PAW_MASS_NORM}_ms${PAW_MIN_SEGMENTS}_q${PAW_Q_MIN}_b${PAW_BETA_MAX}"
fi
EXPERIMENT_PREFIX="grpo_paw_alfworld_webshop_cmae${PAW_CMAE_THRESHOLD}_selector${PAW_SELECTION_RATIO}_fixsplit${FIX_GOAL_SPLIT}${PAW_USE_SUFFIX}_reward_adaptive${reward_adaptive}_warmup${PAW_USE_WARMUP}"
DEFAULT_EXPERIMENT_NAME="${EXPERIMENT_PREFIX}_${TIMESTAMP}"
RESUME_ARGS=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
    # Relative checkpoint paths are resolved from the repository root.
    RESUME_CKPT=${RESUME_CKPT%/}
    if [[ ! "$(basename -- "$RESUME_CKPT")" =~ ^global_step_[0-9]+$ ]]; then
        echo "RESUME_CKPT must point to a global_step_<number> directory: $RESUME_CKPT" >&2
        exit 2
    fi
    if [[ ! -d "$RESUME_CKPT/actor" || ! -f "$RESUME_CKPT/data.pt" || ! -f "$RESUME_CKPT/mixed_state.pt" ]]; then
        echo "Incomplete mixed checkpoint: $RESUME_CKPT (requires actor/, data.pt and mixed_state.pt)" >&2
        exit 2
    fi
    RESUME_CKPT=$(cd -- "$RESUME_CKPT" && pwd)
    RESUME_CHECKPOINT_DIR=$(dirname -- "$RESUME_CKPT")
    DEFAULT_EXPERIMENT_NAME=$(bash examples/resume_experiment_name.sh "$RESUME_CKPT")
    RESUME_ARGS=(
        trainer.resume_mode=resume_path
        "trainer.resume_from_path=$RESUME_CKPT"
        "trainer.default_local_dir=$RESUME_CHECKPOINT_DIR"
    )
fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"$DEFAULT_EXPERIMENT_NAME"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"}
DATA_HOME=${DATA_HOME:-./datasets}
MODEL_HUB=${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}
MODEL_PATH=${MODEL_PATH:-"$MODEL_HUB/Qwen2.5-1.5B-Instruct"}
ALFWORLD_DATA_DIR="$DATA_HOME/data/verl-agent-mixed/alfworld"
WEBSHOP_DATA_DIR="$DATA_HOME/data/verl-agent-mixed/webshop"

export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}
export PYTHONUNBUFFERED=1
export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"  # swanlab.ai -> Settings -> API Key
export SWANLAB_MODE=cloud
export SWANLAB_LOG_DIR="/tmp/$USER/swanlog"
mkdir -p "$SWANLAB_LOG_DIR"

# Shared placeholder training batch: one batch per epoch, one task per global step.
train_data_size=16
group_size=8

# ALFWorld settings (also used for the shared worker's initial batch configuration).
alfworld_val_data_size=128
alfworld_val_batch_size=128
alfworld_max_prompt_length=2048
alfworld_max_response_length=512
alfworld_ppo_mini_batch_size=256
alfworld_ppo_micro_batch_size_per_gpu=32
alfworld_rollout_log_prob_micro_batch_size_per_gpu=32
alfworld_ref_log_prob_micro_batch_size_per_gpu=32

# WebShop settings; validation keeps twice as many placeholder rows as ALFWorld.
webshop_val_data_size=256
webshop_val_batch_size=128
webshop_max_prompt_length=4096
webshop_max_response_length=512
webshop_ppo_mini_batch_size=64
webshop_ppo_micro_batch_size_per_gpu=8
webshop_rollout_log_prob_micro_batch_size_per_gpu=16
webshop_ref_log_prob_micro_batch_size_per_gpu=16

run_training() {
    if [[ "$CONFIG_ONLY" == False ]]; then
        ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
        ulimit -n 65536 2>/dev/null || true
        # shellcheck disable=SC1091
        source "$SCRIPT_DIR/../setup_tmpdir.sh"
        python3 -m examples.data_preprocess.prepare --mode text --env_placeholder \
            --train_data_size "$train_data_size" --val_data_size "$alfworld_val_data_size" --local_dir "$ALFWORLD_DATA_DIR"
        python3 -m examples.data_preprocess.prepare --mode text --env_placeholder \
            --train_data_size "$train_data_size" --val_data_size "$webshop_val_data_size" --local_dir "$WEBSHOP_DATA_DIR"
        echo "[launcher] mode=paw_use_weight_v1 engine=$ENGINE model=$MODEL_PATH GPUs=$CUDA_VISIBLE_DEVICES"
        echo "[launcher] ALFWorld/WebShop alternate; log=$OUTPUT_DIR/train.log"
        if [[ -n "${RESUME_CKPT:-}" ]]; then
            echo "[launcher] resume=$RESUME_CKPT; checkpoints=$RESUME_CHECKPOINT_DIR"
        fi
    fi

    # Shared model/optimizer settings. Task batches and environments are listed below.
    # max_model_len must cover the largest task prompt + response length.
    python3 -m verl.trainer.main_ppo --config-name ppo_alfworld_webshop_mixed \
        algorithm.adv_estimator=grpo \
        data.train_files="$ALFWORLD_DATA_DIR/text/train.parquet" \
        data.val_files="$ALFWORLD_DATA_DIR/text/test.parquet" \
        data.train_batch_size="$train_data_size" \
        data.val_batch_size="$alfworld_val_batch_size" \
        data.max_prompt_length="$alfworld_max_prompt_length" \
        data.max_response_length="$alfworld_max_response_length" \
        data.filter_overlong_prompts=True \
        data.truncation=error \
        data.return_raw_chat=True \
        data.dataloader_num_workers=0 \
        actor_rollout_ref.model.path="$MODEL_PATH" \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.ppo_mini_batch_size="$alfworld_ppo_mini_batch_size" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$alfworld_ppo_micro_batch_size_per_gpu" \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0.001 \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$alfworld_rollout_log_prob_micro_batch_size_per_gpu" \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name="$ENGINE" \
        actor_rollout_ref.rollout.n=1 \
        actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_MEMORY_UTILIZATION:-0.5}" \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=False \
        actor_rollout_ref.rollout.max_model_len=4608 \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$alfworld_ref_log_prob_micro_batch_size_per_gpu" \
        actor_rollout_ref.ref.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.use_invalid_action_penalty=True \
        actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
        actor_rollout_ref.actor.observation_prediction.enabled="True" \
        actor_rollout_ref.actor.paw.enabled="True" \
        actor_rollout_ref.actor.paw.selection_ratio="$PAW_SELECTION_RATIO" \
        actor_rollout_ref.actor.paw.selector_valid_only="$PAW_SELECTOR_VALID_ONLY" \
        actor_rollout_ref.actor.paw.loss_type=cmae \
        actor_rollout_ref.actor.paw.cmae_threshold="$PAW_CMAE_THRESHOLD" \
        actor_rollout_ref.actor.paw.loss_coefficient=1.0 \
        actor_rollout_ref.actor.paw.reward_adaptive=$reward_adaptive \
        actor_rollout_ref.actor.paw.use_weight.enabled="True" \
        actor_rollout_ref.actor.paw.use_weight.trajectory_logging.enabled="${PAW_TRAJ_LOG_ENABLED:-True}" \
        actor_rollout_ref.actor.paw.use_weight.trajectory_logging.every_n_task_updates="${PAW_TRAJ_LOG_FREQ:-10}" \
        actor_rollout_ref.actor.paw.use_weight.trajectory_logging.num_trajectories="${PAW_TRAJ_LOG_N:-4}" \
        actor_rollout_ref.actor.paw.use_weight.weight_mode="$PAW_WEIGHT_MODE" \
        actor_rollout_ref.actor.paw.use_weight.loss_form="$PAW_LOSS_FORM" \
        actor_rollout_ref.actor.paw.use_weight.w_amp="$PAW_W_AMP" \
        actor_rollout_ref.actor.paw.use_weight.mass_norm="$PAW_MASS_NORM" \
        actor_rollout_ref.actor.paw.use_weight.min_segments="$PAW_MIN_SEGMENTS" \
        actor_rollout_ref.actor.paw.use_weight.q_min="$PAW_Q_MIN" \
        actor_rollout_ref.actor.paw.use_weight.beta_max="$PAW_BETA_MAX" \
        actor_rollout_ref.actor.paw.use_weight.warmup_ratio="$PAW_USE_WARMUP" \
        algorithm.use_kl_in_reward=False \
        algorithm.norm_adv_by_std_in_grpo=True \
        env.seed=0 \
        env.rollout.n="$group_size" \
        env.mixed.enabled=True \
        env.mixed.task_order='[alfworld,webshop]' \
        env.mixed.tasks.alfworld.data.val_files="$ALFWORLD_DATA_DIR/text/test.parquet" \
        env.mixed.tasks.alfworld.data.val_batch_size="$alfworld_val_batch_size" \
        env.mixed.tasks.alfworld.data.max_prompt_length="$alfworld_max_prompt_length" \
        env.mixed.tasks.alfworld.data.max_response_length="$alfworld_max_response_length" \
        env.mixed.tasks.alfworld.env.env_name=alfworld/AlfredTWEnv \
        env.mixed.tasks.alfworld.env.max_steps=50 \
        env.mixed.tasks.alfworld.env.resources_per_worker.num_cpus=0.1 \
        env.mixed.tasks.alfworld.env.alfworld.envs_per_worker=1 \
        env.mixed.tasks.alfworld.env.alfworld.val_envs_per_worker=2 \
        env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_mini_batch_size="$alfworld_ppo_mini_batch_size" \
        env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$alfworld_ppo_micro_batch_size_per_gpu" \
        env.mixed.tasks.alfworld.actor_rollout_ref.rollout.prompt_length="$alfworld_max_prompt_length" \
        env.mixed.tasks.alfworld.actor_rollout_ref.rollout.response_length="$alfworld_max_response_length" \
        env.mixed.tasks.alfworld.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$alfworld_rollout_log_prob_micro_batch_size_per_gpu" \
        env.mixed.tasks.alfworld.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$alfworld_ref_log_prob_micro_batch_size_per_gpu" \
        env.mixed.tasks.webshop.data.val_files="$WEBSHOP_DATA_DIR/text/test.parquet" \
        env.mixed.tasks.webshop.data.val_batch_size="$webshop_val_batch_size" \
        env.mixed.tasks.webshop.data.max_prompt_length="$webshop_max_prompt_length" \
        env.mixed.tasks.webshop.data.max_response_length="$webshop_max_response_length" \
        env.mixed.tasks.webshop.env.env_name=Webshop \
        env.mixed.tasks.webshop.env.max_steps=15 \
        env.mixed.tasks.webshop.env.resources_per_worker.num_cpus=0.5 \
        env.mixed.tasks.webshop.env.resources_per_worker.runtime_env.conda="${WEBSHOP_CONDA_ENV:-verl-agent-webshop}" \
        env.mixed.tasks.webshop.env.webshop.envs_per_worker=8 \
        env.mixed.tasks.webshop.env.webshop.fix_goal_split="$FIX_GOAL_SPLIT" \
        env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_mini_batch_size="$webshop_ppo_mini_batch_size" \
        env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$webshop_ppo_micro_batch_size_per_gpu" \
        env.mixed.tasks.webshop.actor_rollout_ref.rollout.prompt_length="$webshop_max_prompt_length" \
        env.mixed.tasks.webshop.actor_rollout_ref.rollout.response_length="$webshop_max_response_length" \
        env.mixed.tasks.webshop.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$webshop_rollout_log_prob_micro_batch_size_per_gpu" \
        env.mixed.tasks.webshop.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$webshop_ref_log_prob_micro_batch_size_per_gpu" \
        trainer.critic_warmup=0 \
        ray_init.num_cpus="${RAY_NUM_CPUS:-64}" \
        trainer.project_name="$PROJECT_NAME" \
        trainer.experiment_name="$EXPERIMENT_NAME" \
        trainer.logger='["swanlab"]' \
        trainer.n_gpus_per_node=2 \
        trainer.nnodes=1 \
        trainer.save_freq=20 \
        trainer.temp_save_freq=10 \
        trainer.max_actor_ckpt_to_keep=5 \
        trainer.test_freq=20 \
        trainer.test_before_interval=True \
        trainer.total_epochs=400 \
        trainer.total_training_steps=null \
        trainer.ray_wait_register_center_timeout=1800 \
        trainer.val_before_train=False \
        "${RESUME_ARGS[@]}" \
        "$@"
}

if [[ "$CONFIG_ONLY" == True ]]; then
    # Config inspection has no data, temp-directory, or log-directory side effects.
    run_training "$@"
else
    mkdir -p -- "$OUTPUT_DIR"
    # Foreground execution and pipefail propagate preparation and training errors.
    run_training "$@" 2>&1 | tee "$OUTPUT_DIR/train.log"
fi
