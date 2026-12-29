#!/usr/bin/env bash
set -x
ENGINE=${1:-vllm}
# ulimit -u 65536
ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true
ulimit -Hu unlimited 2>/dev/null || true


# --- Logging setup: output to outputs/<project>/<run>/<timestamp>/ ---
PROJECT_NAME="verl_agent_webshop_qwen2.5_1.5b"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
FIX_GOAL_SPLIT=${FIX_GOAL_SPLIT:-True} # False: legacy per-env goal shuffling (train/test goals overlap)
# PaW use-weighted WM loss on WebShop: o_{t+1} is cut into [SEP] items, one segment per search-result
# row (ASIN, title, price); weights come from next-step attention on each segment (docs/paw_use_weight.md).
# Default V1: GCE exponents q = 1 - (1 - q_min) * beta * r on summed segment attention, every observation.
# V2: PAW_LOSS_FORM=mult PAW_MASS_NORM=token PAW_MIN_SEGMENTS=2
# Plain PaW: run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh
cmae_threshold=1
PAW_SELECTION_RATIO=1
reward_adaptive=${reward_adaptive:-False}
PAW_USE_WEIGHT=True
PAW_WEIGHT_MODE=${PAW_WEIGHT_MODE:-attention}  # attention | uniform | shuffle | reverse
PAW_LOSS_FORM=${PAW_LOSS_FORM:-gce}  # gce | mult
PAW_W_AMP=${PAW_W_AMP:-0.5}  # mult only
PAW_MASS_NORM=${PAW_MASS_NORM:-sum}  # sum | token
PAW_MIN_SEGMENTS=${PAW_MIN_SEGMENTS:-1}
PAW_Q_MIN=${PAW_Q_MIN:-0.3}  # gce only
PAW_BETA_MAX=${PAW_BETA_MAX:-1.0}  # 0 = PaW loss + use-weight diagnostics only
PAW_USE_WARMUP=${PAW_USE_WARMUP:-0}
if [ "$PAW_LOSS_FORM" = "mult" ]; then
    PAW_USE_SUFFIX="_use${PAW_WEIGHT_MODE}_mult_${PAW_MASS_NORM}_ms${PAW_MIN_SEGMENTS}_a${PAW_W_AMP}_b${PAW_BETA_MAX}"
else
    PAW_USE_SUFFIX="_use${PAW_WEIGHT_MODE}_gce_${PAW_MASS_NORM}_ms${PAW_MIN_SEGMENTS}_q${PAW_Q_MIN}_b${PAW_BETA_MAX}"
fi
EXPERIMENT_NAME="grpo_paw_webshop_cmae${cmae_threshold}_selector${PAW_SELECTION_RATIO}_fixsplit${FIX_GOAL_SPLIT}${PAW_USE_SUFFIX}_reward_adaptive${reward_adaptive}_warmup${PAW_USE_WARMUP}_${TIMESTAMP}"
OUTPUT_DIR="./outputs/${PROJECT_NAME}/${EXPERIMENT_NAME}/${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"
LOG_FILE="${OUTPUT_DIR}/train.log"
export SWANLAB_LOG_DIR="/tmp/$USER/swanlog"
mkdir -p "$SWANLAB_LOG_DIR"

# If not already running in background via nohup, re-exec with nohup
# if [ -z "$_NOHUP_LAUNCHED" ]; then
#     export _NOHUP_LAUNCHED=1
#     echo "Launching in background, logging to: ${LOG_FILE}"
#     nohup bash "$0" "$@" > "$LOG_FILE" 2>&1 &
#     echo "PID: $!"
#     echo "$!" > "${OUTPUT_DIR}/pid"
#     exit 0
# fi


# source ~/.bashrc
# conda activate paw310

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
source "$(dirname "$0")/../setup_tmpdir.sh"
# export WANDB_API_KEY="7386d5c0be21dc4af21e76f3a9ea42cc6066401b"
# export WANDB_MODE=online
export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"  # swanlab.ai -> Settings -> API Key
export SWANLAB_MODE=cloud
# 本地离线模式（无需账号）：改为 SWANLAB_MODE=local，训练结束后用 `swanlab watch ./swanlog` 查看看板
# export HF_ENDPOINT=https://hf-mirror.com

num_cpus_per_env_worker=0.5 # The CPU resource allocated for each environment worker (one worker hosts envs_per_worker envs).
envs_per_worker=8 # WebShop envs per Ray actor. 256 envs -> 32 processes instead of 256 (each process ~0.8GB host RAM).

train_data_size=16
val_data_size=128
group_size=8

DATA_HOME=./datasets
MODEL_HUB=${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}
MODEL_PATH=$MODEL_HUB/Qwen2.5-1.5B-Instruct

# We only use data preparation to indicate the modality and the data size.
# val twice for smooth and stable
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $((val_data_size * 2)) \
    --local_dir $DATA_HOME/data/verl-agent-webshop/

export CUDA_VISIBLE_DEVICES=4,5

# PaW jointly optimizes the policy objective and next-observation prediction.
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_HOME/data/verl-agent-webshop/text/train.parquet \
    data.val_files=$DATA_HOME/data/verl-agent-webshop/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path=$MODEL_PATH \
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
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.actor.paw.enabled=True \
    actor_rollout_ref.actor.paw.selection_ratio=$PAW_SELECTION_RATIO \
    actor_rollout_ref.actor.paw.loss_type=cmae \
    actor_rollout_ref.actor.paw.cmae_threshold=$cmae_threshold \
    actor_rollout_ref.actor.paw.loss_coefficient=1.0 \
    actor_rollout_ref.actor.paw.reward_adaptive=$reward_adaptive \
    actor_rollout_ref.actor.paw.use_weight.enabled=$PAW_USE_WEIGHT \
    actor_rollout_ref.actor.paw.use_weight.trajectory_logging.enabled="${PAW_TRAJ_LOG_ENABLED:-True}" \
    actor_rollout_ref.actor.paw.use_weight.trajectory_logging.every_n_task_updates="${PAW_TRAJ_LOG_FREQ:-10}" \
    actor_rollout_ref.actor.paw.use_weight.trajectory_logging.num_trajectories="${PAW_TRAJ_LOG_N:-4}" \
    actor_rollout_ref.actor.paw.use_weight.weight_mode=$PAW_WEIGHT_MODE \
    actor_rollout_ref.actor.paw.use_weight.loss_form=$PAW_LOSS_FORM \
    actor_rollout_ref.actor.paw.use_weight.w_amp=$PAW_W_AMP \
    actor_rollout_ref.actor.paw.use_weight.mass_norm=$PAW_MASS_NORM \
    actor_rollout_ref.actor.paw.use_weight.min_segments=$PAW_MIN_SEGMENTS \
    actor_rollout_ref.actor.paw.use_weight.q_min=$PAW_Q_MIN \
    actor_rollout_ref.actor.paw.use_weight.beta_max=$PAW_BETA_MAX \
    actor_rollout_ref.actor.paw.use_weight.warmup_ratio=$PAW_USE_WARMUP \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    env.env_name=Webshop \
    env.seed=0 \
    env.max_steps=15 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    env.webshop.envs_per_worker=$envs_per_worker \
    env.webshop.fix_goal_split=$FIX_GOAL_SPLIT \
    +env.resources_per_worker.runtime_env.conda=verl-agent-webshop \
    trainer.critic_warmup=0 \
    ray_init.num_cpus=${RAY_NUM_CPUS:-32} \
    trainer.logger='["swanlab"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.temp_save_freq=5 \
    trainer.max_actor_ckpt_to_keep=5 \
    trainer.test_freq=10 \
    trainer.total_epochs=260 \
    trainer.ray_wait_register_center_timeout=1800 \
    trainer.val_before_train=False $@
