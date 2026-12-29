#!/usr/bin/env bash
# Usage: bash run_search_paw_qwen2.5_1.5b.sh [vllm] [Hydra overrides...]
set -e
set +x
script=$(realpath "$0")
cd "$(dirname "$script")/../../.."
if [[ ${1:-} != --worker ]]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)_$$
    PROJECT_NAME=verl_agent_search_qwen2.5_1.5b
    EXPERIMENT_NAME="grpo_paw_search_cmae0.2_selector${PAW_SELECTION_RATIO:-0.75}_${TIMESTAMP}"
    OUTPUT_DIR="$PWD/outputs/$PROJECT_NAME/$EXPERIMENT_NAME"
    export TIMESTAMP PROJECT_NAME EXPERIMENT_NAME OUTPUT_DIR
    mkdir -p "$OUTPUT_DIR"
    echo "$$" >"$OUTPUT_DIR/pid"
    exec > >(tee -i "$OUTPUT_DIR/train.log") 2>&1
else
    shift
fi
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}
GPU_RESERVE_PERCENT=${GPU_RESERVE_PERCENT:-90}
config_only=false
for arg in "$@"; do
    case "$arg" in --cfg|--cfg=*|--help|-h|--info|--info=*) config_only=true ;; esac
done
if [[ $config_only == false && $GPU_RESERVE_PERCENT != 0 && -z ${VERL_GPU_RESERVATION_SOCKET:-} ]]; then
    exec python3 verl/utils/gpu_reservation.py reserve "$GPU_RESERVE_PERCENT" bash "$script" --worker "$@"
fi
ENGINE=vllm
if [[ $# -gt 0 && $1 != *=* && $1 != -* ]]; then
    ENGINE=$1
    shift
fi
ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true
source "$(dirname "$script")/../setup_tmpdir.sh"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/tmp/$USER/swanlog}
mkdir -p "$SWANLAB_LOG_DIR"

IFS=, read -ra train_gpus <<< "$CUDA_VISIBLE_DEVICES"
MODEL_PATH="${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}/Qwen2.5-1.5B-Instruct"
TRAIN_DATA=data/searchR1_processed_direct/train.parquet
VAL_DATA=data/searchR1_processed_direct/test.parquet
# Uncomment to keep the FAISS index in host memory.
# SEARCH_INDEX_MODE=${SEARCH_INDEX_MODE:-cpu}
SEARCH_INDEX_MODE=${SEARCH_INDEX_MODE:-shared_gpu}
faiss_args=(--faiss_gpu)
retriever_env=()
case "$SEARCH_INDEX_MODE" in
    dedicated_gpu) retriever_gpus=${RETRIEVER_GPUS:-6,7} ;;
    shared_gpu) retriever_gpus=$CUDA_VISIBLE_DEVICES ;;
    cpu)
        retriever_gpus=${train_gpus[0]}
        faiss_args=(--batch_cpu_requests)
        retriever_env=(OMP_NUM_THREADS="${SEARCH_CPU_THREADS:-32}" OPENBLAS_NUM_THREADS="${SEARCH_CPU_THREADS:-32}")
        if [[ -f ${CONDA_PREFIX:-}/lib/libopenblas.so.0 ]]; then
            retriever_env+=(LD_PRELOAD="$CONDA_PREFIX/lib/libopenblas.so.0${LD_PRELOAD:+:$LD_PRELOAD}")
        fi
        ;;
    *) echo "Unknown SEARCH_INDEX_MODE: $SEARCH_INDEX_MODE" >&2; exit 1 ;;
esac
local_url="http://127.0.0.1:${SEARCH_PORT:-5050}"
SEARCH_URL=${SEARCH_URL:-$local_url/retrieve}
retriever_pid=
trainer_pid=
cleanup() {
    if [[ -n $trainer_pid ]]; then kill "$trainer_pid" 2>/dev/null || true; wait "$trainer_pid" 2>/dev/null || true; fi
    if [[ -n $retriever_pid ]]; then kill "$retriever_pid" 2>/dev/null || true; wait "$retriever_pid" 2>/dev/null || true; fi
    rm -r -- "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

probe() {
    curl -fsS --max-time 60 -H 'Content-Type: application/json' \
        -d '{"query":"Who won the first Nobel Prize in Physics?","topk":3,"return_scores":true}' "$SEARCH_URL" |
        python3 -c 'import json, sys; hits = json.load(sys.stdin)["result"][0]; assert len(hits) == 3 and all(h["document"]["contents"] for h in hits)'
}
if [[ $config_only == false ]] && { [[ $SEARCH_INDEX_MODE != dedicated_gpu ]] || ! probe >/dev/null 2>&1; }; then
    if [[ $SEARCH_URL != "$local_url/retrieve" ]]; then
        echo "Retriever unavailable at $SEARCH_URL" >&2
        exit 1
    fi
    for gpu in "${train_gpus[@]}"; do
        if [[ $SEARCH_INDEX_MODE == dedicated_gpu && ,$retriever_gpus, == *,"$gpu",* ]]; then
            echo "Training and retrieval both requested GPU $gpu" >&2
            exit 1
        fi
    done
    if curl -sS --max-time 3 "$local_url/openapi.json" >/dev/null 2>&1; then
        echo "Port ${SEARCH_PORT:-5050} is occupied; select another SEARCH_PORT" >&2
        exit 1
    fi
    echo "FAISS mode=$SEARCH_INDEX_MODE retriever GPUs=$retriever_gpus training GPUs=$CUDA_VISIBLE_DEVICES"
    if [[ $SEARCH_INDEX_MODE != dedicated_gpu && -n ${VERL_GPU_RESERVATION_SOCKET:-} ]]; then
        retriever_env+=(SEARCH_GPU_RESERVATION_SOCKET="$VERL_GPU_RESERVATION_SOCKET")
    fi
    CUDA_VISIBLE_DEVICES="$retriever_gpus" HF_DATASETS_CACHE="$PWD/data/searchR1/arrow-cache" HF_HUB_OFFLINE=1 \
        env "${retriever_env[@]}" python3 -u examples/search/retriever/retrieval_server.py \
        --index_path data/searchR1/e5_Flat.index --corpus_path data/searchR1/wiki-18.jsonl \
        --retriever_model data/searchR1/e5-base-v2 --retriever_name e5 "${faiss_args[@]}" --topk 3 --port "${SEARCH_PORT:-5050}" \
        >"$OUTPUT_DIR/retriever.log" 2>&1 &
    retriever_pid=$!
    echo "$retriever_pid" >"$OUTPUT_DIR/retriever.pid"
    until curl -fsS --max-time 5 "$local_url/openapi.json" >/dev/null 2>&1; do
        kill -0 "$retriever_pid" || { tail "$OUTPUT_DIR/retriever.log"; exit 1; }
        sleep 5
    done
    probe
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=256 \
    data.val_batch_size=512 \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=512 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    actor_rollout_ref.actor.paw.enabled=True \
    actor_rollout_ref.actor.paw.selection_ratio=${PAW_SELECTION_RATIO:-0.75} \
    actor_rollout_ref.actor.paw.loss_type=cmae \
    actor_rollout_ref.actor.paw.cmae_threshold=0.2 \
    actor_rollout_ref.actor.paw.loss_coefficient=1.0 \
    actor_rollout_ref.actor.paw.reward_adaptive=True \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    env.env_name=search \
    env.seed=0 \
    env.max_steps=4 \
    env.rollout.n=5 \
    env.history_length=4 \
    env.search.search_url="$SEARCH_URL" \
    env.resources_per_worker.num_cpus=0.1 \
    trainer.critic_warmup=0 \
    ray_init.num_cpus=${RAY_NUM_CPUS:-32} \
    trainer.logger='["swanlab"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=${#train_gpus[@]} \
    trainer.max_actor_ckpt_to_keep=5 \
    trainer.ray_wait_register_center_timeout=1800 \
    trainer.default_local_dir="$OUTPUT_DIR/checkpoints" \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.temp_save_freq=25 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=210 \
    trainer.val_before_train=False "$@" &
trainer_pid=$!
wait "$trainer_pid"
trainer_pid=
