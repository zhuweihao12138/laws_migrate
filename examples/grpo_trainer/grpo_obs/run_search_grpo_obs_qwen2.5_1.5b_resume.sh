#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."

# Set this to the global_step_<number> directory, or pass RESUME_CKPT in the environment.
DEFAULT_RESUME_CKPT=""
RESUME_CKPT=${RESUME_CKPT:-$DEFAULT_RESUME_CKPT}
if [[ -z "$RESUME_CKPT" ]]; then
    echo "Set RESUME_CKPT to a global_step_<number> checkpoint directory." >&2
    exit 2
fi
export RESUME_CKPT

ENGINE=${ENGINE:-vllm}
if [[ $# -gt 0 && "$1" != *=* && "$1" != -* ]]; then
    ENGINE=$1
    shift
fi

ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHONUNBUFFERED=1
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/tmp/$USER/swanlog}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROJECT_NAME=${PROJECT_NAME:-verl_agent_search_qwen2.5_1.5b}
MODEL_PATH=${MODEL_PATH:-"${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}/Qwen2.5-1.5B-Instruct"}
TRAIN_DATA=${TRAIN_DATA:-data/searchR1_processed_direct/train.parquet}
VAL_DATA=${VAL_DATA:-data/searchR1_processed_direct/test.parquet}
GRADIENT_DIAGNOSTICS_ENABLED=${GRADIENT_DIAGNOSTICS_ENABLED:-True}
GRADIENT_DIAGNOSTICS_INTERVAL=${GRADIENT_DIAGNOSTICS_INTERVAL:-10}
export OBSERVATION_LOSS_ENABLED=${OBSERVATION_LOSS_ENABLED:-True}
export OBSERVATION_LOSS_COEFFICIENT=${OBSERVATION_LOSS_COEFFICIENT:-1}
export OBSERVATION_TOKEN_SELECTION_RATIO=${OBSERVATION_TOKEN_SELECTION_RATIO:-1}
SEARCH_PORT=${SEARCH_PORT:-5050}
LOCAL_SEARCH_URL="http://127.0.0.1:$SEARCH_PORT/retrieve"
SEARCH_URL=${SEARCH_URL:-$LOCAL_SEARCH_URL}
GPU_RESERVE_PERCENT=${GPU_RESERVE_PERCENT:-80}

CONFIG_ONLY=False
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|--help|-h|--info|--info=*) CONFIG_ONLY=True ;;
        env.search.search_url=*) SEARCH_URL=${arg#*=} ;;
    esac
done
if [[ $CONFIG_ONLY == False && $GPU_RESERVE_PERCENT != 0 && -z ${VERL_GPU_RESERVATION_SOCKET:-} ]]; then
    exec python3 verl/utils/gpu_reservation.py reserve "$GPU_RESERVE_PERCENT" \
        bash "$SCRIPT_DIR/${BASH_SOURCE[0]##*/}" "$ENGINE" "$@"
fi

RESUME_ARGS=()
if [[ -n ${RESUME_CKPT:-} ]]; then
    checkpoint=$(cd -- "$RESUME_CKPT" && pwd)
    if [[ ! ${checkpoint##*/} =~ ^global_step_[0-9]+$ || ! -d "$checkpoint/actor" ]]; then
        echo "RESUME_CKPT must point to a global_step_<number> directory containing actor/" >&2
        exit 2
    fi
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(bash examples/resume_experiment_name.sh "$checkpoint")}
    RESUME_ARGS=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint"
                 "trainer.default_local_dir=${checkpoint%/*}")
fi
method=grpo
if [[ ${OBSERVATION_LOSS_ENABLED,,} == true ]]; then
    method="grpo_obscoef${OBSERVATION_LOSS_COEFFICIENT}_obsratio${OBSERVATION_TOKEN_SELECTION_RATIO}"
fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${method}_search_${TIMESTAMP}"}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/outputs/$PROJECT_NAME/$EXPERIMENT_NAME/$TIMESTAMP"}

probe_retriever() {
    curl -fsS --max-time 60 -H 'Content-Type: application/json' \
        -d '{"query":"first Nobel Prize in Physics","topk":3,"return_scores":true}' "$1" |
        python3 -c 'import json,sys; hits=json.load(sys.stdin)["result"][0]; sys.exit(not (len(hits)==3 and all(h["document"]["contents"] for h in hits)))'
}

prepare_retriever() {
    # An explicit remote endpoint or endpoint list is managed by its owner.
    if [[ $SEARCH_URL != "$LOCAL_SEARCH_URL" ]]; then
        return
    fi
    if probe_retriever "$SEARCH_URL" >/dev/null 2>&1; then
        echo "[launcher] reusing $SEARCH_URL"
        return
    fi
    if curl -s --max-time 3 "http://127.0.0.1:$SEARCH_PORT/openapi.json" >/dev/null; then
        echo "Port $SEARCH_PORT is occupied but the retrieval probe failed." >&2
        return 1
    fi
    local assets=${SEARCH_ASSETS_DIR:-data/searchR1}
    local retriever_gpus=${RETRIEVER_GPUS:-$CUDA_VISIBLE_DEVICES}
    local faiss_args=(--faiss_gpu)
    local retriever_env=()
    if [[ -n ${SEARCH_FAISS_DIR:-} ]]; then
        retriever_env+=(PYTHONPATH="$SEARCH_FAISS_DIR${PYTHONPATH:+:$PYTHONPATH}")
    fi
    case "${SEARCH_INDEX_MODE:-shared_gpu}" in
        shared_gpu) ;;
        cpu)
            retriever_gpus=${retriever_gpus%%,*}
            faiss_args=(--batch_cpu_requests)
            retriever_env+=(OMP_NUM_THREADS="${SEARCH_CPU_THREADS:-32}" OPENBLAS_NUM_THREADS="${SEARCH_CPU_THREADS:-32}")
            if [[ -f ${CONDA_PREFIX:-}/lib/libopenblas.so.0 ]]; then
                retriever_env+=(LD_PRELOAD="$CONDA_PREFIX/lib/libopenblas.so.0${LD_PRELOAD:+:$LD_PRELOAD}")
            fi
            ;;
        *) echo "Unknown SEARCH_INDEX_MODE: $SEARCH_INDEX_MODE" >&2; return 1 ;;
    esac
    if [[ -n ${VERL_GPU_RESERVATION_SOCKET:-} ]]; then
        local gpu reserved_gpus=()
        local -a retriever_gpu_ids
        IFS=, read -ra retriever_gpu_ids <<< "$retriever_gpus"
        for gpu in "${retriever_gpu_ids[@]}"; do
            if [[ ,$CUDA_VISIBLE_DEVICES, == *",$gpu,"* ]]; then
                reserved_gpus+=("$gpu")
            fi
        done
        if [[ ${#reserved_gpus[@]} -gt 0 ]]; then
            retriever_env+=(SEARCH_GPU_RESERVATION_SOCKET="$VERL_GPU_RESERVATION_SOCKET"
                SEARCH_GPU_RESERVATION_IDS="$(IFS=,; echo "${reserved_gpus[*]}")")
        fi
    fi
    echo "[launcher] starting local retriever; log=$OUTPUT_DIR/retriever.log"
    CUDA_VISIBLE_DEVICES="$retriever_gpus" HF_DATASETS_CACHE="$assets/arrow-cache" \
        env "${retriever_env[@]}" python3 -u examples/search/retriever/retrieval_server.py \
        --index_path "${SEARCH_INDEX_PATH:-/data1/weihao/e5_Flat.index}" --corpus_path "$assets/wiki-18.jsonl" \
        --retriever_model "$assets/e5-base-v2" --retriever_name e5 "${faiss_args[@]}" --topk 3 --port "$SEARCH_PORT" \
        >"$OUTPUT_DIR/retriever.log" 2>&1 &
    retriever_pid=$!
    until curl -fsS --max-time 3 "http://127.0.0.1:$SEARCH_PORT/openapi.json" >/dev/null 2>&1; do
        kill -0 "$retriever_pid" 2>/dev/null || { tail "$OUTPUT_DIR/retriever.log" >&2; return 1; }
        sleep 3
    done
    probe_retriever "$SEARCH_URL"
}

if [[ $CONFIG_ONLY == False ]]; then
    mkdir -p -- "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"
    exec > >(tee "$OUTPUT_DIR/train.log") 2>&1
    source "$SCRIPT_DIR/../setup_tmpdir.sh"
    retriever_pid=
    cleanup() {
        if [[ -n $retriever_pid ]]; then
            kill "$retriever_pid" 2>/dev/null || true
            wait "$retriever_pid" 2>/dev/null || true
        fi
        rm -rf -- "$TMPDIR"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    prepare_retriever
    echo "[launcher] name=$EXPERIMENT_NAME diagnostics=$GRADIENT_DIAGNOSTICS_ENABLED output=$OUTPUT_DIR"
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    actor_rollout_ref.actor.observation_prediction.enabled="$OBSERVATION_LOSS_ENABLED" \
    actor_rollout_ref.actor.observation_prediction.loss_coefficient="$OBSERVATION_LOSS_COEFFICIENT" \
    actor_rollout_ref.actor.observation_prediction.token_selection_ratio="$OBSERVATION_TOKEN_SELECTION_RATIO" \
    actor_rollout_ref.actor.gradient_diagnostics.enabled="$GRADIENT_DIAGNOSTICS_ENABLED" \
    actor_rollout_ref.actor.gradient_diagnostics.interval="$GRADIENT_DIAGNOSTICS_INTERVAL" \
    actor_rollout_ref.actor.gradient_diagnostics.output_dir="$OUTPUT_DIR" \
    actor_rollout_ref.actor.paw.enabled=False \
    actor_rollout_ref.actor.paw.use_weight.enabled=False \
    data.train_files="$TRAIN_DATA" data.val_files="$VAL_DATA" \
    data.train_batch_size=256 data.val_batch_size=512 \
    data.max_prompt_length=4096 data.max_response_length=512 \
    data.filter_overlong_prompts=True data.truncation=left data.return_raw_chat=True data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=512 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="$ENGINE" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_MEMORY_UTILIZATION:-0.4}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    env.env_name=search env.seed=0 env.max_steps=4 env.rollout.n=5 env.history_length=4 \
    env.search.search_url="$SEARCH_URL" env.resources_per_worker.num_cpus=0.1 \
    trainer.critic_warmup=0 ray_init.num_cpus="${RAY_NUM_CPUS:-32}" \
    trainer.logger='["swanlab"]' trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" trainer.n_gpus_per_node=2 trainer.nnodes=1 \
    trainer.save_freq=10 trainer.temp_save_freq=5 trainer.max_actor_ckpt_to_keep=5 \
    trainer.test_freq=50 trainer.total_epochs=1 trainer.total_training_steps=210 \
    trainer.ray_wait_register_center_timeout=1800 trainer.val_before_train=False \
    "${RESUME_ARGS[@]}" "$@"
