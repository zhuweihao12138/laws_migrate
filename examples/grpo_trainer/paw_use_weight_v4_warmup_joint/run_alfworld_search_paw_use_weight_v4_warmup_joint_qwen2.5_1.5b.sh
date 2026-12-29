#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/../../.."
ENGINE=${ENGINE:-vllm}
if [[ $# -gt 0 && "$1" != *=* && "$1" != -* ]]; then
    ENGINE=$1
    shift
fi
if [[ "$ENGINE" != vllm ]]; then
    printf 'Unsupported rollout engine %q. Run this script without an engine argument or use vllm.\n' "$ENGINE" >&2
    exit 2
fi

CONFIG_ONLY=False
SEARCH_PORT=${SEARCH_PORT:-5050}
LOCAL_SEARCH_URL="http://127.0.0.1:$SEARCH_PORT/retrieve"
SEARCH_URL=${SEARCH_URL:-$LOCAL_SEARCH_URL}
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|--help|-h|--hydra-help|--version|--info|--info=*) CONFIG_ONLY=True ;;
        env.mixed.tasks.search.env.search.search_url=*) SEARCH_URL=${arg#*=} ;;
    esac
done

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PROJECT_NAME=${PROJECT_NAME:-verl_agent_alfworld_search_qwen2.5_1.5b}
MODEL_PATH=${MODEL_PATH:-"${MODEL_HUB:-/mnt/Datasets/Opensource_pretrained_models}/Qwen2.5-1.5B-Instruct"}

# ALFWorld generates placeholder rows. By default, each batch uses all rows in its split.
ALFWORLD_DATA_DIR="${DATA_HOME:-./datasets}/data/verl-agent-mixed/alfworld"
ALFWORLD_TRAIN_DATA_SIZE=${ALFWORLD_TRAIN_DATA_SIZE:-4}
ALFWORLD_VAL_DATA_SIZE=${ALFWORLD_VAL_DATA_SIZE:-128}
ALFWORLD_TRAIN_BATCH_SIZE=${ALFWORLD_TRAIN_BATCH_SIZE:-$ALFWORLD_TRAIN_DATA_SIZE}
ALFWORLD_VAL_BATCH_SIZE=${ALFWORLD_VAL_BATCH_SIZE:-$ALFWORLD_VAL_DATA_SIZE}
ALFWORLD_ROLLOUT_N=${ALFWORLD_ROLLOUT_N:-8}
ALFWORLD_ENVS_PER_WORKER=${ALFWORLD_ENVS_PER_WORKER:-1}
ALFWORLD_VAL_ENVS_PER_WORKER=${ALFWORLD_VAL_ENVS_PER_WORKER:-4}
ALFWORLD_PPO_MINI_BATCH_SIZE=${ALFWORLD_PPO_MINI_BATCH_SIZE:-128}
ALFWORLD_PPO_MICRO_BATCH_SIZE_PER_GPU=${ALFWORLD_PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
ALFWORLD_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${ALFWORLD_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}
ALFWORLD_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${ALFWORLD_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}

# Search reads preprocessed Parquet files. Change the files to use a different dataset size.
SEARCH_TRAIN_DATA=${SEARCH_TRAIN_DATA:-${TRAIN_DATA:-data/searchR1_processed_direct/train.parquet}}
SEARCH_VAL_DATA=${SEARCH_VAL_DATA:-${VAL_DATA:-data/searchR1_processed_direct/test.parquet}}
SEARCH_TRAIN_BATCH_SIZE=${SEARCH_TRAIN_BATCH_SIZE:-64}
SEARCH_VAL_BATCH_SIZE=${SEARCH_VAL_BATCH_SIZE:-512}
SEARCH_ROLLOUT_N=${SEARCH_ROLLOUT_N:-5}
SEARCH_PPO_MINI_BATCH_SIZE=${SEARCH_PPO_MINI_BATCH_SIZE:-256}
SEARCH_PPO_MICRO_BATCH_SIZE_PER_GPU=${SEARCH_PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
SEARCH_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${SEARCH_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}
SEARCH_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${SEARCH_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-32}

# Shared rollout limits.
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-1024}

TEST_FREQ=${TEST_FREQ:-40}
SAVE_FREQ=${SAVE_FREQ:-40}
TEMP_SAVE_FREQ=${TEMP_SAVE_FREQ:-20}
GRADIENT_DIAGNOSTICS_ENABLED=${GRADIENT_DIAGNOSTICS_ENABLED:-True}
GRADIENT_DIAGNOSTICS_INTERVAL=${GRADIENT_DIAGNOSTICS_INTERVAL:-20}
PAW_WARMUP_AGENT_STEPS=${PAW_WARMUP_AGENT_STEPS:-20}
PAW_WARMUP_RAMP_STEPS=${PAW_WARMUP_RAMP_STEPS:-20}
PAW_WARMUP_START_COEFFICIENT=${PAW_WARMUP_START_COEFFICIENT:-0.0}
PAW_WARMUP_END_COEFFICIENT=${PAW_WARMUP_END_COEFFICIENT:-1.0}
GRADIENT_DIAGNOSTICS_START_STEP=${GRADIENT_DIAGNOSTICS_START_STEP:-$((PAW_WARMUP_AGENT_STEPS + 1))}
OBSERVATION_LOSS_ENABLED=${OBSERVATION_LOSS_ENABLED:-True}
OBSERVATION_LOSS_COEFFICIENT=${OBSERVATION_LOSS_COEFFICIENT:-1.0}
OBSERVATION_TOKEN_SELECTION_RATIO=${OBSERVATION_TOKEN_SELECTION_RATIO:-1.0}

# PAW v4 defaults match the ALFWorld/WebShop joint launcher.
PAW_V4_FUTURE_ACTION_COUNT=${PAW_V4_FUTURE_ACTION_COUNT:-3}
PAW_V4_INCLUDE_THINK=${PAW_V4_INCLUDE_THINK:-False}
PAW_V4_ATTENTION_LAYERS=${PAW_V4_ATTENTION_LAYERS:-'[9,11,14,16,18]'}
LAYER_NAME=${PAW_V4_ATTENTION_LAYERS//[[:space:]]/}
LAYER_NAME=${LAYER_NAME#[}
LAYER_NAME=${LAYER_NAME%]}
LAYER_NAME=${LAYER_NAME//,/-}
QUERY_NAME=action-only
if [[ ${PAW_V4_INCLUDE_THINK,,} == true ]]; then
    QUERY_NAME=think-action
fi
EXPERIMENT_PREFIX="grpo_paw_use_weight_v4_warmup_joint_alfworld_search_future${PAW_V4_FUTURE_ACTION_COUNT}_layers${LAYER_NAME}_${QUERY_NAME}"

export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHONUNBUFFERED=1
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-/tmp/$USER/swanlog}
export RAY_memory_usage_threshold=0.98

RESUME_ARGS=(trainer.resume_mode=disable)
if [[ -n ${RESUME_CKPT:-} ]]; then
    # Resolve relative checkpoint paths from the repository root.
    if ! checkpoint=$(cd -- "$RESUME_CKPT" 2>/dev/null && pwd); then
        printf 'Checkpoint directory not found: %s\n' "$RESUME_CKPT" >&2
        exit 2
    fi
    if [[ ! ${checkpoint##*/} =~ ^global_step_[0-9]+$ || -e "$checkpoint/.checkpoint_incomplete" ||
          ! -d "$checkpoint/actor" || ! -s "$checkpoint/data.pt" || ! -s "$checkpoint/mixed_state.pt" ]]; then
        printf 'Expected a complete global_step_<number> checkpoint with actor/, data.pt and mixed_state.pt: %s\n' "$checkpoint" >&2
        exit 2
    fi
    CHECKPOINT_DIR=${checkpoint%/*}
    EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(bash examples/resume_experiment_name.sh "$checkpoint")}
    RESUME_ARGS=(
        trainer.resume_mode=resume_path
        "trainer.resume_from_path=$checkpoint"
        "trainer.default_local_dir=$CHECKPOINT_DIR"
    )
fi

GPU_RESERVE_PERCENT=${GPU_RESERVE_PERCENT:-80}
if [[ $CONFIG_ONLY == False && $GPU_RESERVE_PERCENT != 0 && -z ${VERL_GPU_RESERVATION_SOCKET:-} ]]; then
    exec python3 verl/utils/gpu_reservation.py reserve "$GPU_RESERVE_PERCENT" \
        bash "$SCRIPT_DIR/${BASH_SOURCE[0]##*/}" "$ENGINE" "$@"
fi

EXPERIMENT_NAME=${EXPERIMENT_NAME:-"${EXPERIMENT_PREFIX}_${TIMESTAMP}"}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/outputs/$PROJECT_NAME/$EXPERIMENT_NAME/$TIMESTAMP"}

probe_retriever() {
    curl -fsS --max-time 60 -H 'Content-Type: application/json' \
        -d '{"query":"first Nobel Prize in Physics","topk":3,"return_scores":true}' "$1" |
        python3 -c 'import json,sys; hits=json.load(sys.stdin)["result"][0]; sys.exit(not (len(hits)==3 and all(h["document"]["contents"] for h in hits)))'
}

prepare_retriever() {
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
    local retriever_env=()
    if [[ -n ${SEARCH_FAISS_DIR:-} ]]; then
        retriever_env+=(PYTHONPATH="$SEARCH_FAISS_DIR${PYTHONPATH:+:$PYTHONPATH}")
    fi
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
        --index_path "/data1/weihao/e5_Flat.index" --corpus_path "$assets/wiki-18.jsonl" \
        --retriever_model "$assets/e5-base-v2" --retriever_name e5 --faiss_gpu --topk 3 --port "$SEARCH_PORT" \
        >"$OUTPUT_DIR/retriever.log" 2>&1 &
    retriever_pid=$!
    until curl -fsS --max-time 3 "http://127.0.0.1:$SEARCH_PORT/openapi.json" >/dev/null 2>&1; do
        kill -0 "$retriever_pid" 2>/dev/null || { tail "$OUTPUT_DIR/retriever.log" >&2; return 1; }
        sleep 3
    done
    probe_retriever "$SEARCH_URL"
}

if [[ $CONFIG_ONLY == False ]]; then
    ulimit -u unlimited 2>/dev/null || ulimit -u 262144 2>/dev/null || true
    ulimit -n 65536 2>/dev/null || true
    mkdir -p -- "$OUTPUT_DIR" "$SWANLAB_LOG_DIR"
    exec > >(tee "$OUTPUT_DIR/train.log") 2>&1
    # shellcheck disable=SC1091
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
    python3 -m examples.data_preprocess.prepare --mode text --env_placeholder \
        --train_data_size "$ALFWORLD_TRAIN_DATA_SIZE" --val_data_size "$ALFWORLD_VAL_DATA_SIZE" \
        --local_dir "$ALFWORLD_DATA_DIR"
    prepare_retriever
    if [[ -n ${RESUME_CKPT:-} ]]; then
        echo "[launcher] resume=$checkpoint checkpoints=$CHECKPOINT_DIR"
    fi
    echo "[launcher] ALFWorld/Search PAW v4 joint name=$EXPERIMENT_NAME output=$OUTPUT_DIR"
fi

python3 -m verl.trainer.main_ppo --config-name ppo_alfworld_search_joint \
    data.train_files="$ALFWORLD_DATA_DIR/text/train.parquet" \
    data.val_files="$ALFWORLD_DATA_DIR/text/test.parquet" \
    data.train_batch_size="$ALFWORLD_TRAIN_BATCH_SIZE" \
    data.val_batch_size="$ALFWORLD_VAL_BATCH_SIZE" \
    env.rollout.n="$ALFWORLD_ROLLOUT_N" \
    env.mixed.tasks.alfworld.data.val_batch_size="$ALFWORLD_VAL_BATCH_SIZE" \
    env.mixed.tasks.alfworld.env.alfworld.envs_per_worker="$ALFWORLD_ENVS_PER_WORKER" \
    env.mixed.tasks.alfworld.env.alfworld.val_envs_per_worker="$ALFWORLD_VAL_ENVS_PER_WORKER" \
    env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_mini_batch_size="$ALFWORLD_PPO_MINI_BATCH_SIZE" \
    env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$ALFWORLD_PPO_MICRO_BATCH_SIZE_PER_GPU" \
    env.mixed.tasks.alfworld.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$ALFWORLD_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    env.mixed.tasks.alfworld.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$ALFWORLD_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    env.mixed.tasks.search.data.train_files="$SEARCH_TRAIN_DATA" \
    env.mixed.tasks.search.data.val_files="$SEARCH_VAL_DATA" \
    env.mixed.tasks.search.data.train_batch_size="$SEARCH_TRAIN_BATCH_SIZE" \
    env.mixed.tasks.search.data.val_batch_size="$SEARCH_VAL_BATCH_SIZE" \
    env.mixed.tasks.search.env.rollout.n="$SEARCH_ROLLOUT_N" \
    env.mixed.tasks.search.env.search.search_url="$SEARCH_URL" \
    env.mixed.tasks.search.actor_rollout_ref.actor.ppo_mini_batch_size="$SEARCH_PPO_MINI_BATCH_SIZE" \
    env.mixed.tasks.search.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$SEARCH_PPO_MICRO_BATCH_SIZE_PER_GPU" \
    env.mixed.tasks.search.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$SEARCH_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    env.mixed.tasks.search.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$SEARCH_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$ALFWORLD_PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$ALFWORLD_PPO_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$ALFWORLD_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$ALFWORLD_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.rollout.name="$ENGINE" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$VLLM_MAX_NUM_BATCHED_TOKENS" \
    actor_rollout_ref.rollout.max_num_seqs="$VLLM_MAX_NUM_SEQS" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_GPU_MEMORY_UTILIZATION:-0.5}" \
    actor_rollout_ref.actor.gradient_diagnostics.enabled="$GRADIENT_DIAGNOSTICS_ENABLED" \
    actor_rollout_ref.actor.gradient_diagnostics.interval="$GRADIENT_DIAGNOSTICS_INTERVAL" \
    actor_rollout_ref.actor.gradient_diagnostics.start_step="$GRADIENT_DIAGNOSTICS_START_STEP" \
    actor_rollout_ref.actor.gradient_diagnostics.use_unscaled_observation_loss=True \
    actor_rollout_ref.actor.gradient_diagnostics.output_dir="$OUTPUT_DIR" \
    ray_init.num_cpus="${RAY_NUM_CPUS:-64}" \
    trainer.project_name="$PROJECT_NAME" trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.logger='["swanlab"]' \
    trainer.test_freq="$TEST_FREQ" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.temp_save_freq="$TEMP_SAVE_FREQ" \
    actor_rollout_ref.actor.observation_prediction.enabled="$OBSERVATION_LOSS_ENABLED" \
    actor_rollout_ref.actor.observation_prediction.loss_coefficient="$OBSERVATION_LOSS_COEFFICIENT" \
    actor_rollout_ref.actor.observation_prediction.token_selection_ratio="$OBSERVATION_TOKEN_SELECTION_RATIO" \
    actor_rollout_ref.actor.paw.enabled=True \
    actor_rollout_ref.actor.paw.selection_ratio=1.0 \
    actor_rollout_ref.actor.paw.loss_type=use_v4 \
    actor_rollout_ref.actor.paw.loss_coefficient="$PAW_WARMUP_END_COEFFICIENT" \
    trainer.paw_warmup.enabled=True \
    trainer.paw_warmup.agent_steps="$PAW_WARMUP_AGENT_STEPS" \
    trainer.paw_warmup.ramp_steps="$PAW_WARMUP_RAMP_STEPS" \
    trainer.paw_warmup.start_coefficient="$PAW_WARMUP_START_COEFFICIENT" \
    trainer.paw_warmup.end_coefficient="$PAW_WARMUP_END_COEFFICIENT" \
    actor_rollout_ref.actor.paw.reward_adaptive=False \
    actor_rollout_ref.actor.paw.use_weight.enabled=True \
    actor_rollout_ref.actor.paw.use_weight.method=v4 \
    actor_rollout_ref.actor.paw.use_weight.future_action_count="$PAW_V4_FUTURE_ACTION_COUNT" \
    actor_rollout_ref.actor.paw.use_weight.attention_layers="$PAW_V4_ATTENTION_LAYERS" \
    actor_rollout_ref.actor.paw.use_weight.include_think_in_query="$PAW_V4_INCLUDE_THINK" \
    "${RESUME_ARGS[@]}" "$@"
