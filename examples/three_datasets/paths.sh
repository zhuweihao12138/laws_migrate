# Source from Bash before starting Python or downloading files.
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$D/../.." && pwd)
export RUN_ROOT="$D/var"
export HOME="$RUN_ROOT/home" XDG_CACHE_HOME="$RUN_ROOT/cache" XDG_CONFIG_HOME="$RUN_ROOT/config" XDG_DATA_HOME="$RUN_ROOT/share"
export TMPDIR="$RUN_ROOT/tmp" TMP="$RUN_ROOT/tmp" TEMP="$RUN_ROOT/tmp"
export CONDA_PKGS_DIRS="$RUN_ROOT/pkgs" CONDA_ENVS_PATH="$RUN_ROOT/envs" MAMBA_ROOT_PREFIX="$RUN_ROOT/mamba"
export HF_HOME="$XDG_CACHE_HOME/hf" HF_DATASETS_CACHE="$XDG_CACHE_HOME/datasets" TORCH_HOME="$XDG_CACHE_HOME/torch"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pyc"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export DATA_HOME="$RUN_ROOT/data" ALFWORLD_DATA="$RUN_ROOT/data/alfworld"
export MODEL_PATH=${MODEL_PATH:-"$RUN_ROOT/models/Qwen2.5-1.5B-Instruct"}
export SEARCH_ASSETS_DIR=${SEARCH_ASSETS_DIR:-"$DATA_HOME/searchR1"}
export SEARCH_INDEX_PATH=${SEARCH_INDEX_PATH:-"$SEARCH_ASSETS_DIR/e5_Flat.index"}
export SEARCH_TRAIN_DATA=${SEARCH_TRAIN_DATA:-"$DATA_HOME/searchR1_processed_direct/train.parquet"}
export SEARCH_VAL_DATA=${SEARCH_VAL_DATA:-"$DATA_HOME/searchR1_processed_direct/test.parquet"}
export SEARCH_FAISS_DIR=${SEARCH_FAISS_DIR:-"$RUN_ROOT/runtime/faiss-gpu-cu12"}
PAW="$CONDA_ENVS_PATH/paw310"
WEB="$CONDA_ENVS_PATH/verl-agent-webshop"
SITE="$ROOT/agent_system/environments/env_package/webshop/webshop"
export WEBSHOP_PYTHON=${WEBSHOP_PYTHON:-"$WEB/bin/python"}
export JAVA_HOME="$WEB/lib/jvm"
export PYTHONPATH="$ROOT:$ROOT/agent_system/environments/env_package/search/third_party"
if [[ -x $PAW/bin/python ]]; then
    export PATH="$PAW/bin:$PATH" CONDA_PREFIX="$PAW"
fi
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$RUN_ROOT"/{tools,bundle,envs,runtime,locks}
