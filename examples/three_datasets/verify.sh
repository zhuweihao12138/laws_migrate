#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/paths.sh"
cd "$ROOT"

verify_faiss() {
    (
        ulimit -c 0
        export CUDA_VISIBLE_DEVICES=${RETRIEVER_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1}}
        "$PAW/bin/python" -u "$D/verify_faiss.py"
    )
}

if [[ ${1:-} == faiss ]]; then
    verify_faiss
    exit 0
fi

if [[ ${1:-} == smoke ]]; then
    verify_faiss
    export TEST_FREQ=2 SAVE_FREQ=2 TEMP_SAVE_FREQ=-1 GRADIENT_DIAGNOSTICS_INTERVAL=2
    export PROJECT_NAME=migration_smoke
    export ALFWORLD_VAL_DATA_SIZE=8 ALFWORLD_VAL_BATCH_SIZE=8 WEBSHOP_VAL_DATA_SIZE=16 WEBSHOP_VAL_BATCH_SIZE=16
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
    for variant in grpo/grpo_joint gigpo/paw_use_weight_v4_joint; do
        algo=${variant%/*}
        method=${variant#*/}
        script="$D/${algo}_trainer/$method/run_alfworld_webshop_search_${method}_qwen2.5_1.5b"
        export EXPERIMENT_NAME="${algo}_$(date +%s)_$$"
        base="$RUN_ROOT/checkpoints/$PROJECT_NAME/$EXPERIMENT_NAME"
        args=('trainer.logger=[console]' trainer.val_before_train=False)
        bash "$script.sh" "${args[@]}" trainer.total_training_steps=2
        RESUME_CKPT="$base/global_step_2" bash "${script}_resume.sh" "${args[@]}" trainer.total_training_steps=3
        test -s "$base/global_step_3/mixed_state.pt"
    done
    exit 0
fi

for name in paw310 verl-agent-webshop; do
    "$CONDA_ENVS_PATH/$name/bin/python" -I "$D/inventory.py" > "$RUN_ROOT/locks/$name.txt"
    diff -u "$D/locks/$name.txt" "$RUN_ROOT/locks/$name.txt"
done
"$PAW/bin/python" - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq
import torch
import flash_attn
import ray
import vllm
import verl
import skyrl_gym
from fast_downward.interface import load_lib

assert torch.cuda.is_available()
load_lib()
for name, rows in (("SEARCH_TRAIN_DATA", 169615), ("SEARCH_VAL_DATA", 51713)):
    table = pq.ParquetFile(os.environ[name])
    assert table.metadata.num_rows == rows, name
    assert {"data_source", "env_kwargs", "prompt"} <= set(table.schema_arrow.names)
    print(name, table.metadata.num_rows)
assert Path(os.environ["SEARCH_INDEX_PATH"]).stat().st_size == 64559075373
assert (Path(os.environ["SEARCH_ASSETS_DIR"]) / "wiki-18.jsonl").stat().st_size == 14393573105
for folder in ("train", "valid_seen", "valid_unseen"):
    assert any((Path(os.environ["ALFWORLD_DATA"]) / "json_2.1.1" / folder).iterdir())
for filename in ("alfred.pddl", "alfred.twl2"):
    assert (Path(os.environ["ALFWORLD_DATA"]) / "logic" / filename).is_file()
for folder in (Path(os.environ["MODEL_PATH"]), Path(os.environ["SEARCH_ASSETS_DIR"]) / "e5-base-v2"):
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        assert (folder / name).stat().st_size > 0
PY
verify_faiss
bash "$D/test_webshop_gpu.sh"
echo "Migration checks passed"
