#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/paths.sh"
cd "$ROOT"
B="$RUN_ROOT/bundle"
if [[ ${1:-online} == pack ]]; then
    (cd "$B" && sha256sum -c "$D/locks/env.sha256")
    for name in paw310 verl-agent-webshop; do
        dest="$CONDA_ENVS_PATH/$name"
        mkdir "$dest"
        tar -xzf "$B/$name.tar.gz" -C "$dest"
        "$dest/bin/python" "$dest/bin/conda-unpack"
        for path in "$dest"/lib/python*/site-packages/__editable__*{skyrl_gym,verl}*.pth; do
            [[ ! -f $path ]] || mv "$path" "$path.disabled"
        done
    done
    tar -xzf "$B/faiss.tar.gz" -C "$RUN_ROOT/runtime"
    exit 0
fi
mamba="$RUN_ROOT/tools/bin/micromamba"
if [[ ! -x $mamba ]]; then
    curl -fLsS --retry 5 https://micro.mamba.pm/api/micromamba/linux-64/2.3.3 -o "$TMPDIR/mamba.tar.bz2"
    printf 'e7274528ceb9c20d048a428d6c22d7e02e268f8ffb762c4c365422347c8b8ba2  %s\n' "$TMPDIR/mamba.tar.bz2" | sha256sum -c -
    tar -xjf "$TMPDIR/mamba.tar.bz2" -C "$RUN_ROOT/tools" bin/micromamba
fi
for name in paw310 verl-agent-webshop; do
    dest="$CONDA_ENVS_PATH/$name"
    if [[ ! -f $dest/conda-meta/history ]]; then
        "$mamba" create -y -p "$dest" -f "$D/locks/$name.explicit"
    fi
    py="$dest/bin/python"
    export PATH="$dest/bin:$PATH" CONDA_PREFIX="$dest"
    pip=("$py" -m pip install --no-deps --retries 5 --timeout 120)
    awk '$1=="python" && $2 !~ /^(faiss|flash_attn|vllm|skyrl-gym|verl|en-core-web-lg|en-core-web-sm|torch|torchvision)$/ {print $2 "==" $3}' \
        "$D/locks/$name.txt" > "$RUN_ROOT/locks/$name.pip"
    "${pip[@]}" -r "$RUN_ROOT/locks/$name.pip"
    if [[ $name == paw310 ]]; then
        "${pip[@]}" --index-url https://download.pytorch.org/whl/cu129 torch==2.8.0+cu129 torchvision==0.23.0+cu129
        wheel=faiss-1.14.1-py3-none-linux_x86_64.whl
        printf '439579b1ec9aac9453a288f85a18236062cda27fc80313af8db52cfd1c3ea142  %s\n' "$D/locks/$wheel" | sha256sum -c -
        "${pip[@]}" "$D/locks/$wheel"
        "${pip[@]}" "https://github.com/vllm-project/vllm/releases/download/v0.11.0/vllm-0.11.0%2Bcu129-cp38-abi3-manylinux1_x86_64.whl#sha256=8e223c3a00eccfbc5de26fe55c7b05b9affbee1ecc2a63ca3c13bb17c1e6bbf1"
        "${pip[@]}" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl#sha256=7aa420a0f6a7fb0a75d3d4f62f7e3a41b51dba7f1fee0defaed051c5465ccb32"
        "${pip[@]}" --no-build-isolation -e "$ROOT" -e "$ROOT/agent_system/environments/env_package/search/third_party"
        if [[ ! -e $SEARCH_FAISS_DIR/faiss/__init__.py ]]; then
            "${pip[@]}" --target "$SEARCH_FAISS_DIR" faiss-gpu-cu12==1.14.1.post1
        fi
    else
        "${pip[@]}" torch==2.6.0
        for size in lg sm; do
            model="en_core_web_$size"
            "${pip[@]}" "https://github.com/explosion/spacy-models/releases/download/$model-3.7.1/$model-3.7.1-py3-none-any.whl"
        done
    fi
done
