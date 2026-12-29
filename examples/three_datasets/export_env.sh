#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
D="$PWD/examples/three_datasets"
B="$D/var/bundle"
base=${CONDA_BASE:-$HOME/miniconda3}
mkdir -p "$B" "$D/locks" "$D/var/"{tools,tmp,cache}
export TMPDIR="$D/var/tmp" PIP_CACHE_DIR="$D/var/cache/pip"
export PYTHONPATH="$D/var/tools"
if [[ ${1:-} == pack && ! -d $PYTHONPATH/conda_pack ]]; then
    "$base/bin/python" -m pip install --target "$PYTHONPATH" conda-pack==0.8.1
fi
for env in paw310 verl-agent-webshop; do
    prefix="$base/envs/$env"
    "$prefix/bin/python" -I "$D/inventory.py" "$D/locks/$env.explicit" > "$D/locks/$env.txt"
    [[ ${1:-} == pack ]] || continue
    if [[ ! -s $B/$env.tar.gz ]]; then
        "$base/bin/python" -m conda_pack.cli -p "$prefix" -o "$B/$env.partial.tar.gz" \
            --ignore-editable-packages --ignore-missing-files --force --compress-level 1 -j 4 \
            --exclude '*.pyc' --exclude '*/__pycache__/*'
        mv "$B/$env.partial.tar.gz" "$B/$env.tar.gz"
    fi
done
[[ ${1:-} == pack ]] || exit 0
tar -czf "$B/faiss.tar.gz" -C .runtime faiss-gpu-cu12
cd "$B"
sha256sum paw310.tar.gz verl-agent-webshop.tar.gz faiss.tar.gz > "$D/locks/env.sha256"
