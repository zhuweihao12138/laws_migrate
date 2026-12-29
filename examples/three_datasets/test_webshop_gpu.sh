#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mkdir -p examples/three_datasets/var
OUTPUT_DIR=$(mktemp -d "$PWD/examples/three_datasets/var/check.XXXXXXXX")
export TMPDIR="$OUTPUT_DIR"
source examples/three_datasets/start_webshop.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export WEBSHOP_PYTHON=${WEBSHOP_PYTHON:-"$CONDA_PREFIX/../verl-agent-webshop/bin/python"}
trap 'if [[ -n $webshop_pid ]]; then kill "$webshop_pid" || true; wait "$webshop_pid" || true; fi' EXIT
start_webshop
export JAVA_HOME="$(dirname "$(dirname "$WEBSHOP_PYTHON")")/lib/jvm"
export JAVA_TOOL_OPTIONS="-Xmx2g -Djava.io.tmpdir=$TMPDIR"
export PYTHONPATH="$PWD/agent_system/environments/env_package/webshop/webshop${PYTHONPATH:+:$PYTHONPATH}"
WEBSHOP_GPU_PORT=$(<"$TMPDIR/webshop.port") "$WEBSHOP_PYTHON" - <<'PY'
import os
from web_agent_site.engine.engine import GPUProductSearch, init_search_engine

gpu = init_search_engine()
assert isinstance(gpu, GPUProductSearch)
del os.environ["WEBSHOP_GPU_PORT"]
cpu = init_search_engine()
for query in ["shoes", "red cotton shirt", "rubber sole shoes", "black", "zzzxxyqq"]:
    expected = [hit.docid for hit in cpu.search(query, k=50)]
    assert gpu.search(query) == expected, query
    print(query, len(expected))
PY
