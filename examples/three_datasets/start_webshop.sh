# Keep Linux socket paths short while storing Ray sessions inside the project.
if [[ -d /proc/$$/fd ]]; then
    exec {ray_tmp_fd}<"$TMPDIR"
    export RAY_TMPDIR="/proc/$$/fd/$ray_tmp_fd"
fi

start_webshop() {
    local root="$PWD/examples/three_datasets"
    local index="$PWD/agent_system/environments/env_package/webshop/webshop/search_engine/indexes"
    local env_name=${WEBSHOP_CONDA_ENV:-verl-agent-webshop}
    local prefix="${CONDA_PREFIX:-$(dirname "$(dirname "$(command -v python3)")")}"
    local worker="${WEBSHOP_PYTHON:-$(dirname "$prefix")/$env_name/bin/python}"
    local java_home="$(dirname "$(dirname "$worker")")/lib/jvm"
    local gpu=${WEBSHOP_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}
    local port_file="$TMPDIR/webshop.port"
    local cache="$root/var/webshop"
    mkdir -p "$cache"
    if [[ ! -x $worker ]]; then
        echo "Set WEBSHOP_PYTHON to the WebShop interpreter" >&2
        return 1
    fi
    if [[ ! -d $java_home ]]; then
        java_home=${JAVA_HOME:-}
    fi
    local key
    key=$(sha256sum "$index"/segments_* "$root/export_webshop.py" | sha256sum)
    local file="$cache/${key%% *}.json"
    if [[ ! -s $file ]]; then
        JAVA_HOME="$java_home" JAVA_TOOL_OPTIONS="-Xmx2g -Djava.io.tmpdir=$TMPDIR" \
            "$worker" "$root/export_webshop.py" "$index" "$TMPDIR/catalog.json"
        mv "$TMPDIR/catalog.json" "$file"
    fi
    CUDA_VISIBLE_DEVICES="$gpu" python3 -u "$root/webshop_gpu.py" "$file" "$port_file" \
        >"$OUTPUT_DIR/webshop_gpu.log" 2>&1 &
    webshop_pid=$!
    until [[ -s $port_file ]]; do
        kill -0 "$webshop_pid" 2>/dev/null || { tail "$OUTPUT_DIR/webshop_gpu.log" >&2; return 1; }
        sleep 1
    done
    local port
    port=$(<"$port_file")
    WEBSHOP_RUNTIME_ARGS+=("++env.mixed.tasks.webshop.env.resources_per_worker.runtime_env.env_vars.WEBSHOP_GPU_PORT='$port'")
    echo "[launcher] WebShop GPU=$gpu port=$port"
}
