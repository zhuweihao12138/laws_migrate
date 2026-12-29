#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/paths.sh"
cd "$ROOT"

preflight() {
    [[ $(uname -sm) == "Linux x86_64" && $ROOT != *" "* ]] || {
        echo "Use Linux x86_64 and a path without spaces" >&2
        exit 1
    }
    for tool in curl tar bzip2 sha256sum gcc g++ make cmake git nvidia-smi; do
        command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
    done
    nvidia-smi --query-gpu=index,name,driver_version,memory.free --format=csv
    df -h "$RUN_ROOT"
    if (( $(df -Pk "$RUN_ROOT" | awk 'END {print $4}') < 250*1024*1024 )); then
        echo "Less than 250 GiB free. Check space before downloading the full dataset." >&2
    fi
}

webshop() {
    mkdir -p "$SITE/data"
    while read -r filename id digest; do
        file="$SITE/data/$filename.json"
        if [[ ! -s $file ]]; then
            "$WEBSHOP_PYTHON" -m gdown --continue "https://drive.google.com/uc?id=$id" -O "$file.part"
            printf '%s  %s\n' "$digest" "$file.part" | sha256sum -c -
            mv "$file.part" "$file"
        fi
        printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
    done < "$D/locks/webshop.tsv"
    if ! compgen -G "$SITE/search_engine/indexes/segments_*" >/dev/null; then
        (
            cd "$SITE/search_engine"
            mkdir -p resources{,_100,_1k,_100k}
            export PATH="$WEB/bin:$JAVA_HOME/bin:$PATH" JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$TMPDIR -Xmx3g"
            "$WEBSHOP_PYTHON" convert_product_file_format.py
            "$WEBSHOP_PYTHON" -m pyserini.index.lucene --collection JsonCollection --input resources \
                --index indexes --generator DefaultLuceneDocumentGenerator --threads 1 \
                --storePositions --storeDocvectors --storeRaw
        )
    fi
}

prepare_data() {
    if [[ ! -f $ALFWORLD_DATA/.ready ]]; then
        "$PAW/bin/alfworld-download" --data-dir "$ALFWORLD_DATA"
        touch "$ALFWORLD_DATA/.ready"
    fi
    webshop
    "$PAW/bin/python" "$D/download.py"
    for task in alfworld webshop; do
        val=128
        if [[ $task == webshop ]]; then val=256; fi
        "$PAW/bin/python" -m examples.data_preprocess.prepare --mode text --env_placeholder \
            --train_data_size 2 --val_data_size "$val" --local_dir "$DATA_HOME/data/verl-agent-mixed/$task"
    done
}

case ${1:-all} in
    preflight) preflight ;;
    env) bash "$D/install_env.sh" "${2:-online}" ;;
    data) prepare_data ;;
    webshop) webshop ;;
    verify) bash "$D/verify.sh" ;;
    all)
        preflight
        bash "$D/install_env.sh" "${2:-online}"
        source "$D/paths.sh"
        prepare_data
        bash "$D/verify.sh"
        ;;
    *) echo "Usage: setup.sh [preflight|env|webshop|data|verify|all] [online|pack]" >&2; exit 2 ;;
esac
