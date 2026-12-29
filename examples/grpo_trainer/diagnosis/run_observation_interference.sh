#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Number of compute batches per model/task; each task also collects one probe.
# Edit the default here or set REPLICATES in the environment. CLI flags win.
REPLICATES=${REPLICATES:-5}
# Physical GPU indices or UUIDs; exactly two GPUs are required. CLI flags win.
GPUS=${GPUS:-0,1}
exec bash "$SCRIPT_DIR/../../../diagnostics/observation_interference/run.sh" --replicates "$REPLICATES" --gpus "$GPUS" "$@"
