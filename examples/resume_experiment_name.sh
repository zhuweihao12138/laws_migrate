#!/usr/bin/env bash
set -eu

checkpoint=$(realpath -m -- "$1")
step_dir=${checkpoint##*/}
if [[ ! $step_dir =~ ^global_step_([0-9]+)$ ]]; then
    echo "Expected a global_step_<number> checkpoint: $1" >&2
    exit 2
fi
step=${BASH_REMATCH[1]}
experiment_dir=${checkpoint%/*}
# Older runs stored checkpoints under <experiment>/[<timestamp>/]checkpoints/.
if [[ ${experiment_dir##*/} == checkpoints ]]; then
    experiment_dir=${experiment_dir%/*}
    if [[ ${experiment_dir##*/} =~ ^[0-9]{8}_[0-9]{6}$ ]]; then
        experiment_dir=${experiment_dir%/*}
    fi
fi
original=$(sed -E 's/_resume_?[0-9]+(_.*)?$//' <<< "${experiment_dir##*/}")
printf '%s_resume_%s\n' "$original" "$step"
