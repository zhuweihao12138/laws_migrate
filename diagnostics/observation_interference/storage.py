"""Atomic output units and configuration identity for safe, explicit resume."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def identity(config):
    # collect_probe only controls an optional held-out cache; it does not alter compute batches.
    ignored = {"stage", "resume", "dry_run", "gpus", "output_dir", "selected_models", "collect_probe"}
    payload = {key: value for key, value in config.items() if key not in ignored}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def initialize_output(config):
    out = Path(config["output_dir"])
    path = out / "manifest.json"
    digest = identity(config)
    starts_experiment = config["stage"] not in {"report", "preflight"}
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["config_sha256"] != digest:
            raise ValueError("Output configuration differs. Use a new --output-dir; do not mix experiments.")
        if not config["resume"] and starts_experiment and previous.get("started", True):
            raise ValueError("Output already exists. Pass --resume or use a new --output-dir.")
        if starts_experiment and not previous.get("started", True):
            previous.update(started=True)
            atomic_json(path, previous)
    else:
        atomic_json(path, {"schema_version": 1, "config_sha256": digest, "config": config,
                           "started": starts_experiment,
                           "repetitions_are": "independent rollout samples, not training seeds"})
    (out / "logs").mkdir(exist_ok=True)
    return out
