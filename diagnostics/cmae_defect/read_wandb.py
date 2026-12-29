"""Best-effort import of existing WandB history; never starts training."""
from __future__ import annotations

import csv
import os
from pathlib import Path


METRIC_HINTS = ("success", "entropy", "length", "pg_loss", "world_model", "paw_use", "grad")


def fetch_history(output_csv: Path, project: str = "verl_agent_alfworld_qwen2.5_1.5b", entity: str | None = None,
                  run_names: list[str] | None = None) -> int:
    try:
        import wandb
    except Exception as exc:
        print(f"[wandb] unavailable: {exc}")
        return 0
    try:
        api = wandb.Api()
        path = f"{entity}/{project}" if entity else project
        runs = list(api.runs(path))
    except Exception as exc:
        print(f"[wandb] history unavailable: {exc}")
        return 0
    selected = []
    for run in runs:
        if run_names and run.name not in run_names and run.id not in run_names:
            continue
        selected.append(run)
    if not selected:
        selected = runs
    records = []
    for run in selected:
        try:
            for row in run.scan_history():
                keys = [k for k in row if any(h in str(k).lower() for h in METRIC_HINTS)]
                if keys:
                    records.append({"run": run.name or run.id, "run_id": run.id, **{k: row[k] for k in keys}})
        except Exception as exc:
            print(f"[wandb] skipped {run.id}: {exc}")
    if not records:
        return 0
    fields = sorted({key for row in records for key in row})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    return len(records)

