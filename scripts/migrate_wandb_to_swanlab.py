#!/usr/bin/env python
"""Migrate historical runs from Weights & Biases to SwanLab.

The wandb Public API is used read-only here: each run's history is pulled with
``run.scan_history()`` and replayed into a new SwanLab experiment with
``swanlab.log(..., step=...)``, so the metric curves in SwanLab match the
originals. Nothing in your wandb account is modified or deleted.

Examples:
    # migrate every run of a wandb project to the swanlab cloud
    export WANDB_API_KEY=...      # or `wandb login` beforehand
    export SWANLAB_API_KEY=...
    python scripts/migrate_wandb_to_swanlab.py --entity <entity> --project <project>

    # migrate selected runs (by id or name) into an offline local dashboard
    python scripts/migrate_wandb_to_swanlab.py --entity me --project myproj \
        --runs <run_id1> <run_name2> --mode local
    swanlab watch ./swanlog_migrated

Limitations:
- Numeric metrics are replayed as curves. wandb tables (e.g.
  ``paw_use/examples``, ``val/generations``) are downloaded and replayed as
  ``swanlab.Text`` entries (one text per row, matching the format verl logs
  to swanlab during training). Images and other media cannot be replayed and
  are skipped with a per-key warning.
- Every migrated run becomes a NEW SwanLab experiment (same project /
  experiment name as in wandb); run ids and creation timestamps differ.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migrate historical runs from Weights & Biases to SwanLab (read-only w.r.t. wandb).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--entity", required=True, help="wandb entity (user or team name)")
    parser.add_argument("--project", required=True, help="wandb project name")
    parser.add_argument("--runs", nargs="*", default=None,
                        help="run ids or run names to migrate; default: all runs of the project")
    parser.add_argument("--mode", default="cloud", choices=["cloud", "local"],
                        help="swanlab mode: cloud (needs an API key) or local (offline dashboard)")
    parser.add_argument("--api-key", default=None,
                        help="swanlab API key; default: $SWANLAB_API_KEY")
    parser.add_argument("--swanlab-project", default=None,
                        help="target swanlab project name; default: same as --project")
    parser.add_argument("--logdir", default="swanlog_migrated",
                        help="local directory where swanlab writes its logs")
    return parser.parse_args()


def with_retries(fn, what: str, retries: int = 5) -> Any:
    """Run ``fn`` with backoff-retries; wandb's local service can transiently fail
    ("the service process is busy did not respond in time") when the machine is busy.
    """
    for attempt in range(retries):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if attempt == retries - 1:
                raise
            delay = 5 * 2 ** attempt
            print(f"[migrate]   WARNING: {what} failed ({type(e).__name__}); "
                  f"retrying in {delay}s ({attempt + 1}/{retries - 1})")
            time.sleep(delay)


def collect_history(run) -> Tuple[Dict[int, Dict[str, float]], Dict[int, Dict[str, dict]], Dict[str, int]]:
    """Merge a wandb run's history into per-step payloads.

    ``scan_history`` streams one row per ``wandb.log`` call and several rows can
    share the same ``_step``, so rows are merged per step. Returns:

    - ``history``: ``{step: {metric: numeric value}}``, replayed as swanlab curves.
    - ``tables``: ``{step: {key: table reference dict}}`` for wandb tables (e.g.
      ``paw_use/examples``); the reference dict points to a downloadable table JSON.
    - ``skipped``: counter of non-replayable values (images, strings, ...).
    """
    history: Dict[int, Dict[str, float]] = {}
    tables: Dict[int, Dict[str, dict]] = {}
    skipped: Dict[str, int] = {}
    for row in run.scan_history():
        step = row.get("_step")
        if step is None:
            continue
        values = history.setdefault(int(step), {})
        for key, value in row.items():
            if key.startswith("_") or value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                # Tables logged to history come back as dict references to a
                # media file ({"path": "media/table/<key>_<step>_<hash>.table.json",
                # ...}); keep them so they can be replayed as swanlab.Text.
                if isinstance(value, dict) and isinstance(value.get("path"), str) \
                        and ".table.json" in value["path"]:
                    tables.setdefault(int(step), {})[key] = value
                    continue
                skipped[key] = skipped.get(key, 0) + 1
                continue
            if isinstance(value, float) and not math.isfinite(value):
                continue  # NaN/inf would corrupt the swanlab chart
            values[key] = value
    return history, tables, skipped


def fetch_table(run, ref: dict, retries: int = 5) -> Optional[Tuple[List[str], List[list]]]:
    """Download one wandb table JSON referenced by a history row and parse it.

    wandb's local service intermittently replies "busy" under load, so the
    download is retried with backoff. Returns ``(columns, data)`` or None when
    the table cannot be fetched or parsed.
    """
    path = ref.get("path")
    if not path:
        return None
    with tempfile.TemporaryDirectory(prefix="wandb_tables_") as tmpdir:
        for attempt in range(retries):
            try:
                run.file(path).download(root=tmpdir, exist_ok=True)
                with open(os.path.join(tmpdir, path)) as f:
                    table = json.load(f)
                columns, data = table.get("columns"), table.get("data")
                if isinstance(columns, list) and isinstance(data, list):
                    return columns, data
                print(f"[migrate]   WARNING: unexpected table format in '{path}'")
                return None
            except Exception as e:
                if attempt == retries - 1:
                    print(f"[migrate]   WARNING: failed to fetch table '{path}': {e!r}")
                    return None
                time.sleep(3 * 2 ** attempt)
    return None


def tables_to_texts(columns: List[str], data: List[list]) -> List[Any]:
    """Convert one wandb table into ``swanlab.Text`` entries, one text per row.

    The per-row format matches what verl's trainer logs to swanlab during
    training (``_log_paw_use_examples`` in ray_trainer.py).
    """
    import swanlab

    return [
        swanlab.Text("\n".join(f"{c}: {v}" for c, v in zip(columns, row)), caption=f"example {i + 1}")
        for i, row in enumerate(data)
    ]


def resolve_runs(api, entity: str, project: str, requested: Optional[List[str]]) -> List:
    """Resolve ``--runs`` entries (ids first, then names); default: all runs of the project."""
    if not requested:
        return list(api.runs(f"{entity}/{project}"))

    all_runs = None
    resolved = []
    for item in requested:
        try:
            resolved.append(api.run(f"{entity}/{project}/{item}"))
            continue
        except Exception:
            pass  # not a run id; fall through and try to match by name
        if all_runs is None:
            all_runs = list(api.runs(f"{entity}/{project}"))
        matches = [run for run in all_runs if run.name == item]
        if matches:
            resolved.extend(matches)
        else:
            print(f"[migrate] WARNING: run '{item}' not found (tried as id and name), skipping")
    return resolved


def migrate_run(run, args: argparse.Namespace, swanlab_project: str) -> int:
    """Replay one wandb run into a new swanlab experiment. Returns the number of migrated steps."""
    import swanlab

    history, tables, skipped = with_retries(lambda: collect_history(run), "scan_history")
    n_points = sum(len(values) for values in history.values())
    n_tables = sum(len(refs) for refs in tables.values())
    print(f"[migrate]   {len(history)} steps / {n_points} metric points / {n_tables} table(s)")

    config: Dict[str, Any] = {"wandb_run_id": run.id, "wandb_url": run.url, **dict(run.config or {})}
    swanlab.init(
        project=swanlab_project,
        experiment_name=run.name or run.id,
        config={"FRAMEWORK": "verl", **config},
        logdir=args.logdir,
        mode=args.mode,
    )
    try:
        for step in sorted(history):
            payload: Dict[str, Any] = dict(history[step])
            for key, ref in tables.get(step, {}).items():
                table = fetch_table(run, ref)
                if table is None:
                    continue  # fetch_table already printed a warning
                try:
                    payload[key] = tables_to_texts(*table)
                except Exception as e:
                    print(f"[migrate]   WARNING: table '{key}' at step {step} not replayable: {e!r}")
            swanlab.log(payload, step=step)
    finally:
        swanlab.finish()

    if skipped:
        print(f"[migrate]   skipped non-replayable keys: {', '.join(sorted(skipped))}")
    return len(history)


def main() -> None:
    args = parse_args()
    try:
        import swanlab  # noqa: F401
        import wandb  # noqa: F401
    except ImportError as e:
        sys.exit(f"Missing dependency: {e}. Install with: pip install wandb swanlab")

    if args.mode == "cloud":
        api_key = args.api_key or os.environ.get("SWANLAB_API_KEY")
        if not api_key:
            sys.exit(
                "swanlab cloud mode needs an API key: pass --api-key or set SWANLAB_API_KEY "
                "(get it from swanlab.ai -> Settings -> API Key; or use --mode local)"
            )
        swanlab.login(api_key)

    api = with_retries(lambda: wandb.Api(), "wandb API login")
    runs = resolve_runs(api, args.entity, args.project, args.runs)
    if not runs:
        sys.exit(f"No runs found in wandb project {args.entity}/{args.project}")

    swanlab_project = args.swanlab_project or args.project
    print(f"[migrate] {len(runs)} run(s): wandb {args.entity}/{args.project} -> "
          f"swanlab '{swanlab_project}' (mode={args.mode})")

    migrated, failed = 0, 0
    failed_runs: List[Tuple[str, str, str]] = []  # (run id, run name, error repr)
    for i, run in enumerate(runs, 1):
        print(f"[migrate] [{i}/{len(runs)}] '{run.name or run.id}' (state={run.state})")
        if run.state == "running":
            print("[migrate]   WARNING: run is still running; only the data logged so far is migrated")
        try:
            migrate_run(run, args, swanlab_project)
            migrated += 1
        except KeyboardInterrupt:
            print("[migrate] interrupted by user")
            sys.exit(130)
        except Exception as e:
            failed += 1
            failed_runs.append((run.id, run.name or run.id, repr(e)))
            print(f"[migrate]   ERROR: migration failed: {e!r}")

    print(f"[migrate] done: {migrated} migrated, {failed} failed")
    if failed_runs:
        print(f"[migrate] failed run(s) ({len(failed_runs)}):")
        for run_id, run_name, err in failed_runs:
            print(f"[migrate]   - id={run_id} name='{run_name}' error={err}")
        # Print a ready-to-copy command so only the failed runs get migrated again
        # (run ids are used because --runs matches ids first and ids never contain spaces).
        retry_cmd = ("python scripts/migrate_wandb_to_swanlab.py "
                     f"--entity {args.entity} --project {args.project} "
                     f"--runs {' '.join(run_id for run_id, _, _ in failed_runs)} "
                     f"--mode {args.mode}")
        print(f"[migrate] re-run only the failed ones with:\n[migrate]   {retry_cmd}")
    if args.mode == "local":
        print(f"[migrate] view the offline dashboard with: swanlab watch {args.logdir}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
