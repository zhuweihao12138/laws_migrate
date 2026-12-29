"""CLI. Imports Ray, CUDA and environment packages only for GPU stages."""
import argparse
import contextlib
import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from .progress import ConsoleProgress, emit, heartbeat
from .resources import workspace_runtime
from .storage import atomic_json, initialize_output

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


class Tee:
    def __init__(self, original, file, progress=None):
        self.original, self.file = original, file
        self.progress = progress
        self.pending = ""

    def write(self, text):
        written = self.original.write(text) if self.progress is None else len(text)
        # Colorama/Ray can retain this stream until atexit, after main's log
        # context has closed. Terminal output must remain usable then.
        if not self.file.closed:
            self.file.write(text)
            self.file.flush()
        if self.progress is not None and not self.progress.closed:
            self.pending += text
            lines = self.pending.split("\n")
            self.pending = lines.pop()
            for line in lines:
                self.progress.consume(line)
        return written

    def flush(self):
        self.original.flush()
        if not self.file.closed:
            self.file.flush()

    def isatty(self):
        return self.progress is None and self.original.isatty()

    def __getattr__(self, name):
        # Ray/faulthandler and logging libraries need a real fd, encoding, etc.
        return getattr(self.original, name)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Observation 梯度干扰与独立一步干预；不会完整训练。")
    parser.add_argument("stage", choices=["preflight", "smoke", "collect", "gradients", "interventions", "report", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", help="Comma-separated model aliases")
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpus", help="Physical indices or GPU UUIDs, e.g. 0,3; default: idle pair")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-profile", action="store_true", help="Use the short smoke sizes for a single stage, e.g. interventions")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan without GPU/Ray initialization or output writes")
    args = parser.parse_args(argv)
    import yaml
    spec = yaml.safe_load(args.config.read_text())
    spec.update(stage=args.stage, resume=args.resume, dry_run=args.dry_run, gpus=args.gpus)
    spec["selected_models"] = args.models.split(",") if args.models else list(spec["models"])
    if not spec["selected_models"] or set(spec["selected_models"]) - set(spec["models"]):
        parser.error("--models contains an unknown model alias")
    if args.replicates is not None:
        spec["replicates"] = args.replicates
    if args.seed is not None:
        spec["seed"] = args.seed
    spec["smoke"] = args.stage == "smoke" or args.smoke_profile
    if spec["smoke"]:
        spec.update(goals=2, group_size=8, replicates=1)
    if spec["replicates"] < 1 or spec["goals"] < 2 or spec["goals"] % 2 or spec["group_size"] < 2:
        parser.error("replicates>=1; goals>=2 and even; group_size>=2")
    output = args.output_dir or Path(spec["output_dir"] + ("_smoke" if spec["smoke"] else ""))
    spec["output_dir"] = str(output.resolve())
    for key, path in spec["models"].items():
        spec["models"][key] = str(Path(path).expanduser().resolve())
    spec["reference_model"] = str(Path(spec["reference_model"]).expanduser().resolve())
    if spec["models"].get("initial") != spec["reference_model"]:
        parser.error("models.initial and reference_model must identify the same initial model")
    return spec


def describe(spec):
    models, reps, episodes = len(spec["selected_models"]), spec["replicates"], spec["goals"] * spec["group_size"]
    intervention_moves = models * reps * 4 if spec.get("run_interventions", True) else 0
    layouts = tuple(spec.get("layouts", ("native", "equal64")))
    collect_probe = bool(spec.get("collect_probe", True))
    return dict(stage=spec["stage"], output_dir=spec["output_dir"], models=spec["selected_models"],
                compute_batches_per_model_task=reps, heldout_batches_per_model_task=int(collect_probe),
                trajectories_per_batch=episodes, collection_trajectories=models * 2 * (reps + int(collect_probe)) * episodes,
                gradient_component_passes=models * reps * len(layouts) * 4,
                native_adam_steps=intervention_moves, independent_equal_norm_moves=intervention_moves,
                complete_training_runs=0, gpu_selection=spec["gpus"] or os.environ.get("CUDA_VISIBLE_DEVICES") or "auto_idle_pair",
                smoke=spec["smoke"], note="Counts describe the requested experiment; cached stages may be skipped with --resume.")


def preflight(spec):
    from .gpus import inventory
    required = ("torch", "ray", "hydra", "omegaconf", "transformers", "vllm", "flash_attn", "matplotlib", "pyarrow")
    dependencies = {name: importlib.util.find_spec(name) is not None for name in required}
    models = {}
    for model in spec["selected_models"]:
        path = Path(spec["models"][model])
        files = ["config.json", "tokenizer_config.json"] if model == "initial" else [
            f"{prefix}_world_size_2_rank_{rank}.pt" for prefix in ("model", "optim", "extra_state") for rank in (0, 1)]
        missing = [name for name in files if not (path / name).is_file()]
        models[model] = dict(path=str(path), missing=missing, ready=not missing)
    try:
        gpus, driver_error = inventory(), None
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        gpus, driver_error = [], str(error)
    datasets = {key: Path(value).expanduser().exists() for key, value in spec["overrides"].items() if key.endswith(("train_files", "val_files"))}
    result = dict(python=sys.executable, dependencies=dependencies, models=models, datasets=datasets,
                  reference_model_exists=Path(spec["reference_model"]).is_dir(),
                  gpus=gpus, driver_error=driver_error,
                  ready=all(dependencies.values()) and all(x["ready"] for x in models.values())
                        and all(datasets.values()) and len(gpus) >= 2 and driver_error is None)
    atomic_json(Path(spec["output_dir"]) / "preflight.json", result)
    for key, value in result.items():
        emit("preflight", item=key, value=value)
    return result


def execute(spec):
    import yaml
    if spec["stage"] == "report":
        # Reporting interprets existing artifacts, including smoke/custom-seed runs.
        # It must not require reconstructing the original GPU experiment flags.
        from .report import generate_report
        generate_report(Path(spec["output_dir"]))
        return 0
    out = initialize_output(spec)
    stage = spec["stage"]
    if stage not in {"report", "preflight"}:
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False))
    import hashlib
    source_files = [*Path(__file__).parent.glob("*.py"), ROOT / "verl/trainer/main_ppo.py",
                    ROOT / "verl/workers/actor/dp_actor.py", ROOT / "agent_system/multi_turn_rollout/rollout_loop.py",
                    ROOT / "agent_system/environments/env_package/webshop/envs.py"]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        revision = None
    atomic_json(out / "logs" / (datetime.datetime.now().strftime("source_%Y%m%d_%H%M%S_%f") + ".json"),
                dict(git_revision=revision, sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}))
    emit("plan", **describe(spec))
    if stage == "preflight":
        return 0 if preflight(spec)["ready"] else 1
    if stage == "report":
        from .report import generate_report
        generate_report(out)
        return 0
    from .gpus import selected_pair
    with selected_pair(spec["gpus"]) as pair:
        atomic_json(out / "gpu_selection.json", pair)
        with heartbeat("runtime/imports", spec["heartbeat_seconds"]):
            from .runtime import run_models
            from .batches import make_common_probe
        # Keep one initialized model for its two analysis experiments.
        stages = ["collect", "analysis"] if stage in {"all", "smoke"} else [stage]
        for part in stages:
            if part in {"interventions", "analysis"}:
                manifest = make_common_probe(out)
                emit("common_probe", availability=manifest)
            run_models(part, spec)
        from .report import generate_report
        generate_report(out)
    emit("complete", output=out / "report.md")
    return 0


def main(argv=None):
    os.chdir(ROOT)
    os.environ["PYTHONUNBUFFERED"] = "1"
    spec = parse_args(argv)
    if spec["dry_run"]:
        emit("dry-run", **describe(spec))
        print(json.dumps(spec, ensure_ascii=False, indent=2), flush=True)
        return 0
    # Keep verbose driver/Ray output in the log and render one console line.
    out = Path(spec["output_dir"])
    (out / "logs").mkdir(parents=True, exist_ok=True)
    name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    terminal = sys.stderr
    progress = ConsoleProgress(terminal, spec) if spec["stage"] not in {"preflight", "report"} else None
    with (out / "logs" / f"{spec['stage']}_{name}.log").open("w", buffering=1) as log:
        if progress is not None:
            terminal.write(f"详细日志：{log.name}\n")
            progress.draw(force=True)
        with contextlib.redirect_stdout(Tee(sys.stdout, log, progress)), contextlib.redirect_stderr(Tee(sys.stderr, log, progress)):
            try:
                with workspace_runtime():
                    result = execute(spec)
                if progress is not None:
                    progress.finish(f"完成，报告：{out / 'report.md'}")
                return result
            except KeyboardInterrupt:
                if progress is not None:
                    progress.finish(f"已中断，可使用 --resume 继续；日志：{log.name}")
                raise
            except Exception:
                traceback.print_exc()
                emit("failed", log=log.name)
                if progress is not None:
                    progress.finish(f"运行失败，详细日志：{log.name}")
                    traceback.print_exc(file=terminal)
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
