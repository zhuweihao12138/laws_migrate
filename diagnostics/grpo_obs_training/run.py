"""Separate launch/configuration boundary for paired full training."""
import argparse
import contextlib
import datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")
RUNTIME_KEYS = ("SWANLAB_LOG_DIR", "SWANLAB_MODE", "SWANLAB_RUN_ID", "SWANLAB_RESUME",
                "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR", "HF_MODULES_CACHE", "VLLM_CACHE_ROOT",
                "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "HF_HOME")


@contextlib.contextmanager
def isolated_runtime():
    from diagnostics.observation_interference.resources import workspace_runtime
    with workspace_runtime() as directory:
        paths = {key: str(directory / folder) for key, folder in
                 (("CUDA_CACHE_PATH", "cuda"), ("NUMBA_CACHE_DIR", "numba"),
                  ("TORCH_EXTENSIONS_DIR", "torch_extensions"), ("HF_HOME", "huggingface"))}
        previous = {key: os.environ.get(key) for key in paths}
        os.environ.update(paths)
        try:
            yield directory
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def runtime_environment():
    return {key: os.environ[key] for key in RUNTIME_KEYS if key in os.environ}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Isolated GRPO / GRPO+obs full training")
    parser.add_argument("--mode", choices=("grpo", "grpo_obs", "both"), default="both")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--diagnostics", action="store_true", help="Enable all additional observers and storage")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-profile", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Hydra key=value overrides")
    args = parser.parse_args(argv)
    spec = yaml.safe_load(args.config.read_text())
    enabled = spec["trainer"]["observation_diagnostics"]["enabled"]
    for override in args.overrides:
        key, _, value = override.lstrip("+").partition("=")
        if key == "trainer.observation_diagnostics.enabled":
            enabled = yaml.safe_load(value)
            if not isinstance(enabled, bool):
                parser.error("trainer.observation_diagnostics.enabled must be true or false")
    args.diagnostics = args.diagnostics or bool(enabled)
    stamp = datetime.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    destination = args.output_dir or ROOT / "outputs/grpo_obs_training_diagnosis" / (stamp + ("_smoke" if args.smoke_profile else ""))
    destination = destination.resolve()
    if not destination.is_relative_to(ROOT):
        parser.error("--output-dir must be inside the workspace")
    args.output_dir = destination
    spec["steps"] = args.steps if args.steps is not None else (2 if args.smoke_profile else spec["steps"])
    if spec["steps"] < 1:
        parser.error("--steps must be positive")
    return args, spec


def training_config(args, spec, mode):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name=spec["training_config"], overrides=args.overrides)
    for key, value in spec["overrides"].items():
        # Explicit command-line values take priority over experiment defaults.
        if not any(item.lstrip("+").split("=", 1)[0] == key for item in args.overrides):
            OmegaConf.update(config, key, value, force_add=True)
    run_dir = args.output_dir / mode
    settings = dict(spec["trainer"]["observation_diagnostics"])
    supplied_settings = config.trainer.get("observation_diagnostics", {})
    settings.update(dict(supplied_settings))
    settings["enabled"] = bool(args.diagnostics)
    settings["output_dir"] = str(run_dir / "observation_diagnostics")
    settings["probe_dir"] = str((ROOT / settings["probe_dir"]).resolve())
    if mode == "grpo_obs" and args.diagnostics:
        reference = args.reference_run or settings.get("reference_run") or args.output_dir / "grpo"
        settings["reference_run"] = str(Path(reference).resolve())
    else:
        settings["reference_run"] = None
    for key, value in {
        "actor_rollout_ref.model.path": spec["model"], "env.seed": spec["seed"],
        "actor_rollout_ref.actor.observation_prediction.enabled": mode == "grpo_obs",
        "trainer.total_training_steps": spec["steps"], "trainer.total_epochs": spec["steps"],
        "trainer.default_local_dir": str(run_dir / "checkpoints"),
        "trainer.experiment_name": f"{args.output_dir.name}_{mode}",
        "trainer.observation_diagnostics": settings,
        "trainer.resume_mode": "auto" if args.resume else "disable",
    }.items():
        OmegaConf.update(config, key, value, force_add=True)
    if args.smoke_profile:
        for key, value in {"data.train_batch_size": 2, "trainer.logger": ["console"],
                           "actor_rollout_ref.rollout.enforce_eager": True}.items():
            OmegaConf.update(config, key, value)
        # Force a tiny candidate window so the wiring check also supports replay.
        config.trainer.test_freq = config.trainer.save_freq = 2
        config.trainer.observation_diagnostics.window_steps = 2
        config.trainer.observation_diagnostics.gap_threshold = 0.
        config.trainer.observation_diagnostics.gradient_interval = 1
        for task in ("alfworld", "webshop"):
            prefix = f"env.mixed.tasks.{task}"
            for suffix, value in {"env.max_steps": 2, "data.val_batch_size": 2,
                                  "data.val_files": str(args.output_dir / "shared" / "smoke_data" / f"{task}_test.parquet"),
                                  "actor_rollout_ref.actor.ppo_mini_batch_size": 16,
                                  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 4}.items():
                OmegaConf.update(config, prefix + "." + suffix, value)
        config.data.train_files = str(args.output_dir / "shared/smoke_data/train.parquet")
        config.data.val_files = str(args.output_dir / "shared/smoke_data/alfworld_test.parquet")
    OmegaConf.resolve(config)
    if (config.algorithm.adv_estimator != "grpo" or config.actor_rollout_ref.actor.paw.enabled
            or config.actor_rollout_ref.actor.paw.use_weight.enabled
            or config.actor_rollout_ref.actor.observation_prediction.loss_coefficient != 1.):
        raise ValueError("This experiment uses GRPO and ordinary CE(coef=1), PAW off")
    if args.diagnostics:
        actor = config.actor_rollout_ref.actor
        if (actor.strategy != "fsdp" or actor.use_dynamic_bsz or actor.ppo_epochs != 1
                or int(actor.fsdp_config.fsdp_size) not in (-1, 2)
                or actor.ulysses_sequence_parallel_size != 1 or actor.fsdp_config.param_offload
                or actor.fsdp_config.optimizer_offload or config.trainer.n_gpus_per_node != 2
                or config.trainer.nnodes != 1 or not config.env.mixed.tasks.webshop.env.webshop.fix_goal_split):
            raise ValueError("Observers require two-rank FSDP1, static batches, one PPO epoch, no offload, fixed goals")
    return config


def worker_classes(enabled):
    if enabled:
        from .trainer import TrainingDiagnosticTrainer
        from .worker import TrainingDiagnosticWorker
        return TrainingDiagnosticTrainer, TrainingDiagnosticWorker
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    return RayPPOTrainer, None


def config_identity(config):
    from omegaconf import OmegaConf
    value = OmegaConf.to_container(config, resolve=True)
    value["trainer"].pop("resume_mode", None)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol_identity(config):
    from omegaconf import OmegaConf
    value = OmegaConf.to_container(config, resolve=True)
    for key in ("resume_mode", "experiment_name", "default_local_dir", "observation_diagnostics"):
        value["trainer"].pop(key, None)
    value["actor_rollout_ref"]["actor"]["observation_prediction"].pop("enabled")
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_identity():
    digest = hashlib.sha256()
    for directory in ("verl", "agent_system", "diagnostics"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.suffix in (".py", ".yaml"):
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def spec_overrides(config):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        base = compose(config_name="ppo_alfworld_webshop_mixed")
    baseline = OmegaConf.to_container(base, resolve=True)
    actual = OmegaConf.to_container(config, resolve=True)
    differences = {}

    def compare(old, new, prefix=""):
        for key, value in new.items():
            name = prefix + key
            if key in old and isinstance(value, dict) and isinstance(old[key], dict):
                compare(old[key], value, name + ".")
            elif key not in old or old[key] != value:
                differences[name] = value
    compare(baseline, actual)
    return differences


def software_versions():
    versions = dict(python=sys.version.split()[0])
    for package in ("torch", "ray", "hydra-core", "swanlab", "vllm", "transformers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def preflight(args, configs):
    from diagnostics.observation_interference.gpus import inventory
    result = {"ready": True, "modes": {}}
    for mode, config in configs.items():
        paths = [config.actor_rollout_ref.model.path, config.data.train_files,
                 *[task.data.val_files for task in config.env.mixed.tasks.values()]]
        missing = [str(p) for p in paths if not Path(p).exists()]
        if args.diagnostics:
            probe = Path(config.trainer.observation_diagnostics.probe_dir)
            missing += [str(probe / f"{task}.pkl") for task in ("alfworld", "webshop") if not (probe / f"{task}.pkl").exists()]
        if args.smoke_profile:
            missing = [p for p in missing if "smoke_data" not in p]
        result["modes"][mode] = {"missing": missing}
        result["ready"] &= not missing
    try:
        result["gpus"] = inventory()
        result["ready"] &= len(result["gpus"]) >= 2
    except (OSError, subprocess.SubprocessError) as error:
        result.update(ready=False, gpu_error=str(error))
    return result


class TrainingRunner:
    def run(self, config):
        from verl.trainer.main_ppo import build_trainer
        active = []
        try:
            trainer_cls, worker_cls = worker_classes(config.trainer.observation_diagnostics.enabled)
            trainer = build_trainer(config, trainer_cls=trainer_cls, actor_worker_cls=worker_cls, active_envs=active)
            trainer.init_workers()
            trainer.fit()
            return {"completed_step": sum(task.completed_updates for task in trainer.task_contexts.values())}
        finally:
            for env in reversed(active):
                env.close()


def execute_mode(args, config, mode):
    import ray
    from omegaconf import OmegaConf
    from diagnostics.observation_interference.resources import clean_ray_session, ray_options
    from diagnostics.observation_interference.run import Tee
    from diagnostics.observation_interference.storage import atomic_json
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    run_dir = args.output_dir / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "run_manifest.json"
    identity = config_identity(config)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if not args.resume or previous["config_sha256"] != identity or previous["source_sha256"] != source_identity():
            raise ValueError("Run already exists or config changed; use --resume with identical configuration")
        if (run_dir / "completed.json").exists():
            return
    if args.diagnostics and mode == "grpo_obs":
        reference = Path(config.trainer.observation_diagnostics.reference_run)
        if not (reference / "completed.json").exists():
            raise ValueError("Run the reference GRPO experiment first")
        reference_manifest = json.loads((reference / "run_manifest.json").read_text())
        if (reference_manifest["protocol_sha256"] != protocol_identity(config)
                or reference_manifest["source_sha256"] != source_identity()):
            raise ValueError("Reference GRPO must use identical training settings and source code")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    atomic_json(manifest, dict(config_sha256=identity, mode=mode, git_commit=revision,
                               protocol_sha256=protocol_identity(config), source_sha256=source_identity(),
                               seed=int(config.env.seed), steps=int(config.trainer.total_training_steps),
                               config_overrides=spec_overrides(config),
                               software_versions=software_versions(), model=config.actor_rollout_ref.model.path,
                               diagnostics=bool(args.diagnostics), smoke=bool(args.smoke_profile)))
    (run_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    os.environ["SWANLAB_LOG_DIR"] = str(run_dir / "swanlog")
    os.environ.setdefault("SWANLAB_MODE", "cloud")
    tracking_path = run_dir / "observation_diagnostics/swanlab.json"
    if args.resume and tracking_path.exists():
        os.environ["SWANLAB_RUN_ID"] = json.loads(tracking_path.read_text())["id"]
        os.environ["SWANLAB_RESUME"] = "allow"
    else:
        os.environ.pop("SWANLAB_RUN_ID", None)
        os.environ.pop("SWANLAB_RESUME", None)
    session = None
    original_out, original_err = sys.stdout, sys.stderr
    with (run_dir / "train.log").open("a") as stream:
        sys.stdout, sys.stderr = Tee(original_out, stream), Tee(original_err, stream)
        try:
            options = OmegaConf.to_container(config.ray_init, resolve=True)
            options["runtime_env"] = OmegaConf.to_container(OmegaConf.merge(get_ppo_ray_runtime_env(), options.get("runtime_env", {})), resolve=True)
            options["runtime_env"].setdefault("env_vars", {}).update(runtime_environment())
            ray.init(**ray_options(options))
            session = ray._private.worker._global_node.get_session_dir_path()
            runner = ray.remote(num_cpus=1)(TrainingRunner).remote()
            result = ray.get(runner.run.remote(config))
            atomic_json(run_dir / "completed.json", result)
        finally:
            ray.shutdown()
            clean_ray_session(session)
            sys.stdout, sys.stderr = original_out, original_err


def main(argv=None):
    args, spec = parse_args(argv)
    os.chdir(ROOT)
    modes = ("grpo", "grpo_obs") if args.mode == "both" else (args.mode,)
    configs = {mode: training_config(args, spec, mode) for mode in modes}
    if args.dry_run:
        from omegaconf import OmegaConf
        print(yaml.safe_dump({mode: OmegaConf.to_container(config, resolve=True) for mode, config in configs.items()}, allow_unicode=True))
        return 0
    if args.preflight:
        result = preflight(args, configs)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ready"] else 1
    from diagnostics.observation_interference.gpus import selected_pair
    with selected_pair(args.gpus):
        if args.smoke_profile:
            from examples.data_preprocess.prepare import make_env_placeholder_dataset
            path = args.output_dir / "shared/smoke_data"
            path.mkdir(parents=True, exist_ok=True)
            for name, split in (("train", "train"), ("alfworld_test", "test"), ("webshop_test", "test")):
                make_env_placeholder_dataset(2, split).to_parquet(path / f"{name}.parquet")
        for mode, config in configs.items():
            with isolated_runtime():
                execute_mode(args, config, mode)
    if args.diagnostics:
        from .analysis import analyze
        analyze(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
