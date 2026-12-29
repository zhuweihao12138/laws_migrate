"""Check the resume launcher and execute restoration methods without GPU services."""

import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = "run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b_resume.sh"


@pytest.fixture
def launcher(tmp_path):
    script_dir = Path("examples/gigpo_trainer/paw_use_weight_v1")
    scripts = tmp_path / script_dir
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / script_dir / SCRIPT, scripts / SCRIPT)
    shutil.copy(ROOT / "examples/resume_experiment_name.sh", tmp_path / "examples")
    helpers = tmp_path / "examples/grpo_trainer"
    helpers.mkdir()
    (helpers / "setup_tmpdir.sh").write_text(":\n")
    checkpoint = tmp_path / "checkpoint with spaces/original_run/global_step_70"
    (checkpoint / "actor").mkdir(parents=True)
    for name in ["data.pt"] + [
        f"actor/{state}_world_size_2_rank_{rank}.pt"
        for state in ("model", "optim", "extra_state") for rank in range(2)
    ]:
        (checkpoint / name).write_text("test state")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(int(os.environ.get('PREPARE_EXIT', '0')) "
        "if sys.argv[2] == 'examples.data_preprocess.prepare' else 0)\n"
    )
    python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PAW_")}
    env.update(PATH=f"{bin_dir}:{env['PATH']}", RESUME_CKPT=str(checkpoint),
               CALL_LOG=str(tmp_path / "calls.jsonl"), CUDA_VISIBLE_DEVICES="4,5")

    def run(args=(), overrides=None):
        result = subprocess.run(
            ["bash", str(scripts / SCRIPT), *args], cwd=tmp_path,
            env={**env, **(overrides or {})}, capture_output=True, text=True, timeout=30,
        )
        log = tmp_path / "calls.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return checkpoint, run


@pytest.mark.parametrize("args", [(), ("vllm",), ("trainer.test_freq=5",)])
def test_launches_full_resume_with_original_gigpo_parameters(launcher, args):
    checkpoint, run = launcher
    result, calls = run(args)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert calls[1][:2] == ["-m", "verl.trainer.main_ppo"]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=calls[1][2:])
    assert cfg.trainer.resume_mode == "resume_path"
    assert cfg.trainer.resume_from_path == str(checkpoint)
    assert cfg.trainer.default_local_dir == str(checkpoint.parent)
    assert cfg.trainer.experiment_name == "original_run_resume_70"
    assert cfg.trainer.total_epochs == 200
    assert cfg.trainer.n_gpus_per_node == 2
    assert cfg.data.dataloader_num_workers == 0
    assert not cfg.trainer.val_before_train
    assert cfg.algorithm.adv_estimator == "gigpo"
    assert cfg.algorithm.gamma == 0.95
    assert cfg.algorithm.gigpo.mode == "mean_norm"
    assert cfg.algorithm.gigpo.step_advantage_w == 1.0
    assert cfg.actor_rollout_ref.actor.kl_loss_coef == 0.01
    weight = cfg.actor_rollout_ref.actor.paw.use_weight
    assert (weight.loss_form, weight.mass_norm, weight.warmup_ratio) == ("gce", "sum", 0)
    assert cfg.actor_rollout_ref.rollout.name == "vllm"
    assert cfg.trainer.test_freq == (5 if args == ("trainer.test_freq=5",) else 10)


@pytest.mark.parametrize("missing", ["data.pt", "actor/model_world_size_2_rank_0.pt",
                                    "actor/optim_world_size_2_rank_1.pt",
                                    "actor/extra_state_world_size_2_rank_1.pt"])
def test_incomplete_checkpoint_fails_before_preparing_data(launcher, missing):
    checkpoint, run = launcher
    (checkpoint / missing).unlink()
    result, calls = run()
    assert result.returncode != 0
    assert "Incomplete checkpoint" in result.stderr
    assert calls == []


def test_prepare_failure_does_not_start_training(launcher):
    _, run = launcher
    result, calls = run(overrides={"PREPARE_EXIT": "7"})
    assert result.returncode == 7
    assert len(calls) == 1


def test_requires_step_directory(launcher):
    checkpoint, run = launcher
    result, calls = run(overrides={"RESUME_CKPT": str(checkpoint.parent)})
    assert result.returncode != 0
    assert calls == []


def _methods(path, class_name, names, namespace):
    """Execute production method bodies while replacing distributed dependencies."""
    tree = ast.parse((ROOT / path).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(methods) == len(names)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    return type("Subject", (), {name: namespace[name] for name in names})


def test_trainer_restores_step_loader_and_webshop_goal_progress(tmp_path):
    class Config(dict):
        __getattr__ = dict.__getitem__

    checkpoint = tmp_path / "global_step_70"
    checkpoint.mkdir()
    (checkpoint / "data.pt").write_text("saved loader")
    state = {"_num_yielded": 1, "sampler": "saved sampler state"}
    loader = Mock(num_workers=0)
    actor = Mock()
    torch = SimpleNamespace(load=Mock(return_value=state))
    cls = _methods("verl/trainer/ppo/ray_trainer.py", "RayPPOTrainer",
                   ["_load_checkpoint", "_fast_forward_envs"],
                   {"os": os, "torch": torch, "find_latest_ckpt_path": lambda _: None})
    subject = cls()
    subject.config = Config(
        trainer=Config(resume_mode="resume_path", resume_from_path=str(checkpoint),
                       default_local_dir=str(tmp_path), default_hdfs_dir=None,
                       del_local_ckpt_after_load=False, test_freq=10, val_before_train=False),
        algorithm=Config(filter_groups=Config(enable=False)),
    )
    subject.task_contexts = {}
    subject.actor_rollout_wg, subject.use_critic = actor, False
    subject.train_dataloader = loader
    subject.envs, subject.val_envs = Mock(), Mock()
    subject.val_dataloader = [0, 1]
    subject._load_checkpoint()
    assert subject.global_steps == 70
    actor.load_checkpoint.assert_called_once_with(str(checkpoint / "actor"), del_local_after_load=False)
    loader.load_state_dict.assert_called_once_with(state)
    subject.envs.skip.assert_called_once_with(70)
    subject.val_envs.skip.assert_called_once_with(14)


def test_fsdp_loader_restores_model_optimizer_scheduler_and_rng():
    states = {"model": {"weight": 123}, "optim": {"momentum": 456},
              "extra_state": {"lr_scheduler": {"last_epoch": 70}, "rng": "saved RNG"}}
    def load(path, **kwargs):
        return states[path.split("/")[-1].split("_world_size")[0]]

    cls = _methods("verl/utils/checkpoint/fsdp_checkpoint_manager.py", "FSDPCheckpointManager",
                   ["load_checkpoint"], {
                       "os": os, "torch": SimpleNamespace(load=load),
                       "copy_to_local": lambda path: path,
                       "ShardedStateDictConfig": lambda **kw: None,
                       "ShardedOptimStateDictConfig": lambda **kw: None,
                       "is_cuda_available": False,
                       "StateDictType": SimpleNamespace(SHARDED_STATE_DICT=None),
                       "get_fsdp_state_ctx": lambda *args: nullcontext(),
                   })
    subject = cls()
    subject.rank, subject.world_size = 1, 2
    subject.model, subject.optimizer, subject.lr_scheduler = Mock(), Mock(), Mock()
    subject.load_rng_state = Mock()
    subject.load_checkpoint("checkpoint/actor")
    subject.model.load_state_dict.assert_called_once_with(states["model"])
    subject.optimizer.load_state_dict.assert_called_once_with(states["optim"])
    subject.lr_scheduler.load_state_dict.assert_called_once_with(states["extra_state"]["lr_scheduler"])
    subject.load_rng_state.assert_called_once_with("saved RNG")


def test_webshop_skip_matches_uninterrupted_goal_sampling():
    tree = ast.parse((ROOT / "agent_system/environments/env_package/webshop/envs.py").read_text())
    cls_name = next(
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
        and any(isinstance(method, ast.FunctionDef) and method.name == "skip" for method in node.body)
    )
    cls = _methods("agent_system/environments/env_package/webshop/envs.py", cls_name, ["skip"], {})
    resumed = cls()
    resumed._rng = np.random.RandomState(0)
    resumed.goal_idxs, resumed.env_num = np.arange(1000), 16
    uninterrupted = np.random.RandomState(0)
    for _ in range(70):
        uninterrupted.choice(resumed.goal_idxs, size=16, replace=False)
    resumed.skip(70)
    # Verify the next training reset (step 71), rather than just skip's call count.
    np.testing.assert_array_equal(
        resumed._rng.choice(resumed.goal_idxs, size=16, replace=False),
        uninterrupted.choice(resumed.goal_idxs, size=16, replace=False),
    )
