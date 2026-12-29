"""Exercise the launchers without GPU, data preparation, Ray, or environment services."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ["run_alfworld_grpo_qwen2.5_1.5b.sh", "run_webshop_grpo_qwen2.5_1.5b.sh"]


@pytest.fixture
def launcher(tmp_path):
    scripts_dir = tmp_path / "examples/grpo_trainer"
    scripts_dir.mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(ROOT / "examples/grpo_trainer" / script, scripts_dir / script)
    # Avoid sweeping shared memory or modifying real data during launcher tests.
    (scripts_dir / "setup_tmpdir.sh").write_text(
        'export TMPDIR="$TMP_BASE/grpo_test"\nmkdir -p "$TMPDIR"\ntrap \'rm -rf "$TMPDIR"\' EXIT\n'
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['PYTHON_CALL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps({'args': sys.argv[1:], 'gpus': os.environ['CUDA_VISIBLE_DEVICES']}) + '\\n')\n"
        "print('mock python: ' + sys.argv[2])\n"
        "key = 'PREPARE_EXIT' if sys.argv[2] == 'examples.data_preprocess.prepare' else 'TRAIN_EXIT'\n"
        "sys.exit(int(os.environ.get(key, '0')))\n"
    )
    python.chmod(0o755)
    env = dict(os.environ)
    for key in ["CUDA_VISIBLE_DEVICES", "MODEL_PATH", "MODEL_HUB", "FIX_GOAL_SPLIT", "ENGINE", "DATA_HOME"]:
        env.pop(key, None)
    env.update({
        "PATH": f"{bin_dir}:{env['PATH']}", "TMP_BASE": str(tmp_path / "tmp"),
        "OUTPUT_DIR": str(tmp_path / "logs"), "PYTHON_CALL_LOG": str(tmp_path / "calls.jsonl"),
    })

    def run(script, args=(), overrides=None):
        run_env = {**env, **(overrides or {})}
        result = subprocess.run(
            ["bash", str(scripts_dir / script), *args], env=run_env, capture_output=True, text=True, timeout=60,
        )
        calls_path = Path(run_env["PYTHON_CALL_LOG"])
        calls = [json.loads(line) for line in calls_path.read_text().splitlines()] if calls_path.exists() else []
        return result, calls, Path(run_env["OUTPUT_DIR"]) / "train.log"

    return run


def _config(call):
    args = call["args"][2:]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        return compose(config_name="ppo_trainer", overrides=args)


@pytest.mark.parametrize("script", SCRIPTS)
def test_launcher_defaults_and_hydra_config(launcher, script):
    result, calls, log = launcher(script)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 2
    assert calls[0]["args"][:2] == ["-m", "examples.data_preprocess.prepare"]
    prepare = calls[0]["args"]
    is_webshop = "webshop" in script
    assert prepare[prepare.index("--val_data_size") + 1] == ("256" if is_webshop else "128")
    cfg = _config(calls[1])
    assert cfg.algorithm.adv_estimator == "grpo"
    assert not cfg.actor_rollout_ref.actor.paw.enabled
    assert not cfg.actor_rollout_ref.actor.paw.use_weight.enabled
    assert cfg.actor_rollout_ref.rollout.name == "vllm"
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
    assert cfg.env.rollout.n == 8
    assert cfg.data.train_batch_size == 16 and cfg.data.val_batch_size == 128
    assert cfg.data.max_prompt_length == (4096 if is_webshop else 2048)
    assert cfg.data.max_response_length == 512
    assert cfg.env.max_steps == (15 if is_webshop else 50)
    assert cfg.actor_rollout_ref.actor.use_kl_loss
    assert cfg.actor_rollout_ref.actor.kl_loss_coef == 0.001
    assert cfg.actor_rollout_ref.actor.use_invalid_action_penalty
    assert cfg.actor_rollout_ref.actor.invalid_action_penalty_coef == 0.1
    assert cfg.actor_rollout_ref.actor.entropy_coeff == 0.001
    assert cfg.trainer.n_gpus_per_node == 2 and cfg.trainer.total_epochs == 160
    assert cfg.trainer.save_freq == cfg.trainer.test_freq == 10
    assert list(cfg.trainer.logger) == ["console"]
    assert cfg.actor_rollout_ref.model.path.endswith("Qwen2.5-1.5B-Instruct")
    assert "grpo" in cfg.data.train_files and "grpo" in cfg.trainer.default_local_dir
    assert calls[1]["gpus"] == "6,7"
    if is_webshop:
        assert cfg.env.webshop.fix_goal_split
        assert cfg.env.webshop.envs_per_worker == 8
    assert "mock python: verl.trainer.main_ppo" in result.stdout
    assert log.read_text() == result.stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_launcher_keeps_engine_and_hydra_overrides(launcher, script):
    result, calls, _ = launcher(
        script,
        args=["hf", "trainer.total_epochs=1", 'trainer.logger=["console","swanlab"]'],
        overrides={"CUDA_VISIBLE_DEVICES": "0,1", "MODEL_PATH": "/tmp/models with spaces/Qwen", "DATA_HOME": "/tmp/data with spaces"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[1])
    assert cfg.actor_rollout_ref.rollout.name == "hf"
    assert cfg.trainer.total_epochs == 1
    assert list(cfg.trainer.logger) == ["console", "swanlab"]
    assert cfg.actor_rollout_ref.model.path == "/tmp/models with spaces/Qwen"
    assert cfg.data.train_files.startswith("/tmp/data with spaces/")
    assert calls[1]["gpus"] == "0,1"
    assert "hf" not in calls[1]["args"][2:]


@pytest.mark.parametrize("script", SCRIPTS)
def test_config_inspection_skips_data_preparation(launcher, script):
    result, calls, _ = launcher(script, args=["--cfg", "job", "trainer.total_epochs=1"])
    assert result.returncode == 0
    assert len(calls) == 1 and calls[0]["args"][1] == "verl.trainer.main_ppo"
    assert calls[0]["args"][-3:] == ["--cfg", "job", "trainer.total_epochs=1"]


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("failure", ["PREPARE_EXIT", "TRAIN_EXIT"])
def test_launcher_propagates_failure_through_tee(launcher, script, failure):
    result, calls, log = launcher(script, overrides={failure: "37"})
    assert result.returncode == 37
    assert len(calls) == (1 if failure == "PREPARE_EXIT" else 2)
    assert "mock python:" in log.read_text()
