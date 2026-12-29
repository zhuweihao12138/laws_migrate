import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl.trainer.ppo.mixed_env import resolve_task_configs


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("estimator", ["grpo", "gigpo"])
@pytest.mark.parametrize("method", ["base", "obs", "paw_use_weight_v4"])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("directory", ["examples", "examples/three_datasets"])
def test_three_task_launcher(tmp_path, estimator, method, resume, directory):
    folder = {"base": f"{estimator}_joint", "obs": f"{estimator}_joint_obs",
              "paw_use_weight_v4": "paw_use_weight_v4_joint"}[method]
    suffix = "_resume" if resume else ""
    script = ROOT / directory / f"{estimator}_trainer" / folder / (
        f"run_alfworld_webshop_search_{folder}_qwen2.5_1.5b{suffix}.sh"
    )
    python = tmp_path / "python3"
    python.write_text("#!/bin/bash\nprintf '%s\\0' \"$@\"\n")
    python.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "USER": "test"}
    if resume:
        checkpoint = tmp_path / "run" / "global_step_20"
        (checkpoint / "actor").mkdir(parents=True)
        for name in ("data.pt", "mixed_state.pt"):
            (checkpoint / name).write_bytes(b"test")
        env["RESUME_CKPT"] = str(checkpoint)
    output = subprocess.check_output(["bash", script, "--cfg", "job"], cwd=tmp_path, env=env)
    args = output.decode().rstrip("\0").split("\0")
    assert args[:3] == ["-m", "verl.trainer.main_ppo", "--config-name"]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name=args[3], overrides=args[4:-2])
    tasks = resolve_task_configs(config)
    assert list(tasks) == ["alfworld", "webshop", "search"]
    assert [task.data.train_batch_size for task in tasks.values()] == [2, 2, 32]
    assert [task.actor_rollout_ref.actor.ppo_mini_batch_size for task in tasks.values()] == [64, 16, 128]
    assert len({str(task.data.train_files) for task in tasks.values()}) == 3
    assert config.algorithm.adv_estimator == estimator
    if directory == "examples/three_datasets":
        runtime = tasks["webshop"].env.resources_per_worker.runtime_env
        assert "conda" not in runtime
        assert runtime.py_executable.endswith("/var/envs/verl-agent-webshop/bin/python")
        assert "/three_datasets/var/models/" in config.actor_rollout_ref.model.path
        if not resume:
            assert "/three_datasets/var/checkpoints/" in config.trainer.default_local_dir
    for task in tasks.values():
        actor = task.actor_rollout_ref.actor
        assert actor.observation_prediction.enabled == (method != "base")
        assert actor.paw.use_weight.enabled == (method == "paw_use_weight_v4")
    assert config.trainer.resume_mode == ("resume_path" if resume else "disable")
    if resume:
        assert config.trainer.resume_from_path == str(checkpoint)
