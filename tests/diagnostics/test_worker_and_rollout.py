"""Exercise actual diagnostic worker orchestration on CPU, without Ray/CUDA actors."""
import contextlib
import copy
import runpy
from pathlib import Path
from types import SimpleNamespace, MethodType

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from diagnostics.observation_interference.state import Snapshot
from diagnostics.observation_interference.worker import DiagnosticWorker
from tests.diagnostics.test_observation_interference import native_actor


class Sharding:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def preprocess_data(self, data):
        return data


def test_cached_analysis_skips_inference_engine():
    worker = SimpleNamespace(config=OmegaConf.create(dict(diagnostic_cached_only=True)), rank=0)
    assert DiagnosticWorker._build_rollout(worker) == (None, None)


def test_driver_control_progress_label_and_result(capsys):
    from diagnostics.observation_interference.runtime import DiagnosticRunner
    driver = DiagnosticRunner()
    driver.spec = {"heartbeat_seconds": .01}
    driver.model = "unit"
    driver.wg = SimpleNamespace(diagnostic_control=lambda **kwargs: [dict(command=kwargs["command"])])
    assert driver.control("clear_gradients") == {"command": "clear_gradients"}
    assert "label=clear_gradients" in capsys.readouterr().out


def cpu_worker(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    actor.update_policy(copy.deepcopy(data))
    scheduler.step()
    worker = SimpleNamespace(actor=actor, actor_module_fsdp=model, actor_optimizer=optimizer,
                             actor_lr_scheduler=scheduler, world_size=1, rank=0, ulysses_sharding_manager=Sharding())
    worker._diagnostic_snapshot = Snapshot(model, optimizer, scheduler, actor)
    worker._diagnostic_gradients = {}
    for name in ("_restore", "_native_pass", "diagnostic_measure", "diagnostic_step", "diagnostic_score"):
        setattr(worker, name, MethodType(getattr(DiagnosticWorker, name), worker))
    return worker, data


def test_worker_exactly_one_step_and_score_preserves_intervention(native_actor, monkeypatch):
    worker, data = cpu_worker(native_actor)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda dest, obj: dest.__setitem__(0, obj))
    data.meta_info["diagnostic_obs_coef"] = 1.
    result = worker.diagnostic_step(copy.deepcopy(data)).non_tensor_batch["diagnostic_result"][0]
    assert result["valid"] and result["optimizer_updates"] == result["optimizer_step_attempts"] == 1
    assert result["delta_norm"] > 0
    intervention = Snapshot(worker.actor_module_fsdp, worker.actor_optimizer, worker.actor_lr_scheduler, worker.actor)
    scores = worker.diagnostic_score(copy.deepcopy(data)).non_tensor_batch["diagnostic_result"][0]
    assert "obs_ce" in scores and scores["reply_nll"] > 0
    assert intervention.check(worker.actor_module_fsdp, worker.actor_optimizer, worker.actor_lr_scheduler, worker.actor)["restored"]
    assert worker._restore()["restored"]


def test_worker_gradient_no_step_and_failed_update_invalid(native_actor):
    worker, data = cpu_worker(native_actor)
    data.meta_info.update(diagnostic_component="obs_ce", diagnostic_key="alfworld/obs_ce")
    result = worker.diagnostic_measure(copy.deepcopy(data)).non_tensor_batch["diagnostic_result"][0]
    assert result["values"]["optimizer_updates"] == 0 and result["restore"]["restored"]
    assert "alfworld/obs_ce" in worker._diagnostic_gradients
    data.batch["advantages"].fill_(float("nan"))
    data.meta_info["diagnostic_obs_coef"] = 1.
    failed = worker.diagnostic_step(copy.deepcopy(data)).non_tensor_batch["diagnostic_result"][0]
    assert failed["valid"] is False and failed["optimizer_updates"] == 0
    assert failed["reason"] == "nonfinite_gradient_no_optimizer_update"
    assert worker._restore()["restored"]


@pytest.mark.parametrize("task", ["alfworld/AlfredTWEnv", "Webshop"])
def test_capture_keeps_per_episode_success_and_actual_task_id(task):
    # Reuse realistic multistep fake env + action projection; no environment installation needed.
    root = Path(__file__).resolve().parents[2]
    helpers = runpy.run_path(str(root / "tests/trainer/ppo/test_grpo_action_only.py"))
    tokenizer = helpers["_Tokenizer"]()
    env = helpers["_Envs"](task, 4)
    original_reset = env.reset

    def reset(kwargs):
        obs, infos = original_reset(kwargs)
        for i, info in enumerate(infos):
            info["diagnostic_task_id"] = f"goal_{i//2}"
        return obs, infos

    env.reset = reset
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from verl import DataProto
    config = OmegaConf.create(dict(env=dict(env_name=task, rollout=dict(n=2), max_steps=2),
                                   actor_rollout_ref=dict(actor=dict(paw=dict(enabled=False), observation_prediction=dict(enabled=False))),
                                   data=dict(max_prompt_length=2048, apply_chat_template_kwargs={}, truncation="error", return_raw_chat=True),
                                   algorithm=dict(filter_groups=dict(enable=False))))
    worker = helpers["_Worker"](tokenizer, task)
    batch = DataProto.from_dict(dict(input_ids=torch.ones(2, 1, dtype=torch.long)),
                               non_tensors=dict(data_source=np.array(["mock", "mock"], dtype=object),
                                                raw_prompt=np.array([[{"role": "user", "content": "placeholder"}]] * 2, dtype=object)),
                               meta_info=dict(diagnostic_capture=True))
    collector = TrajectoryCollector(config, tokenizer)
    output = collector.multi_turn_loop(batch, worker, env, is_train=True)
    success = output.non_tensor_batch["diagnostic_success"]
    assert set(success.tolist()) == {True, False}
    assert set(output.non_tensor_batch["success_rate"].tolist()) == {.5}
    assert set(output.non_tensor_batch["diagnostic_task_id"].tolist()) == {"goal_0", "goal_1"}


def test_grouped_webshop_eval_only_explicitly_enabled():
    # The guard is before actor construction; use a tiny Ray stub, no remote environments.
    root = Path(__file__).resolve().parents[2]
    module = runpy.run_path(str(root / "agent_system/environments/env_package/webshop/envs.py"))
    cls = module["WebshopMultiProcessEnv"]
    from unittest.mock import patch
    with patch.object(module["ray"], "is_initialized", return_value=True), patch.object(cls, "close"):
        with pytest.raises(AssertionError):
            cls(seed=0, env_num=2, group_n=8, resources_per_worker={}, is_train=False)
