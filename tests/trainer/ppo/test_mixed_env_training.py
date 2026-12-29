"""Run the production mixed trainer on CPU with cheap environment/model workers.

Scheduling, rewards/advantages, dataloaders, validation, and checkpoint
serialization execute normally. Only environment interaction and GPU model
compute are replaced, plus metrics/online logging that require GPU telemetry.
"""

from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf, open_dict
import pytest
import torch
from torch.utils.data import Dataset

from agent_system.reward_manager.episode import EpisodeRewardManager
from verl import DataProto
from verl.trainer.ppo.mixed_env import (
    CountingEnvironment, TaskRuntime, required_environment_cpus,
    mixed_config_signature, resolve_task_configs,
)
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
from verl.trainer.ppo.training_modes import observation_prediction_enabled
from verl.utils.dataset.rl_dataset import collate_fn


ROOT = Path(__file__).resolve().parents[3]
MODES = {"grpo": (False, False, False), "observation": (True, False, False),
         "paw": (True, True, False), "weight_v1": (True, True, True)}


class _PlaceholderDataset(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return {
            "input_ids": torch.tensor([1]), "attention_mask": torch.tensor([1]),
            "position_ids": torch.tensor([0]), "raw_prompt_ids": [1],
            "raw_prompt": [{"role": "user", "content": ""}], "data_source": "text",
        }


class _SearchDataset(_PlaceholderDataset):
    def __getitem__(self, index):
        row = super().__getitem__(index)
        row.update(data_source="nq", env_kwargs={
            "question": str(index), "ground_truth": {"target": [str(index)]}, "data_source": "nq",
        })
        return row


class _Tokenizer:
    eos_token_id, pad_token_id = 2, 0

    def decode(self, ids, **kwargs):
        return "test tokens"


class _Environment:
    def __init__(self):
        self.position = 0
        self.skipped = []
        self.closed = False

    def reset(self, **kwargs):
        self.position += 1
        return {}, []

    def skip(self, count):
        self.position += count
        self.skipped.append(count)

    def reseed(self, seed):
        self.position = 0

    def close(self):
        self.closed = True


class _Collector:
    def __init__(self, name, config):
        self.name, self.config, self.calls = name, config, []

    def multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, is_train=True):
        # Unequal reset counts verify that resume uses actual resets, not steps.
        for _ in range((2 if self.name == "alfworld" else 3) if is_train else 1):
            envs.reset()
        runtime = deepcopy(gen_batch.meta_info["task_runtime"])
        self.calls.append({"train": is_train, "runtime": runtime, "position": envs.position})
        if self.name == "search" and is_train:
            self.calls[-1]["questions"] = [row["question"] for row in gen_batch.non_tensor_batch["env_kwargs"]]
        size = len(gen_batch) * (self.config.env.rollout.n if is_train else 1)
        observation = is_train and observation_prediction_enabled(self.config.actor_rollout_ref.actor)
        responses = torch.tensor([[3, 2, 6, 7, 2] if observation else [3, 2]] * size)
        prompts = torch.ones(size, 1, dtype=torch.long)
        use_v3 = observation and self.config.actor_rollout_ref.actor.paw.use_weight.get("method") in {"v3", "v4"}
        if use_v3:
            prompts = torch.ones(size, 6, dtype=torch.long)
            prompts[:, 0] = torch.arange(size) + 10
        ids = torch.cat([prompts, responses], dim=1)
        tensors = {
            "prompts": prompts, "responses": responses, "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "position_ids": torch.arange(ids.size(1)).repeat(size, 1),
        }
        n = self.config.env.rollout.n
        non_tensors = {
            "uid": np.array([str(i // n) for i in range(size)], dtype=object),
            "traj_uid": np.array([f"{self.name}-{envs.position}-{i}" for i in range(size)], dtype=object),
            "data_source": np.array(["text"] * size, dtype=object),
            "episode_rewards": (np.arange(size) % n).astype(float),
            "episode_lengths": np.ones(size), "tool_callings": np.zeros(size),
            "step_idx": np.zeros(size, dtype=object), "is_action_valid": np.ones(size, dtype=bool),
            "success_rate": np.full(size, 0.5),
        }
        if self.config.algorithm.adv_estimator == "gigpo":
            non_tensors.update(
                anchor_obs=np.full(size, "room", dtype=object),
                rewards=non_tensors["episode_rewards"].copy(),
                active_masks=np.ones(size, dtype=bool),
            )
        if observation:
            tensors["wm_obs_mask_resp"] = torch.tensor([[0., 0., 1., 1., 1.]] * size)
            tensors["wm_loss_mask_resp"] = torch.tensor([[0., 0., 0., 1., 1.]] * size)
            if self.config.actor_rollout_ref.actor.paw.enabled:
                non_tensors.update({
                    "wm_selector_kept": np.ones(size, dtype=bool),
                    "wm_selector_eligible": np.ones(size, dtype=bool),
                    "wm_selector_score": np.ones(size, dtype=np.float32),
                    "wm_selector_threshold": np.ones(size, dtype=np.float32),
                    "wm_append_keep": np.ones(size, dtype=bool),
                })
            if self.config.actor_rollout_ref.actor.paw.use_weight.enabled:
                if use_v3:
                    tensors.update({
                        "wm_use_source_slot": torch.tensor([[1, 1, 2, 2, 3, 3]] * size),
                        "wm_use_source_token_idx": torch.tensor([[0, 1, 0, 1, 0, 1]] * size),
                        "wm_tgt_token_idx_resp": torch.tensor([[-1, -1, -1, 0, 1]] * size),
                        "wm_action_query_mask": torch.tensor([[0, 1, 0, 0, 0]] * size),
                        "wm_think_action_query_mask": torch.tensor([[1, 1, 0, 0, 0]] * size),
                    })
                    # Reuse trajectory ids across tasks to expose accidental mixing.
                    non_tensors["traj_uid"] = np.array([f"v3-{i // 4}" for i in range(size)], dtype=object)
                    non_tensors["step_idx"] = np.arange(size) % 4
                else:
                    tensors["wm_use_seg_ids"] = torch.ones(size, 1, dtype=torch.int16)
                    tensors["wm_tgt_seg_resp"] = torch.tensor([[0, 0, 0, 1, 1]] * size, dtype=torch.int16)
        return DataProto.from_dict(tensors, non_tensors=non_tensors, meta_info=gen_batch.meta_info.copy())


class _ActorWorker:
    world_size = 2

    def __init__(self):
        self.requests, self.updates, self.saved, self.loaded = [], 0, [], []

    def compute_log_prob(self, batch):
        tensors = {
            "old_log_probs": torch.full_like(batch.batch["responses"], -1., dtype=torch.float),
            "entropys": torch.ones_like(batch.batch["responses"], dtype=torch.float),
        }
        if batch.meta_info.get("paw_compute_obs_use"):
            if "wm_use_source_slot" in batch.batch:
                values = [.3, .1, .2, .05, .1, .02]
                if batch.meta_info["task_runtime"]["task_id"] == "webshop":
                    values = [.1, .3, .05, .2, .02, .1]
                tensors["wm_use_mass"] = torch.tensor([values] * len(batch))
            else:
                tensors["wm_use_mass"] = torch.ones(len(batch), 128)
        return DataProto.from_dict(tensors, meta_info={"paw_probe_time_s": .125} if "wm_use_mass" in tensors else {})

    def update_actor(self, batch):
        assert torch.isfinite(batch.batch["advantages"]).all()
        assert batch.batch["advantages"].min() < 0 < batch.batch["advantages"].max()
        self.requests.append(deepcopy(batch.meta_info["task_runtime"]))
        self.updates += 1
        return DataProto(meta_info={"metrics": {"actor/test_update": [1.]}})

    def joint_update_actor(self, *batches):
        for batch in batches:
            assert torch.isfinite(batch.batch["advantages"]).all()
            self.requests.append(deepcopy(batch.meta_info["task_runtime"]))
            if "wm_ep_rmax" in batch.meta_info:
                assert "wm_ep_group_mean" in batch.batch
                assert batch.meta_info["wm_ep_rmax"] > 0
            if "wm_use_source_slot" in batch.batch:
                assert "wm_use_mass" not in batch.batch
                assert "wm_ep_group_mean" not in batch.batch
                assert torch.isfinite(batch.batch["wm_use_token_resp"]).all()
                assert batch.batch["wm_use_token_resp"].max() > 0
        self.updates += 1
        return DataProto(meta_info={"metrics": {"joint/actor/grad_norm": [1.]}})

    def save_checkpoint(self, local_path, remote_path, step, **kwargs):
        Path(local_path).mkdir(parents=True, exist_ok=True)
        torch.save({"updates": self.updates}, Path(local_path) / "fake_actor.pt")
        self.saved.append(step)

    def load_checkpoint(self, local_path, **kwargs):
        self.updates = torch.load(Path(local_path) / "fake_actor.pt", weights_only=True)["updates"]
        self.loaded.append(local_path)


class _ReferenceWorker:
    def __init__(self):
        self.requests = []

    def compute_ref_log_prob(self, batch):
        self.requests.append(deepcopy(batch.meta_info["task_runtime"]))
        return DataProto.from_dict({"ref_log_prob": torch.full_like(batch.batch["responses"], -1., dtype=torch.float)})


@pytest.fixture
def cpu_training(monkeypatch):
    from verl.trainer.ppo import ray_trainer
    from verl.utils import tracking

    logs = []

    class _Tracking:
        def __init__(self, **kwargs):
            pass

        def log(self, data, step):
            logs.append((step, data.copy()))

        def finish(self):
            pass

    monkeypatch.setattr(tracking, "Tracking", _Tracking)
    for name in ("compute_data_metrics", "compute_timing_metrics", "compute_throughout_metrics"):
        monkeypatch.setattr(ray_trainer, name, lambda **kwargs: {})
    return logs


def _config(tmp_path, mode="grpo", steps=4):
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_alfworld_webshop_mixed")
    observation, paw, weight = MODES[mode]
    cfg.actor_rollout_ref.actor.observation_prediction.enabled = observation
    cfg.actor_rollout_ref.actor.paw.enabled = paw
    cfg.actor_rollout_ref.actor.paw.use_weight.enabled = weight
    cfg.actor_rollout_ref.actor.paw.use_weight.loss_form = "gce"
    cfg.actor_rollout_ref.actor.paw.use_weight.mass_norm = "token"
    cfg.actor_rollout_ref.actor.paw.use_weight.min_segments = 1
    cfg.actor_rollout_ref.actor.paw.use_weight.log_examples_n = 0
    cfg.trainer.default_local_dir = str(tmp_path)
    cfg.trainer.resume_mode = "disable"
    cfg.trainer.balance_batch = False
    cfg.trainer.total_training_steps = steps
    cfg.trainer.test_freq = 2
    cfg.trainer.save_freq = 2
    return cfg


def _trainer(tmp_path, mode="grpo", steps=4, config=None):
    cfg = config or _config(tmp_path, mode, steps)
    tasks = {
        name: TaskRuntime(
            name=name, config=task_config, envs=CountingEnvironment(_Environment()),
            val_envs=CountingEnvironment(_Environment()), collector=_Collector(name, task_config),
            val_dataset=_PlaceholderDataset(128 if name == "alfworld" else 256), model_max_length=32768,
            train_dataset=(_SearchDataset(12) if name == "search" else
                           _PlaceholderDataset(4) if "train_files" in cfg.env.mixed.tasks[name].data else None),
            actor_entropy_override=name == "search",
            validation_sampling_override=name == "search",
        )
        for name, task_config in resolve_task_configs(cfg).items()
    }
    first = next(iter(tasks.values()))
    tokenizer = _Tokenizer()
    reward = EpisodeRewardManager(tokenizer, num_examine=0)
    trainer = RayPPOTrainer(
        config=cfg, tokenizer=tokenizer, role_worker_mapping={Role.ActorRollout: object, Role.RefPolicy: object},
        resource_pool_manager=SimpleNamespace(get_n_gpus=lambda: 2),
        reward_fn=reward, val_reward_fn=reward, train_dataset=_PlaceholderDataset(16),
        val_dataset=first.val_dataset, collate_fn=collate_fn, envs=first.envs, val_envs=first.val_envs,
        traj_collector=first.collector, task_contexts=tasks,
    )
    trainer.actor_rollout_wg, trainer.ref_policy_wg = _ActorWorker(), _ReferenceWorker()
    trainer.async_rollout_mode = False
    return trainer


@pytest.mark.parametrize("mode", ["grpo", "observation", "v4"])
@pytest.mark.parametrize("config_name", ["ppo_alfworld_search_joint", "ppo_alfworld_webshop_search_joint"])
def test_search_joint_uses_independent_data_and_restores_iterator(cpu_training, tmp_path, mode, config_name):
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name=config_name)
    cfg.trainer.default_local_dir = str(tmp_path)
    cfg.trainer.resume_mode = "disable"
    cfg.trainer.total_training_steps = 5
    cfg.trainer.save_freq = 2
    cfg.trainer.temp_save_freq = -1
    cfg.trainer.test_freq = -1
    cfg.actor_rollout_ref.actor.gradient_diagnostics.enabled = False
    actor = cfg.actor_rollout_ref.actor
    actor.observation_prediction.enabled = mode != "grpo"
    if mode == "v4":
        actor.paw.enabled = True
        actor.paw.loss_type = "use_v4"
        actor.paw.selection_ratio = 1.0
        actor.paw.reward_adaptive = False
        actor.paw.use_weight.enabled = True
        actor.paw.use_weight.method = "v4"
    cfg.env.mixed.tasks.search.data.train_batch_size = 4
    trainer = _trainer(tmp_path, config=cfg)
    trainer.val_reward_fn = None
    trainer.fit()
    search = trainer.task_contexts["search"]
    questions = [call["questions"] for call in search.collector.calls]
    assert len(questions) == 5
    assert all(len(batch) == 4 for batch in questions)
    assert sorted(question for batch in questions[:3] for question in batch) == sorted(map(str, range(12)))
    assert search.request_parameters["entropy_coeff"] == 0
    assert not search.request_parameters["val_kwargs"]["do_sample"]
    assert search.request_parameters["observation_prediction_enabled"] == (mode != "grpo")

    resumed_cfg = deepcopy(cfg)
    resumed_cfg.trainer.resume_mode = "resume_path"
    resumed_cfg.trainer.resume_from_path = str(tmp_path / "global_step_2")
    resumed = _trainer(tmp_path, config=resumed_cfg)
    resumed.val_reward_fn = None
    resumed.fit()
    resumed_search = resumed.task_contexts["search"]
    assert [call["questions"] for call in resumed_search.collector.calls] == questions[2:]
    assert resumed_search.envs.env.skipped == []
    assert resumed_search.completed_updates == search.completed_updates == 5
    assert all(task.completed_updates == 5 for task in resumed.task_contexts.values())
    assert [r["task_id"] for r in resumed.actor_rollout_wg.requests[:len(cfg.env.mixed.task_order)]] == list(cfg.env.mixed.task_order)


def _v3_config(tmp_path, steps=4):
    cfg = _config(tmp_path, mode="weight_v1", steps=steps)
    cfg.env.mixed.update_mode = "joint"
    cfg.actor_rollout_ref.actor.paw.loss_type = "use_v3"
    cfg.actor_rollout_ref.actor.paw.use_weight.method = "v3"
    # Inherited PAW options must never influence the v3 path.
    cfg.actor_rollout_ref.actor.paw.reward_adaptive = True
    cfg.actor_rollout_ref.actor.paw.cmae_threshold = "unused"
    return cfg


def test_joint_fit_aggregates_gradient_norms_from_all_updates(cpu_training, tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, steps=1)
    trainer.config.env.mixed.update_mode = "joint"
    trainer.actor_rollout_wg.world_size = 2
    norms = iter([1.0, 3.0, 8.0])

    def prepare(task, batch_dict, task_runtime):
        return DataProto.from_dict({"values": torch.arange(192).unsqueeze(-1)}), {}

    def update(alfworld, webshop):
        norm = next(norms)
        return DataProto(meta_info={"metrics": {"joint/actor/grad_norm": [norm, norm]}})

    monkeypatch.setattr(trainer, "_prepare_joint_task_batch", prepare)
    monkeypatch.setattr(trainer.actor_rollout_wg, "joint_update_actor", update, raising=False)
    monkeypatch.setattr(trainer, "_load_checkpoint", lambda: None)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda **kwargs: None)
    monkeypatch.setattr(trainer, "_validate", lambda: {})
    trainer.fit()

    metrics = next(metrics for step, metrics in cpu_training if step == 1)
    assert metrics["joint/actor/grad_norm"] == pytest.approx(4.0)
    assert metrics["joint/actor/grad_norm_min"] == 1.0
    assert metrics["joint/actor/grad_norm_max"] == 8.0
    assert metrics["joint/actor/grad_norm_last"] == 8.0
    assert metrics["joint/actor/grad_norm_count"] == 3
    assert metrics["training/joint_optimizer_steps"] == 3


@pytest.mark.parametrize("mode", [*MODES, "v3"])
@pytest.mark.parametrize("test_before_interval", [False, True])
def test_actual_fit_alternates_and_validates_each_task(cpu_training, tmp_path, mode, test_before_interval):
    if mode == "v3":
        cfg = _v3_config(tmp_path)
        cfg.env.mixed.update_mode = "round_robin"
        OmegaConf.update(cfg, "env.mixed.tasks.webshop.actor_rollout_ref.actor.paw.loss_coefficient", 0.4, force_add=True)
        trainer = _trainer(tmp_path, config=cfg)
    else:
        trainer = _trainer(tmp_path, mode)
    trainer.config.trainer.test_before_interval = test_before_interval
    trainer.fit()
    requests = trainer.actor_rollout_wg.requests
    assert [r["task_id"] for r in requests] == ["alfworld", "webshop"] * 2
    if mode == "v3":
        assert [r["paw_loss_coefficient"] for r in requests] == [1.0, 0.4] * 2
    for request, expected in zip(requests, [(256, 32, 32, 32, 2048), (64, 8, 16, 16, 4096)] * 2):
        assert tuple(request[k] for k in (
            "actor_ppo_mini_batch_size", "actor_ppo_micro_batch_size_per_gpu",
            "rollout_log_prob_micro_batch_size_per_gpu", "ref_log_prob_micro_batch_size_per_gpu",
            "max_prompt_length",
        )) == expected
        assert request["max_response_length"] == 512
    assert trainer.ref_policy_wg.requests == requests
    assert trainer.actor_rollout_wg.saved == [2, 4]
    assert [t.completed_updates for t in trainer.task_contexts.values()] == [2, 2]
    assert len(trainer.train_dataloader) == 1
    expected_steps = [1, 2, 3, 4] if test_before_interval else [2, 4]
    for task, batches in zip(trainer.task_contexts.values(), [1, 2]):
        calls = [call for call in task.collector.calls if not call["train"]]
        assert len(calls) == len(expected_steps) * batches
        assert all(call["runtime"] == task.request_parameters for call in calls)
    assert [step for step, metrics in cpu_training if "val/alfworld/success_rate" in metrics] == expected_steps
    assert all("val/webshop/success_rate" in metrics for step, metrics in cpu_training if step in expected_steps)
    for step, metrics in cpu_training:
        if step in expected_steps:
            assert metrics["val/success_rate_sum"] == pytest.approx(1.0)
        else:
            assert "val/success_rate_sum" not in metrics
        task_name = ["alfworld", "webshop"][(step - 1) % 2]
        assert f"train/{task_name}/actor/test_update" in metrics
        assert metrics["training/task_index"] == (step - 1) % 2
        assert "actor/test_update" not in metrics


@pytest.mark.parametrize("seeds", [None, [], [0, 1]])
def test_mixed_validation_logs_success_rate_sum(cpu_training, tmp_path, seeds):
    trainer = _trainer(tmp_path)
    trainer.config.trainer.val_seeds = seeds
    metrics = trainer._validate()
    assert metrics["val/success_rate_sum"] == pytest.approx(
        metrics["val/alfworld/success_rate"] + metrics["val/webshop/success_rate"]
    )
    assert metrics["val/success_rate_sum"] == pytest.approx(1.0)


def test_default_budget_runs_320_steps_with_160_updates_per_environment(cpu_training, tmp_path):
    cfg = _config(tmp_path, steps=None)
    cfg.trainer.test_freq, cfg.trainer.save_freq = 20, 20
    trainer = _trainer(tmp_path, config=cfg)
    trainer.fit()
    assert trainer.total_training_steps == trainer.actor_rollout_wg.updates == 320
    assert [t.completed_updates for t in trainer.task_contexts.values()] == [160, 160]
    assert [r["task_id"] for r in trainer.actor_rollout_wg.requests] == ["alfworld", "webshop"] * 160
    assert trainer.actor_rollout_wg.saved == list(range(20, 321, 20))
    assert [t.val_envs.reset_count for t in trainer.task_contexts.values()] == [32, 64]


def test_resume_old_validation_schedule_uses_saved_progress(cpu_training, tmp_path):
    cfg = _config(tmp_path, steps=20)
    cfg.trainer.test_freq = cfg.trainer.save_freq = 20
    cfg.trainer.test_before_interval = False
    original = _trainer(tmp_path, config=cfg)
    original.fit()
    assert [t.val_envs.reset_count for t in original.task_contexts.values()] == [1, 2]

    cfg.trainer.total_training_steps = 40
    cfg.trainer.test_before_interval = True
    cfg.trainer.resume_mode = "resume_path"
    cfg.trainer.resume_from_path = str(tmp_path / "global_step_20")
    resumed = _trainer(tmp_path, config=cfg)
    resumed.global_steps = 0
    resumed._load_checkpoint()
    assert [t.val_envs.reset_count for t in resumed.task_contexts.values()] == [1, 2]
    assert [t.val_envs.env.skipped for t in resumed.task_contexts.values()] == [[1], [2]]
    # fit reloads the checkpoint, so use fresh environments.
    resumed = _trainer(tmp_path, config=cfg)
    cpu_training.clear()
    resumed.fit()
    assert [step for step, metrics in cpu_training if "val/alfworld/success_rate" in metrics] == [39, 40]
    assert [t.val_envs.reset_count for t in resumed.task_contexts.values()] == [3, 6]
    assert resumed.actor_rollout_wg.saved == [40]


@pytest.mark.parametrize("checkpoint_step", [3, 4])
def test_checkpoint_resume_restores_task_rng_and_actual_reset_counts(cpu_training, tmp_path, checkpoint_step):
    trainer = _trainer(tmp_path, mode="observation", steps=checkpoint_step)
    trainer.fit()
    checkpoint = tmp_path / f"global_step_{checkpoint_step}"
    state = torch.load(checkpoint / "mixed_state.pt", weights_only=False)
    expected_updates = [(checkpoint_step + 1) // 2, checkpoint_step // 2]
    assert [s["completed_updates"] for s in state["tasks"].values()] == expected_updates
    assert [s["train_resets"] for s in state["tasks"].values()] == [expected_updates[0] * 2, expected_updates[1] * 3]
    expected_rng = {name: task.paw_use_rng.random(4) for name, task in trainer.task_contexts.items()}
    expected_python, expected_numpy, expected_torch = random.random(), np.random.random(4), torch.rand(4)

    cfg = _config(tmp_path, mode="observation", steps=6)
    cfg.trainer.resume_mode, cfg.trainer.resume_from_path = "resume_path", str(checkpoint)
    resumed = _trainer(tmp_path, config=cfg)
    resumed.global_steps = 0
    resumed._load_checkpoint()
    assert resumed.global_steps == checkpoint_step
    assert random.random() == expected_python
    assert np.array_equal(np.random.random(4), expected_numpy)
    assert torch.equal(torch.rand(4), expected_torch)
    for name, task in resumed.task_contexts.items():
        saved = state["tasks"][name]
        assert task.envs.env.skipped == [saved["train_resets"]]
        assert task.envs.reset_count == saved["train_resets"]
        assert task.val_envs.env.skipped == [saved["val_resets"][""]]
        assert np.array_equal(task.paw_use_rng.random(4), expected_rng[name])
    # Reload inside fit from a fresh environment to avoid intentionally skipping twice.
    resumed = _trainer(tmp_path, config=cfg)
    resumed.fit()
    expected_tasks = [["alfworld", "webshop"][(step - 1) % 2] for step in range(checkpoint_step + 1, 7)]
    assert [r["task_id"] for r in resumed.actor_rollout_wg.requests] == expected_tasks
    assert resumed.actor_rollout_wg.updates == 6
    assert [t.completed_updates for t in resumed.task_contexts.values()] == [3, 3]
    assert [t.envs.reset_count for t in resumed.task_contexts.values()] == [6, 9]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("historical", ["baseline", "current"])
def test_resume_accepts_frozen_historical_signatures(cpu_training, tmp_path, capsys, mode, historical):
    signatures = json.loads((Path(__file__).parent / "fixtures/mixed_checkpoint_signatures.json").read_text())["signatures"]
    config = _config(tmp_path, mode=mode, steps=2)
    if historical == "current" and mode != "weight_v1":
        config.actor_rollout_ref.actor.paw.use_weight.loss_form = "mult"
        config.actor_rollout_ref.actor.paw.use_weight.min_segments = 2
    original = _trainer(tmp_path, config=config)
    original.fit()
    checkpoint = tmp_path / "global_step_2"
    state = torch.load(checkpoint / "mixed_state.pt", weights_only=False)
    # These hashes were frozen using the d6403d6 implementation, not the helper under test.
    assert state["signature"] == signatures[mode][historical]
    config = _config(tmp_path, mode=mode, steps=4)
    if historical == "baseline" and mode != "weight_v1":
        config.actor_rollout_ref.actor.paw.use_weight.loss_form = "mult"
        config.actor_rollout_ref.actor.paw.use_weight.min_segments = 2
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(checkpoint)
    requested_paw = OmegaConf.to_container(config.actor_rollout_ref.actor.paw, resolve=True)
    resumed = _trainer(tmp_path, config=config)
    resumed._load_checkpoint()
    assert resumed.actor_rollout_wg.loaded == [str(checkpoint / "actor")]
    assert resumed.global_steps == 2
    assert all(OmegaConf.to_container(task.config.actor_rollout_ref.actor.paw, resolve=True) == requested_paw
               for task in resumed.task_contexts.values())
    if mode != "weight_v1":
        assert "Accepted historical loss_form/min_segments defaults" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["paw", "weight_v1"])
@pytest.mark.parametrize("saved,requested,compatible", [
    (None, False, True), (False, None, True), (True, True, True),
    (False, True, False), (True, False, False),
])
def test_resume_selector_valid_only_compatibility(cpu_training, tmp_path, mode, saved, requested, compatible):
    def config_for(value, steps):
        config = _config(tmp_path, mode=mode, steps=steps)
        if value is None:
            with open_dict(config.actor_rollout_ref.actor.paw):
                del config.actor_rollout_ref.actor.paw.selector_valid_only
        else:
            config.actor_rollout_ref.actor.paw.selector_valid_only = value
        return config

    original = _trainer(tmp_path, config=config_for(saved, 2))
    original.fit()
    config = config_for(requested, 4)
    config.trainer.resume_mode = "auto"
    resumed = _trainer(tmp_path, config=config)
    if compatible:
        resumed._load_checkpoint()
        assert len(resumed.actor_rollout_wg.loaded) == 1
    else:
        with pytest.raises(ValueError, match="does not match"):
            resumed._load_checkpoint()
        assert resumed.actor_rollout_wg.loaded == []


def test_selector_valid_only_does_not_change_signature_when_paw_disabled(tmp_path):
    config = _config(tmp_path)
    original = _trainer(tmp_path, config=config)
    config.actor_rollout_ref.actor.paw.selector_valid_only = True
    changed = _trainer(tmp_path, config=config)
    assert mixed_config_signature(original.task_contexts) == mixed_config_signature(changed.task_contexts)


@pytest.mark.parametrize("change", ["mode", "batch", "order", "selector_ratio", "inactive_weight_other"])
def test_resume_rejects_incompatible_config_before_loading_workers(cpu_training, tmp_path, change):
    original = _trainer(tmp_path, steps=2)
    original.fit()
    cfg = _config(tmp_path, steps=4)
    cfg.trainer.resume_mode = "auto"
    if change == "mode":
        cfg.actor_rollout_ref.actor.observation_prediction.enabled = True
    elif change == "batch":
        cfg.env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_mini_batch_size = 128
    elif change == "order":
        cfg.env.mixed.task_order = ["webshop", "alfworld"]
    elif change == "selector_ratio":
        cfg.actor_rollout_ref.actor.paw.selection_ratio = 0.5
    else:
        cfg.actor_rollout_ref.actor.paw.use_weight.q_min = 0.8
    resumed = _trainer(tmp_path, config=cfg)
    with pytest.raises(ValueError, match="does not match"):
        resumed._load_checkpoint()
    assert resumed.actor_rollout_wg.loaded == []


@pytest.mark.parametrize("field,value", [("loss_form", "mult"), ("min_segments", 2)])
def test_resume_never_relaxes_enabled_weight_parameters(cpu_training, tmp_path, field, value):
    original = _trainer(tmp_path, mode="weight_v1", steps=2)
    original.fit()
    config = _config(tmp_path, mode="weight_v1", steps=4)
    config.actor_rollout_ref.actor.paw.use_weight[field] = value
    config.trainer.resume_mode = "auto"
    resumed = _trainer(tmp_path, config=config)
    with pytest.raises(ValueError, match="does not match"):
        resumed._load_checkpoint()
    assert resumed.actor_rollout_wg.loaded == []


@pytest.mark.parametrize("corruption", [None, "global_step", "completed_updates", "train_resets"])
def test_joint_resume_validates_each_task_progress(cpu_training, tmp_path, corruption):
    original = _trainer(tmp_path, steps=3)
    original.fit()
    # Save a joint checkpoint with both tasks updated at every global step.
    original.config.env.mixed.update_mode = "joint"
    original.global_steps = 3
    for task in original.task_contexts.values():
        task.completed_updates = 3
    original._save_checkpoint()
    checkpoint = tmp_path / "global_step_3"
    state_path = checkpoint / "mixed_state.pt"
    state = torch.load(state_path, weights_only=False)
    assert [task["completed_updates"] for task in state["tasks"].values()] == [3, 3]
    if corruption == "global_step":
        state["global_step"] = 2
    elif corruption == "completed_updates":
        state["tasks"]["webshop"]["completed_updates"] = 2
    elif corruption == "train_resets":
        state["tasks"]["webshop"]["train_resets"] = 2
    if corruption is not None:
        torch.save(state, state_path)

    cfg = _config(tmp_path, steps=4)
    cfg.env.mixed.update_mode = "joint"
    cfg.trainer.resume_mode = "resume_path"
    cfg.trainer.resume_from_path = str(checkpoint)
    resumed = _trainer(tmp_path, config=cfg)
    if corruption is not None:
        with pytest.raises(ValueError, match="counters"):
            resumed._load_checkpoint()
        assert resumed.actor_rollout_wg.loaded == []
    else:
        resumed._load_checkpoint()
        assert resumed.global_steps == 3
        assert [task.completed_updates for task in resumed.task_contexts.values()] == [3, 3]
        assert resumed.actor_rollout_wg.loaded == [str(checkpoint / "actor")]
        assert [task.envs.reset_count for task in resumed.task_contexts.values()] == [4, 3]


@pytest.mark.parametrize("corruption", ["missing", "wrong_counts"])
def test_resume_rejects_missing_or_inconsistent_mixed_state(cpu_training, tmp_path, corruption):
    original = _trainer(tmp_path, steps=3)
    original.fit()
    state_path = tmp_path / "global_step_3/mixed_state.pt"
    if corruption == "missing":
        state_path.unlink()
    else:
        state = torch.load(state_path, weights_only=False)
        # Sum still equals 3, but these counts cannot arise from round-robin.
        state["tasks"]["alfworld"]["completed_updates"] = 1
        state["tasks"]["webshop"]["completed_updates"] = 2
        torch.save(state, state_path)
    cfg = _config(tmp_path, steps=4)
    cfg.trainer.resume_mode = "auto"
    resumed = _trainer(tmp_path, config=cfg)
    with pytest.raises(ValueError):
        resumed._load_checkpoint()
    assert resumed.actor_rollout_wg.loaded == []


@pytest.mark.parametrize("enabled,paw,expected", [(None, False, False), (None, True, True), (False, False, False), (True, False, True), (True, True, True)])
def test_observation_switch_and_legacy_defaults(enabled, paw, expected):
    assert observation_prediction_enabled({"paw": {"enabled": paw}, "observation_prediction": {"enabled": enabled}}) is expected


@pytest.mark.parametrize("enabled", ["false", "true", 0, 1])
def test_observation_switch_rejects_non_boolean_values(enabled):
    with pytest.raises(ValueError, match="bool"):
        observation_prediction_enabled({"observation_prediction": {"enabled": enabled}})


def test_observation_ce_randomly_selects_target_tokens(monkeypatch):
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({
        "actor_rollout_ref": {"actor": {
            "observation_prediction": {"token_selection_ratio": 0.5},
        }},
    })
    trainer._current_task = None
    batch = DataProto.from_dict({
        "responses": torch.zeros((2, 4), dtype=torch.long),
        "input_ids": torch.zeros((2, 5), dtype=torch.long),
        "wm_loss_mask_resp": torch.tensor([[1., 1., 0., 0.], [0., 1., 1., 0.]]),
        "wm_obs_mask_resp": torch.tensor([[1., 1., 0., 0.], [0., 1., 1., 0.]]),
    })
    random_values = torch.tensor([
        [0.0, 0.1, 0.9, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.9, 0.0],
    ])
    monkeypatch.setattr(torch, "rand", lambda shape, device=None: random_values.to(device=device))

    metrics = {}
    trainer._prepare_observation_masks(batch, metrics, paw_enabled=False)

    expected = torch.tensor([[0., 1., 0., 0., 0.], [0., 0., 1., 0., 0.]])
    assert torch.equal(batch.batch["world_model_mask"], expected)
    assert metrics["observation/token_selection_ratio"] == 0.5
    assert metrics["observation/supervised_tokens"] == 2.0


@pytest.mark.parametrize("key,value,error", [
    ("env.mixed.task_order", ["alfworld", "alfworld"], "exactly once"),
    ("algorithm.adv_estimator", "gae", "GRPO"),
    ("actor_rollout_ref.rollout.mode", "async", "synchronous"),
    ("actor_rollout_ref.actor.strategy", "megatron", "FSDP"),
    ("actor_rollout_ref.rollout.name", "hf", "vLLM"),
    ("env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", 0, "micro batch"),
    ("actor_rollout_ref.actor.paw.enabled", True, "requires observation"),
])
def test_mixed_configuration_validation(tmp_path, key, value, error):
    cfg = _config(tmp_path)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match=error):
        resolve_task_configs(cfg)


def test_mixed_configuration_accepts_short_micro_batches(tmp_path):
    cfg = _config(tmp_path)
    cfg.env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_mini_batch_size = 70
    cfg.env.mixed.tasks.webshop.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 8
    tasks = resolve_task_configs(cfg)
    assert tasks["webshop"].actor_rollout_ref.actor.ppo_mini_batch_size == 70


@pytest.mark.parametrize("mode", ["grpo", "observation"])
@pytest.mark.parametrize("task_name", ["alfworld", "webshop"])
def test_joint_gigpo_uses_unpadded_trajectory_groups(cpu_training, tmp_path, monkeypatch, task_name, mode):
    from gigpo.core_gigpo import compute_gigpo_outcome_advantage

    cfg = _config(tmp_path, mode=mode)
    cfg.env.mixed.update_mode = "joint"
    cfg.algorithm.adv_estimator = "gigpo"
    trainer = _trainer(tmp_path, config=cfg)
    trainer.global_steps = 1
    task = trainer.task_contexts[task_name]
    collect = task.collector.multi_turn_loop

    def collect_three(**kwargs):
        rows = collect(**kwargs)[:3]
        rows.non_tensor_batch.update(
            uid=np.array(["prompt"] * 3), traj_uid=np.array(["a", "b", "a"]),
            anchor_obs=np.array(["room"] * 3), rewards=np.array([0., 3., 2.]),
            active_masks=np.ones(3), episode_rewards=np.array([2., 3., 2.]),
        )
        return rows

    monkeypatch.setattr(task.collector, "multi_turn_loop", collect_three)
    batch, _ = trainer._prepare_joint_task_batch(task, next(iter(trainer.train_dataloader)))
    real = batch[:3]
    expected_returns = torch.tensor([2., 3., 2.])
    torch.testing.assert_close(real.batch["step_rewards"], expected_returns)
    expected, _, _ = compute_gigpo_outcome_advantage(
        real.batch["token_level_rewards"], expected_returns, real.batch["response_mask"],
        real.non_tensor_batch["anchor_obs"], real.non_tensor_batch["uid"],
        real.non_tensor_batch["traj_uid"], real.non_tensor_batch["episode_rewards"],
    )
    torch.testing.assert_close(batch.batch["advantages"], torch.cat([expected, expected[:1]]))
    assert expected[:, :2].abs().sum() > 0
    assert not expected[:, 2:].any()
    if mode == "observation":
        assert torch.all(real.batch["world_model_mask"][:, -2:] == 1)
        assert not real.batch["world_model_mask"][:, :-2].any()


@pytest.mark.parametrize("rows", [34, 35])
@pytest.mark.parametrize("mode", ["grpo", "observation", "paw"])
def test_joint_preparation_only_pads_to_rank_count(cpu_training, tmp_path, monkeypatch, rows, mode):
    trainer = _trainer(tmp_path, mode=mode)
    trainer.actor_rollout_wg.world_size = 2
    trainer.global_steps = 1
    task = trainer.task_contexts["webshop"]
    collect = task.collector.multi_turn_loop

    def collect_short(**kwargs):
        return collect(**kwargs).slice(0, rows)

    monkeypatch.setattr(task.collector, "multi_turn_loop", collect_short)
    batch_dict = next(iter(trainer.train_dataloader))
    batch, _ = trainer._prepare_joint_task_batch(task, batch_dict)
    assert len(batch) == rows + rows % 2
    assert batch.batch["old_log_probs"].shape[0] == len(batch)
    assert batch.batch["ref_log_prob"].shape[0] == len(batch)
    assert torch.isfinite(batch.batch["advantages"]).all()


@pytest.mark.parametrize("future_count", [1, 2, 3])
@pytest.mark.parametrize("include_think", [False, True])
def test_joint_v3_maps_full_tasks_before_splitting(cpu_training, tmp_path, monkeypatch, future_count, include_think):
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.joint_update import split_joint_batches

    cfg = _v3_config(tmp_path)
    cfg.actor_rollout_ref.actor.paw.use_weight.future_action_count = future_count
    cfg.actor_rollout_ref.actor.paw.use_weight.include_think_in_query = include_think
    trainer = _trainer(tmp_path, config=cfg)
    monkeypatch.setattr(ray_trainer, "_lookup_env_rmax", lambda *args: pytest.fail("v3 requested reward normalization"))
    compute = trainer.actor_rollout_wg.compute_log_prob
    requests = []

    def probe(batch):
        assert batch.meta_info["paw_compute_obs_use"]
        # The first appended token stays attended to preserve packed-row labels.
        assert batch.batch["attention_mask"][:, -3].all()
        assert not batch.batch["attention_mask"][:, -2:].any()
        requests.append(batch.meta_info["task_runtime"]["task_id"])
        return compute(batch)

    monkeypatch.setattr(trainer.actor_rollout_wg, "compute_log_prob", probe)
    reference = trainer.ref_policy_wg.compute_ref_log_prob

    def ref(batch):
        assert "paw_compute_obs_use" not in batch.meta_info
        assert "wm_use_mass" not in batch.batch
        assert "wm_use_token_resp" in batch.batch
        return reference(batch)

    monkeypatch.setattr(trainer.ref_policy_wg, "compute_ref_log_prob", ref)
    prepared = []
    for task in trainer.task_contexts.values():
        batch, metrics = trainer._prepare_joint_task_batch(task, next(iter(trainer.train_dataloader)))
        assert "paw_compute_obs_use" not in batch.meta_info and "paw_probe_time_s" not in batch.meta_info
        assert "wm_use_mass" not in batch.batch and "wm_ep_group_mean" not in batch.batch
        assert "wm_ep_rmax" not in batch.meta_info
        assert torch.all(batch.batch["attention_mask"] == 1)
        assert metrics["timing_s/paw_use_probe"] == .125
        assert metrics["paw_use_v3/future_reads_mean"] == pytest.approx({1: .75, 2: 1.25, 3: 1.5}[future_count])
        use = batch.batch["wm_use_token_resp"]
        assert torch.isfinite(use).all() and use.min() >= 0 and use.max() > 0
        assert use[torch.as_tensor(batch.non_tensor_batch["step_idx"] == 3)].count_nonzero() == 0
        prepared.append(batch)
    assert requests == ["alfworld", "webshop"]
    torch.testing.assert_close(prepared[0].batch["wm_use_token_resp"][:, 3], prepared[1].batch["wm_use_token_resp"][:, 4])
    assert prepared[0].batch["wm_use_token_resp"][:, 4].count_nonzero() == 0
    assert prepared[1].batch["wm_use_token_resp"][:, 3].count_nonzero() == 0
    chunks_a, chunks_w, _ = split_joint_batches(*prepared, alfworld_max_mini_batch=32,
        webshop_max_mini_batch=16, alfworld_alignment=2, webshop_alignment=2)
    for chunks, original in zip((chunks_a, chunks_w), prepared):
        torch.testing.assert_close(torch.cat([chunk.batch["wm_use_token_resp"] for chunk in chunks]), original.batch["wm_use_token_resp"])


@pytest.mark.parametrize("case", ["query", "mask", "padding"])
def test_joint_v3_empty_evidence_and_dp_padding(cpu_training, tmp_path, monkeypatch, case):
    trainer = _trainer(tmp_path, config=_v3_config(tmp_path))
    task = next(iter(trainer.task_contexts.values()))
    collect = task.collector.multi_turn_loop

    def rollout(**kwargs):
        batch = collect(**kwargs)
        if case == "padding":
            return batch.slice(0, 7)
        if case == "mask":
            batch.batch["wm_loss_mask_resp"].zero_()
        else:
            batch.batch["wm_action_query_mask"].zero_()
            batch.batch["wm_think_action_query_mask"].zero_()
        return batch

    monkeypatch.setattr(task.collector, "multi_turn_loop", rollout)
    batch, metrics = trainer._prepare_joint_task_batch(task, next(iter(trainer.train_dataloader)))
    use = batch.batch["wm_use_token_resp"]
    if case == "padding":
        assert len(batch) == 8
        assert use[-1].count_nonzero() == 0
        # Seven original rows contain one four-step and one three-step trajectory.
        assert metrics["paw_use_v3/future_reads_mean"] == pytest.approx(9 / 7)
        assert use.max() > 0
    else:
        assert use.count_nonzero() == 0
    assert torch.isfinite(use).all()


def test_joint_v3_probe_failure_restores_attention_and_metadata(cpu_training, tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, config=_v3_config(tmp_path))
    seen = []

    def fail(batch):
        seen.append(batch)
        assert batch.meta_info["paw_compute_obs_use"]
        assert batch.batch["attention_mask"][:, -3].all()
        assert not batch.batch["attention_mask"][:, -2:].any()
        raise RuntimeError("injected probe failure")

    monkeypatch.setattr(trainer.actor_rollout_wg, "compute_log_prob", fail)
    with pytest.raises(RuntimeError, match="injected probe failure"):
        trainer._prepare_joint_task_batch(next(iter(trainer.task_contexts.values())), next(iter(trainer.train_dataloader)))
    assert len(seen) == 1 and "paw_compute_obs_use" not in seen[0].meta_info
    assert torch.all(seen[0].batch["attention_mask"] == 1)


@pytest.mark.parametrize("adaptive", [False, True])
def test_joint_paw_preparation_keeps_rewards_and_masks_per_task(cpu_training, tmp_path, monkeypatch, adaptive):
    from verl.trainer.ppo import ray_trainer
    from verl.trainer.ppo.joint_update import split_joint_batches

    cfg = _config(tmp_path, mode="paw")
    cfg.env.mixed.update_mode = "joint"
    cfg.actor_rollout_ref.actor.paw.reward_adaptive = adaptive
    trainer = _trainer(tmp_path, config=cfg)
    monkeypatch.setitem(ray_trainer.ENV_MAX_REWARDS, "webshop", 20.0)
    prepared = []
    for task, score in zip(trainer.task_contexts.values(), (10.0, 4.0)):
        collect = task.collector.multi_turn_loop

        def collect_rewards(*, _collect=collect, _score=score, **kwargs):
            batch = _collect(**kwargs)
            batch.non_tensor_batch["episode_rewards"].fill(_score)
            return batch

        monkeypatch.setattr(task.collector, "multi_turn_loop", collect_rewards)
        batch, metrics = trainer._prepare_joint_task_batch(task, next(iter(trainer.train_dataloader)))
        assert torch.equal(batch.batch["response_mask"][:, 2:], torch.zeros(len(batch), 3))
        if adaptive:
            assert torch.all(batch.batch["wm_ep_group_mean"] == score)
            assert batch.meta_info["wm_ep_rmax"] == (10.0 if task.name == "alfworld" else 20.0)
            assert metrics["paw_filter/reward_zero_rows"] == (len(batch) if score == 10 else 0)
        else:
            assert "wm_ep_group_mean" not in batch.batch and "wm_ep_rmax" not in batch.meta_info
        assert batch.batch["world_model_mask"].sum() == (0 if adaptive and score == 10 else 2)
        prepared.append(batch)
    chunks_a, chunks_w, _ = split_joint_batches(*prepared, alfworld_alignment=2, webshop_alignment=2)
    if adaptive:
        for chunk in chunks_a:
            assert chunk.meta_info["wm_ep_rmax"] == 10.0
            assert torch.all(chunk.batch["wm_ep_group_mean"] == 10.0)
        for chunk in chunks_w:
            assert chunk.meta_info["wm_ep_rmax"] == 20.0
            assert torch.all(chunk.batch["wm_ep_group_mean"] == 4.0)


@pytest.mark.parametrize("use_v3", [False, True])
def test_paw_joint_fit_and_resume_restore_both_tasks(cpu_training, tmp_path, use_v3):
    cfg = _v3_config(tmp_path) if use_v3 else _config(tmp_path, mode="paw", steps=4)
    cfg.env.mixed.update_mode = "joint"
    trainer = _trainer(tmp_path, config=cfg)
    trainer.fit()
    checkpoint = tmp_path / "global_step_2"
    saved = torch.load(checkpoint / "mixed_state.pt", weights_only=False)
    assert saved["update_mode"] == "joint"
    assert [t["completed_updates"] for t in saved["tasks"].values()] == [2, 2]

    resumed_cfg = deepcopy(cfg)
    resumed_cfg.trainer.resume_mode = "resume_path"
    resumed_cfg.trainer.resume_from_path = str(checkpoint)
    resumed = _trainer(tmp_path, config=resumed_cfg)
    resumed.fit()
    assert resumed.actor_rollout_wg.loaded == [str(checkpoint / "actor")]
    assert resumed.actor_rollout_wg.updates == trainer.actor_rollout_wg.updates
    assert [t.state_dict() for t in resumed.task_contexts.values()] == [t.state_dict() for t in trainer.task_contexts.values()]
    assert len(resumed.actor_rollout_wg.requests) == len(trainer.actor_rollout_wg.requests) // 2
    assert [r["task_id"] for r in resumed.actor_rollout_wg.requests] == ["alfworld", "webshop"] * (resumed.actor_rollout_wg.updates // 2)

    changes = [("actor_rollout_ref.actor.paw.enabled", False),
               ("actor_rollout_ref.actor.paw.selector_valid_only", True),
               ("env.mixed.update_mode", "round_robin")]
    if use_v3:
        changes.extend((
            ("actor_rollout_ref.actor.paw.use_weight.future_action_count", 1),
            ("actor_rollout_ref.actor.paw.use_weight.attention_layers", [9]),
            ("actor_rollout_ref.actor.paw.use_weight.include_think_in_query", True),
            ("actor_rollout_ref.actor.paw.loss_coefficient", .6),
            ("env.mixed.tasks.webshop.actor_rollout_ref.actor.paw.loss_coefficient", .6),
        ))
    for key, value in changes:
        incompatible = deepcopy(resumed_cfg)
        OmegaConf.update(incompatible, key, value, force_add=True)
        rejected = _trainer(tmp_path, config=incompatible)
        with pytest.raises(ValueError, match="does not match"):
            rejected._load_checkpoint()
        assert rejected.actor_rollout_wg.loaded == []


@pytest.mark.parametrize("webshop_obs", [True, False])
def test_gigpo_obs_joint_fit_and_resume(cpu_training, tmp_path, webshop_obs):
    cfg = _config(tmp_path, mode="observation")
    cfg.env.mixed.update_mode = "joint"
    cfg.algorithm.adv_estimator = "gigpo"
    if not webshop_obs:
        OmegaConf.update(
            cfg, "env.mixed.tasks.webshop.actor_rollout_ref.actor.observation_prediction.enabled",
            False, force_add=True,
        )
    trainer = _trainer(tmp_path, config=cfg)
    trainer.fit()

    checkpoint = tmp_path / "global_step_2"
    resumed_cfg = deepcopy(cfg)
    resumed_cfg.trainer.resume_mode = "resume_path"
    resumed_cfg.trainer.resume_from_path = str(checkpoint)
    resumed = _trainer(tmp_path, config=resumed_cfg)
    resumed.fit()

    assert resumed.actor_rollout_wg.loaded == [str(checkpoint / "actor")]
    assert resumed.actor_rollout_wg.updates == trainer.actor_rollout_wg.updates
    assert [task.state_dict() for task in resumed.task_contexts.values()] == [
        task.state_dict() for task in trainer.task_contexts.values()
    ]
    requests = resumed.actor_rollout_wg.requests
    assert requests
    assert [(req["task_id"], req["observation_prediction_enabled"]) for req in requests] == [
        ("alfworld", True), ("webshop", webshop_obs),
    ] * (len(requests) // 2)

    incompatible = deepcopy(resumed_cfg)
    incompatible.algorithm.adv_estimator = "grpo"
    with pytest.raises(ValueError, match="does not match"):
        _trainer(tmp_path, config=incompatible)._load_checkpoint()


def test_environment_cpu_budget_and_counting_cleanup(tmp_path):
    tasks = resolve_task_configs(_config(tmp_path))
    assert required_environment_cpus(tasks) == pytest.approx(35.2)
    wrapped = CountingEnvironment(_Environment())
    wrapped.reset()
    wrapped.reset()
    assert wrapped.reset_count == 2
    wrapped.restore_progress(5)
    assert wrapped.reset_count == 5 and wrapped.env.skipped == [5]
    wrapped.reseed(0)
    assert wrapped.reset_count == 0
    wrapped.close()
    wrapped.close()
    assert wrapped.env.closed


@pytest.mark.parametrize("enabled,resume_step", [(False, 0), (True, 0), (True, 9), (True, 10)])
@pytest.mark.parametrize("mode", ["grpo", "gigpo", "gigpo_obs", "paw", "v3"])
def test_joint_diagnostic_schedule_order_and_logs(cpu_training, tmp_path, monkeypatch, enabled, resume_step, mode):
    if mode in {"gigpo", "gigpo_obs"}:
        cfg = _config(tmp_path, mode="observation" if mode == "gigpo_obs" else "grpo", steps=11)
        cfg.algorithm.adv_estimator = "gigpo"
    else:
        cfg = _v3_config(tmp_path, steps=11) if mode == "v3" else _config(tmp_path, mode=mode, steps=11)
    cfg.env.mixed.update_mode = "joint"
    if mode == "v3":
        OmegaConf.update(cfg, "env.mixed.tasks.webshop.actor_rollout_ref.actor.paw.loss_coefficient", 0.4, force_add=True)
    trainer = _trainer(tmp_path, config=cfg)
    trainer.config.actor_rollout_ref.actor.gradient_diagnostics.enabled = enabled
    trainer.config.actor_rollout_ref.actor.gradient_diagnostics.output_dir = str(tmp_path)
    trainer.actor_rollout_wg.world_size = 2
    events = []

    def prepare(task, batch_dict, task_runtime):
        rows = 192 if task.name == "alfworld" else 130
        return DataProto.from_dict({"values": torch.arange(rows).unsqueeze(-1)}), {}

    def diagnose(alfworld, webshop):
        info = alfworld.meta_info["gradient_diagnostics"]
        assert info["chunk_sizes"] == (len(alfworld), len(webshop))
        assert info["chunk_offsets"] == (64 * info["pair_index"], 44 * info["pair_index"])
        assert info["mini_batch_sizes"] == ((64, 44), (64, 44), (64, 42))
        events.append((info["global_step"], "diagnose", info["pair_index"]))
        rows = np.empty(2, dtype=object)
        summary = dict(metrics={"grad_diag/joint/total/variance_trace": 7.0}) if info["last"] else None
        for rank in (0, 1):
            rows[rank] = dict(rank=rank, detail={"components": {}}, summary=summary)
        return DataProto.from_dict(non_tensors={"gradient_diagnostics": rows})

    def update(alfworld, webshop):
        events.append((trainer.global_steps, "update", None))
        rows = np.empty(2, dtype=object)
        for rank in (0, 1):
            rows[rank] = [dict(grad_norm=2., clipped=True, clip_coef=.5, successful=True, skipped=False)]
        return DataProto.from_dict(non_tensors={"gradient_update_records": rows},
                                   meta_info={"metrics": {"joint/actor/grad_norm": [2., 2.]}})

    monkeypatch.setattr(trainer, "_prepare_joint_task_batch", prepare)
    monkeypatch.setattr(trainer.actor_rollout_wg, "diagnose_joint_gradients", diagnose, raising=False)
    monkeypatch.setattr(trainer.actor_rollout_wg, "joint_update_actor", update, raising=False)
    monkeypatch.setattr(trainer, "_load_checkpoint", lambda: setattr(trainer, "global_steps", resume_step))
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda **kwargs: None)
    monkeypatch.setattr(trainer, "_validate", lambda: {})
    trainer.fit()
    diagnostic_steps = {step for step, kind, _ in events if kind == "diagnose"}
    expected_steps = {s for s in (1, 10) if s > resume_step} if enabled else set()
    assert diagnostic_steps == expected_steps
    for step in diagnostic_steps:
        kinds = [kind for event_step, kind, _ in events if step == event_step]
        assert kinds == ["diagnose"] * 3 + ["update"] * 3
    for step, metrics in cpu_training:
        if step > 0:
            assert metrics["grad_update/joint/successful_updates"] == 3
            assert metrics["grad_update/joint/clip_rate"] == 1
            assert ("grad_diag/joint/total/variance_trace" in metrics) == (step in diagnostic_steps)
    update_path = tmp_path / "gradient_update_metrics.jsonl"
    if cfg.algorithm.adv_estimator == "gigpo" and not enabled:
        assert not update_path.exists()
    else:
        rows = [json.loads(line) for line in update_path.read_text().splitlines()]
        assert len(rows) == (11 - resume_step) * 3
        assert all(row["adv_estimator"] == cfg.algorithm.adv_estimator for row in rows)
    assert trainer._joint_successful_updates == (11 - resume_step) * 3
    diagnostic_path = tmp_path / "gradient_metrics.jsonl"
    if expected_steps:
        rows = [json.loads(line) for line in diagnostic_path.read_text().splitlines()]
        assert len(rows) == len(expected_steps) * 4
        expected_method = {"paw": "grpo_paw", "v3": "grpo_paw_use_weight_v3"}.get(mode, mode)
        assert all(row["method"] == expected_method for row in rows)
        assert all(row["obs_loss_type"] == {"gigpo_obs": "ce", "paw": "cmae", "v3": "use_v3"}.get(mode) for row in rows)
        if mode == "v3":
            assert all(row["obs_loss_coefficient"] is None for row in rows)
            assert all(row["obs_loss_coefficient_by_task"] == {"alfworld": 1.0, "webshop": 0.4} for row in rows)
        assert [row["global_step"] for row in rows if row["type"] == "summary"] == sorted(expected_steps)
    else:
        assert not diagnostic_path.exists()
