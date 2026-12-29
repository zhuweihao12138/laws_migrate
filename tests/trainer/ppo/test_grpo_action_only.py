"""CPU regression coverage for GRPO without observation prediction or PAW."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agent_system.environments.prompts.alfworld import ALFWORLD_TEMPLATE_NO_HIS
from agent_system.environments.prompts.webshop import WEBSHOP_TEMPLATE_NO_HIS
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_advantage, compute_response_mask


ROOT = Path(__file__).resolve().parents[3]


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(char) + 3 for char in text]

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row) for row in rows]

    def decode(self, row):
        return "".join(chr(int(token) - 3) for token in row if int(token) > 2)

    def __call__(self, text, **kwargs):
        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + "<assistant>"


class _Envs:
    """Two real-feedback steps; even rows terminate early, odd rows continue."""

    def __init__(self, env_name, size):
        self.env_name, self.size, self.step_count = env_name, size, 0
        self.executed = []
        package = "alfworld" if env_name.startswith("alfworld") else "webshop"
        # Load only the projection: no TextWorld, search service, or Ray actors are needed.
        self.projection = runpy.run_path(
            str(ROOT / f"agent_system/environments/env_package/{package}/projection.py")
        )[f"{package}_projection"]

    def observation(self):
        anchors = [f"real environment feedback step {self.step_count} row {i}" for i in range(self.size)]
        template = ALFWORLD_TEMPLATE_NO_HIS if self.env_name.startswith("alfworld") else WEBSHOP_TEMPLATE_NO_HIS
        texts = [
            template.format(
                current_observation=anchor,
                admissible_actions="'look'",
                task_description="buy a blue shirt",
                available_actions="'search[blue shirt]'",
            )
            for anchor in anchors
        ]
        return {"text": texts, "anchor": anchors, "image": None}

    def reset(self, kwargs):
        self.step_count = 0
        return self.observation(), [{} for _ in range(self.size)]

    def step(self, replies):
        if self.env_name.startswith("alfworld"):
            actions, valids = self.projection(replies, [["look"] for _ in replies])
        else:
            actions, valids = self.projection(replies)
        self.executed.append(actions.copy())
        self.step_count += 1
        dones = np.array([i % 2 == 0 or self.step_count == 2 for i in range(self.size)])
        rewards = np.array([10.0 if self.step_count == 1 and i % 2 == 0 else 0.0 for i in range(self.size)])
        return self.observation(), rewards, dones, [{"is_action_valid": bool(v)} for v in valids]

    def success_evaluator(self, **kwargs):
        return {"success_rate": (kwargs["episode_rewards"] > 0).astype(float)}


class _Worker:
    world_size = 1

    def __init__(self, tokenizer, env_name):
        self.tokenizer, self.env_name = tokenizer, env_name
        self.prompts, self.outputs = [], []

    def generate_sequences(self, batch):
        prompts = batch.batch["input_ids"]
        self.prompts.append(self.tokenizer.batch_decode(prompts))
        action = "look" if self.env_name.startswith("alfworld") else "search[blue shirt]"
        reply = f"<think>Use the real feedback.</think><action>{action}</action>"
        ids = self.tokenizer.encode(reply) + [self.tokenizer.eos_token_id]
        responses = torch.tensor([ids + [0] * 3] * len(prompts))
        response_mask = responses.ne(0).long()
        attention = torch.cat([batch.batch["attention_mask"], response_mask], dim=1)
        self.outputs.append(responses.clone())
        return DataProto.from_dict({
            "prompts": prompts.clone(),
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention,
            "position_ids": (attention.cumsum(dim=1) - 1).clamp(min=0),
        })


@pytest.mark.parametrize("env_name", ["alfworld/AlfredTWEnv", "Webshop"])
@pytest.mark.parametrize("is_train", [True, False])
@pytest.mark.parametrize("paw_config", [{}, {"paw": {"enabled": False, "use_weight": {"enabled": True}}}])
def test_action_only_multistep_rollout(env_name, is_train, paw_config, monkeypatch):
    config = OmegaConf.create({
        "actor_rollout_ref": {"actor": paw_config},
        "data": {"max_prompt_length": 2048, "truncation": "error", "return_raw_chat": True},
        "env": {"env_name": env_name, "max_steps": 3, "rollout": {"n": 8}},
        "algorithm": {"filter_groups": {"enable": False}},
    })
    tokenizer = _Tokenizer()
    collector = TrajectoryCollector(config, tokenizer)
    # Fail immediately if any PAW-only work is reached, including the source/target segmentation.
    for name in ["_use_weight_config", "_append_observation_prediction", "_compute_wm_append_keep_mask", "_add_use_source_seg_ids"]:
        monkeypatch.setattr(collector, name, Mock(side_effect=AssertionError(f"unexpected PAW call: {name}")))
    size = 1 if is_train else 2
    raw_prompt = np.empty(size, dtype=object)
    raw_prompt[:] = [[{"role": "user", "content": ""}] for _ in range(size)]
    initial = DataProto.from_dict(
        {"input_ids": torch.ones(size, 1, dtype=torch.long)},
        non_tensors={"raw_prompt": raw_prompt, "data_source": np.array(["text"] * size, dtype=object)},
    )
    worker = _Worker(tokenizer, env_name)
    envs = _Envs(env_name, size * 8 if is_train else size)
    output = collector.multi_turn_loop(initial, worker, envs, is_train=is_train)

    assert len(worker.prompts) == 2
    assert all("real environment feedback step 0" in p for p in worker.prompts[0])
    assert all("real environment feedback step 1" in p for p in worker.prompts[1])
    assert len(output) == envs.size * 3 // 2  # completed rows are not gathered again
    assert output.non_tensor_batch["is_action_valid"].all()
    expected_action = "look" if env_name.startswith("alfworld") else "search[blue shirt]"
    assert all(action == expected_action for actions in envs.executed for action in actions)
    assert not any(key.startswith(("wm_", "paw_", "world_model")) for key in output.batch.keys())
    assert not any(key.startswith(("wm_", "paw_")) for key in output.non_tensor_batch)
    for i, step in enumerate(output.non_tensor_batch["step_idx"]):
        assert torch.equal(output.batch["responses"][i], worker.outputs[int(step)][0])
    if is_train:
        assert len(set(output.non_tensor_batch["uid"])) == 1
        assert len(set(output.non_tensor_batch["traj_uid"])) == 8
    else:
        assert "next_obs_text" in output.non_tensor_batch
        assert all("real environment feedback" in text for text in output.non_tensor_batch["next_obs_text"])


@pytest.mark.parametrize("reward_adaptive", [False, True])
def test_grpo_advantage_only_adds_paw_fields_when_requested(reward_adaptive):
    data = DataProto.from_dict(
        {
            "responses": torch.tensor([[11, 12, 2, 0], [11, 12, 2, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0]]),
            "token_level_rewards": torch.tensor([[0.0, 0.0, 10.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        },
        non_tensors={"uid": np.array(["task", "task"], dtype=object), "traj_uid": np.array(["a", "b"], dtype=object)},
    )
    output = compute_advantage(data, "grpo", paw_reward_adaptive=reward_adaptive)
    assert ("wm_ep_group_mean" in output.batch) == reward_adaptive
    assert torch.all(output.batch["advantages"][0, :3] > 0)
    assert torch.all(output.batch["advantages"][1, :3] < 0)
    assert torch.equal(output.batch["advantages"][:, -1], torch.zeros(2))
    if reward_adaptive:
        assert torch.equal(output.batch["wm_ep_group_mean"], torch.tensor([5.0, 5.0]))


def test_cpu_actor_update_trains_think_and_action_without_wm(monkeypatch):
    from verl.utils import torch_functional
    from verl.utils.debug import performance
    from verl.workers.actor import dp_actor

    # Replace hardware access/telemetry only; keep forward, GRPO loss, KL and backward real.
    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: ("0", "0", "0", "0"))
    monkeypatch.setattr(torch_functional, "FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False)
    monkeypatch.setattr(dp_actor, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: "cpu"))
    monkeypatch.setattr(dp_actor, "compute_world_model_loss", Mock(side_effect=AssertionError("unexpected WM loss")))
    monkeypatch.setattr(dp_actor, "ObsUseAttentionProbe", Mock(side_effect=AssertionError("unexpected PAW probe")))

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 8)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    torch.manual_seed(0)
    model = TinyPolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = OmegaConf.create({
        "use_remove_padding": False, "use_torch_compile": False, "ulysses_sequence_parallel_size": 1,
        "paw": {"enabled": False, "use_weight": {"enabled": True}},
        "ppo_mini_batch_size": 2, "ppo_micro_batch_size_per_gpu": 2, "ppo_epochs": 1,
        "use_dynamic_bsz": False, "use_kl_loss": True, "kl_loss_type": "low_var_kl", "kl_loss_coef": 0.001,
        "clip_ratio": 0.2, "clip_ratio_low": None, "clip_ratio_high": None, "entropy_coeff": 0.001,
        "loss_agg_mode": "token-mean", "policy_loss": {"loss_mode": "vanilla"},
    })
    actor = dp_actor.DataParallelPPOActor(config, model, optimizer)

    def optimizer_step():
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return grad_norm

    monkeypatch.setattr(actor, "_optimizer_step", optimizer_step)
    # Token IDs 3 and 4 represent think/action; 0 represents padding.
    data = DataProto.from_dict({
        "responses": torch.tensor([[3, 4, 2, 0], [3, 4, 2, 0]]),
        "input_ids": torch.tensor([[1, 3, 4, 2, 0], [1, 3, 4, 2, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 0], [0, 1, 2, 3, 0]]),
    }, meta_info={"temperature": 1.0})
    with torch.no_grad():
        _, initial_lp = actor._forward_micro_batch(data.batch, temperature=1.0)
    data.batch["old_log_probs"] = initial_lp.clone()
    data.batch["ref_log_prob"] = initial_lp.clone() - 0.1
    data.batch["advantages"] = compute_response_mask(data).float()
    forward = actor._forward_micro_batch
    log_probs = []

    def recording_forward(*args, **kwargs):
        assert not kwargs.get("return_full_log_probs", False)
        result = forward(*args, **kwargs)
        result[1].retain_grad()
        log_probs.append(result[1])
        return result

    monkeypatch.setattr(actor, "_forward_micro_batch", recording_forward)
    before = model.embedding.weight.detach().clone()
    metrics = actor.update_policy(data)
    assert not torch.equal(before, model.embedding.weight.detach())
    assert torch.all(log_probs[0].grad[:, :3].abs() > 0)
    assert torch.equal(log_probs[0].grad[:, -1], torch.zeros(2))
    assert "actor/pg_loss" in metrics and "actor/kl_loss" in metrics
    assert not any("world_model" in key or "paw" in key or "/wm_" in key for key in metrics)
