"""CPU coverage for CE observation supervision and task-specific collectors."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_world_model_loss


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(char) + 10 for char in text]

    def __call__(self, text, **kwargs):
        if kwargs.get("return_offsets_mapping"):
            return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}
        ids = torch.tensor([self.encode(text)], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def batch_decode(self, rows, **kwargs):
        return ["look" for _ in rows]

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


class _Environments:
    """Duplicate transitions, followed by one already-completed environment."""

    def __init__(self):
        self.steps = 0

    def observation(self):
        return {"text": ["current room"] * 2, "anchor": ["next room"] * 2}

    def reset(self, kwargs):
        self.steps = 0
        return self.observation(), [{}, {}]

    def step(self, replies):
        self.steps += 1
        return (
            self.observation(), np.zeros(2), np.array([True, self.steps == 2]),
            [{"is_action_valid": True}] * 2,
        )

    def success_evaluator(self, **kwargs):
        return {"success_rate": np.zeros(2)}


class _Worker:
    world_size = 1

    def __init__(self):
        self.prompt_widths = []
        self.metadata = []

    def generate_sequences(self, batch):
        prompt = batch.batch["input_ids"]
        self.prompt_widths.append(prompt.size(1))
        self.metadata.append(batch.meta_info.copy())
        responses = torch.tensor([[111, 2, 0]] * len(prompt))
        attention = torch.cat([batch.batch["attention_mask"], responses.ne(0).long()], dim=1)
        return DataProto.from_dict({
            "responses": responses,
            "input_ids": torch.cat([prompt, responses], dim=1),
            "attention_mask": attention,
            "position_ids": (attention.cumsum(dim=1) - 1).clamp(min=0),
        })


def _config(env_name="alfworld/AlfredTWEnv", prompt_length=2048, paw=False):
    return OmegaConf.create({
        "actor_rollout_ref": {"actor": {
            "observation_prediction": {"enabled": True, "loss_coefficient": 1.0},
            "paw": {"enabled": paw, "use_weight": {"enabled": False}},
        }},
        "data": {"max_prompt_length": prompt_length, "truncation": "error"},
        "env": {"env_name": env_name, "max_steps": 3, "rollout": {"n": 1}},
        "algorithm": {"filter_groups": {"enable": False}},
    })


def _initial_batch():
    raw_prompt = np.empty(2, dtype=object)
    raw_prompt[:] = [[{"role": "user", "content": ""}]] * 2
    return DataProto.from_dict(
        {"input_ids": torch.ones(2, 1, dtype=torch.long)},
        non_tensors={"raw_prompt": raw_prompt, "data_source": np.array(["text"] * 2, dtype=object)},
        meta_info={"task_runtime": {"task_name": "test", "max_response_length": 512}},
    )


@pytest.mark.parametrize("env_name,prompt_length", [("alfworld/AlfredTWEnv", 2048), ("Webshop", 4096)])
def test_ce_supervises_duplicate_active_and_terminal_transitions(env_name, prompt_length, monkeypatch):
    collector = TrajectoryCollector(_config(env_name, prompt_length), _Tokenizer())
    for name in ["_compute_wm_append_keep_mask", "_add_use_source_seg_ids"]:
        monkeypatch.setattr(collector, name, Mock(side_effect=AssertionError(f"CE reached PAW: {name}")))
    append = collector._append_observation_prediction
    keep_masks = []

    def record_append(batch, next_obs, wm_append_keep):
        keep_masks.append(wm_append_keep.tolist())
        return append(batch, next_obs, wm_append_keep)

    monkeypatch.setattr(collector, "_append_observation_prediction", record_append)
    initial, worker = _initial_batch(), _Worker()
    output = collector.multi_turn_loop(initial, worker, _Environments())

    assert keep_masks == [[True, True], [False, True]]
    assert len(output) == 3
    assert torch.all(output.batch["wm_loss_mask_resp"].sum(dim=1) > 0)
    assert torch.all(output.batch["wm_loss_mask_resp"] <= output.batch["wm_obs_mask_resp"])
    response_attention = output.batch["attention_mask"][:, -output.batch["responses"].size(1):]
    policy_mask = response_attention * (1 - output.batch["wm_obs_mask_resp"])
    assert policy_mask.sum(dim=1).tolist() == [2, 2, 2]
    assert "wm_selector_kept" not in output.non_tensor_batch
    assert worker.prompt_widths == [prompt_length, prompt_length]
    assert worker.metadata[0]["task_runtime"] == initial.meta_info["task_runtime"]
    assert output.meta_info["task_runtime"] == initial.meta_info["task_runtime"]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("env_name", ["alfworld/AlfredTWEnv", "Webshop"])
def test_paw_valid_only_uses_pre_action_masks_and_keeps_terminal_steps(weighted, env_name, monkeypatch):
    config = _config(env_name=env_name, paw=True)
    config.actor_rollout_ref.actor.paw.update({"selector_valid_only": True, "selection_ratio": 1.0})
    config.actor_rollout_ref.actor.paw.use_weight.enabled = weighted
    collector = TrajectoryCollector(config, _Tokenizer())
    select = collector._compute_wm_append_keep_mask
    decisions = []

    def record(batch, next_obs, active_masks=None):
        keep = select(batch, next_obs, active_masks=active_masks)
        decisions.append((active_masks.tolist(), keep.tolist()))
        return keep

    class Worker(_Worker):
        def generate_sequences(self, batch):
            output = super().generate_sequences(batch)
            # Distinct responses keep the two active transitions out of dedup.
            output.batch["responses"][1, 0] += 1
            output.batch["input_ids"][1, -3] += 1
            output.batch["rollout_log_probs"] = torch.full_like(output.batch["responses"], -1., dtype=torch.float)
            return output

    monkeypatch.setattr(collector, "_compute_wm_append_keep_mask", record)
    output = collector.multi_turn_loop(_initial_batch(), Worker(), _Environments())
    assert decisions == [([True, True], [True, True]), ([False, True], [False, True])]
    assert len(output) == 3
    assert (output.batch["wm_loss_mask_resp"].sum(-1) > 0).all()
    assert ("wm_tgt_seg_resp" in output.batch) == weighted


@pytest.mark.parametrize("paw", [False, True])
def test_validation_never_adds_observation_prediction(paw, monkeypatch):
    collector = TrajectoryCollector(_config(paw=paw), _Tokenizer())
    for name in ["_append_observation_prediction", "_compute_wm_append_keep_mask", "_use_weight_config"]:
        monkeypatch.setattr(collector, name, Mock(side_effect=AssertionError("validation reached auxiliary path")))
    output = collector.multi_turn_loop(_initial_batch(), _Worker(), _Environments(), is_train=False)
    assert not any(key.startswith("wm_") for key in output.batch.keys())
    assert "next_anchor_obs" in output.non_tensor_batch
    assert output.meta_info["task_runtime"]["max_response_length"] == 512


def _append_batch(responses, prompt_padding=0, meta_info=None):
    responses = torch.tensor(responses)
    prompts = torch.tensor([[0] * prompt_padding + [50, 51]] * len(responses))
    attention = torch.cat([prompts.ne(0).long(), responses.ne(0).long()], dim=1)
    return DataProto.from_dict({
        "responses": responses,
        "input_ids": torch.cat([prompts, responses], dim=1),
        "attention_mask": attention,
        "position_ids": (attention.cumsum(dim=1) - 1).clamp(min=0),
    }, meta_info=meta_info)


def test_missing_observation_and_truncated_action_have_zero_auxiliary_masks():
    collector = TrajectoryCollector(_config(), _Tokenizer())
    batch = _append_batch([[101, 2, 0], [101, 102, 0], [101, 2, 0]])
    output = collector._append_observation_prediction(batch, {"anchor": [None, "room", "room"]})
    assert output.non_tensor_batch["wm_missing_observation"].tolist() == [True, False, False]
    assert output.non_tensor_batch["wm_action_no_eos"].tolist() == [False, True, False]
    assert output.non_tensor_batch["wm_aux_empty"].tolist() == [True, True, False]
    assert output.batch["wm_obs_mask_resp"][:2].sum() == 0
    assert output.batch["wm_loss_mask_resp"][:2].sum() == 0
    assert output.batch["wm_loss_mask_resp"][2].sum() > 0


@pytest.mark.parametrize("next_obs", [{}, {"anchor": None, "text": None}, {"anchor": [None, ""]}])
def test_entirely_missing_observations_keep_consistent_fields_and_finite_zero_loss(next_obs):
    collector = TrajectoryCollector(_config(), _Tokenizer())
    output = collector._append_observation_prediction(_append_batch([[101, 2], [101, 2]]), next_obs)
    assert output.batch["responses"].size(1) == 2
    assert output.batch["wm_loss_mask_resp"].sum() == 0
    full_mask = torch.zeros_like(output.batch["input_ids"], dtype=torch.float)
    full_mask[:, -2:] = output.batch["wm_loss_mask_resp"]
    log_probs = torch.full_like(full_mask, -1.0, requires_grad=True)
    loss = compute_world_model_loss(log_probs, full_mask, loss_type="ce")
    assert torch.isfinite(loss) and loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(log_probs.grad) == 0


@pytest.mark.parametrize("task_key", ["task_id", "task_name"])
def test_context_capacity_counts_actual_tokens_and_reports_task(monkeypatch, task_key):
    collector = TrajectoryCollector(_config(), _Tokenizer())
    monkeypatch.setattr(collector, "_build_llm_predict_turn_ids", lambda *args: ([61, 62, 63], 1, 2))
    runtime = {task_key: "alfworld", "model_max_length": 7}
    # Padded tensor width exceeds 7, but the valid prompt/action/turn totals 7.
    batch = _append_batch([[101, 2, 0]], prompt_padding=20, meta_info={"task_runtime": runtime})
    output = collector._append_observation_prediction(batch, {"anchor": ["next room"]})
    assert output.batch["attention_mask"].sum() == 7
    runtime = dict(runtime, model_max_length=6)
    batch = _append_batch([[101, 2, 0]], meta_info={"task_runtime": runtime})
    with pytest.raises(ValueError, match=r"alfworld.*7 tokens.*capacity 6"):
        collector._append_observation_prediction(batch, {"anchor": ["next room"]})


def test_legacy_namespace_model_override_capacity(monkeypatch):
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(actor={"paw": {"enabled": True}}, model={
            "override_config": {"max_position_embeddings": 6},
        }),
        data={},
    )
    collector = TrajectoryCollector(config, _Tokenizer())
    monkeypatch.setattr(collector, "_build_llm_predict_turn_ids", lambda *args: ([61, 62, 63], 1, 2))
    with pytest.raises(ValueError, match="capacity 6"):
        collector._append_observation_prediction(_append_batch([[101, 2]]), {"anchor": ["room"]})
