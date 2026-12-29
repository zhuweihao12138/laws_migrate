"""CPU execution tests for mixed-task worker parameters and observation CE.

The GPU backend methods are loaded without their optional CUDA/vLLM imports;
their real method bodies execute against fake engines and sharding managers.
"""

import ast
import logging
import os
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from codetiming import Timer
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length


ROOT = Path(__file__).resolve().parents[3]


def _backend_methods(relative_path, class_name, method_names, namespace):
    """Skip GPU imports and initialization, retaining production method bodies."""
    tree = ast.parse((ROOT / relative_path).read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in method_names]
    for method in methods:
        method.decorator_list = [node for node in method.decorator_list if isinstance(node, ast.Name) and node.id == "contextmanager"]
    module = ast.Module(body=[ast.ClassDef(name=class_name, bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ROOT / relative_path), "exec"), namespace)
    return namespace[class_name]


def _actor(monkeypatch, observation=False, paw=False, use_v3=False):
    from verl.utils import torch_functional
    from verl.utils.debug import performance
    from verl.workers.actor import dp_actor

    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: ("0", "0", "0", "0"))
    monkeypatch.setattr(torch_functional, "FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False)
    monkeypatch.setattr(dp_actor, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: "cpu"))
    monkeypatch.setattr(dp_actor, "ObsUseAttentionProbe", Mock(side_effect=AssertionError("CE must not probe attention")))
    if not paw:
        monkeypatch.setattr(dp_actor, "compute_paw_reward_coefficient", Mock(side_effect=AssertionError("CE must not adapt to reward")))

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 16)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    config = OmegaConf.create({
        "use_remove_padding": False, "use_torch_compile": False, "ulysses_sequence_parallel_size": 1,
        "paw": {"enabled": paw or use_v3, "reward_adaptive": True, "loss_type": "use_v3" if use_v3 else "cmae",
                "loss_coefficient": 0.7, "cmae_threshold": 0.2,
                "use_weight": {"enabled": use_v3 or not paw, "method": "v3" if use_v3 else "legacy"}},
        "observation_prediction": {"enabled": observation, "loss_coefficient": 1.0},
        "ppo_mini_batch_size": 8, "ppo_micro_batch_size_per_gpu": 4, "ppo_epochs": 1,
        "use_dynamic_bsz": False, "use_kl_loss": True, "kl_loss_type": "low_var_kl", "kl_loss_coef": 0.01,
        "clip_ratio": 0.2, "clip_ratio_low": None, "clip_ratio_high": None, "entropy_coeff": 0.01,
        "loss_agg_mode": "token-mean", "policy_loss": {"loss_mode": "vanilla"}, "grad_clip": 1.0,
    })
    torch.manual_seed(7)
    model = Policy()
    return dp_actor.DataParallelPPOActor(config, model, torch.optim.SGD(model.parameters(), lr=0.1))


def _actor_data(actor, runtime=None, normalized_mini=None, observation=False):
    tensors = {
        "responses": torch.tensor([[3, 4, 5, 2]] * 8),
        "input_ids": torch.tensor([[1, 3, 4, 5, 2]] * 8),
        "attention_mask": torch.ones(8, 5, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4]] * 8),
        "advantages": torch.ones(8, 4),
    }
    if observation:
        tensors["world_model_mask"] = torch.tensor([[0., 0., 0., 1., 1.]] * 8)
        tensors["wm_obs_mask_resp"] = torch.tensor([[0., 1., 1., 1.]] * 8)
    metadata = {"temperature": 1.0}
    if actor.config.paw.use_weight.get("method") == "v3":
        tensors["wm_use_token_resp"] = torch.tensor([[0., 0., .02, .1]] * 8)
    elif actor.config.paw.enabled:
        tensors["wm_ep_group_mean"] = torch.arange(8, dtype=torch.float)
        metadata["wm_ep_rmax"] = 10.0
    if runtime is not None:
        metadata["task_runtime"] = runtime
    if normalized_mini is not None:
        metadata["actor_ppo_mini_batch_size_per_rank"] = normalized_mini
    data = DataProto.from_dict(tensors, meta_info=metadata)
    with torch.no_grad():
        _, lp = actor._forward_micro_batch(data.batch, temperature=1.0)
    data.batch["old_log_probs"] = lp.clone()
    data.batch["ref_log_prob"] = lp.clone() - 0.1
    return data


def test_actor_alternates_batch_settings_without_mutating_config(monkeypatch):
    actor = _actor(monkeypatch)
    forward = actor._forward_micro_batch
    sizes = []

    def record(micro_batch, **kwargs):
        sizes.append(len(micro_batch["responses"]))
        return forward(micro_batch, **kwargs)

    monkeypatch.setattr(actor, "_forward_micro_batch", record)
    cases = [(8, 2, 1, [2] * 4), (4, 1, 2, [1] * 8), (None, None, 1, [4] * 2)]
    for mini, micro, updates, expected_sizes in cases:
        runtime = {"actor_ppo_mini_batch_size": mini * 2, "actor_ppo_micro_batch_size_per_gpu": micro} if mini else None
        data = _actor_data(actor, runtime, mini)
        sizes.clear()
        metrics = actor.update_policy(data)
        assert sizes == expected_sizes
        assert metrics["actor/optimizer_updates"] == updates
        assert metrics["actor/ppo_mini_batch_size_per_rank"] == (mini or 8)
        assert actor.config.ppo_mini_batch_size == 8
        assert actor.config.ppo_micro_batch_size_per_gpu == 4
        if runtime:
            assert data.meta_info["task_runtime"]["actor_ppo_mini_batch_size"] == mini * 2


def test_partial_task_mini_uses_actual_rows_for_gradient_accumulation(monkeypatch):
    actual_mini = _actor(monkeypatch)
    configured_mini = _actor(monkeypatch)
    for actor in (actual_mini, configured_mini):
        actor.config.grad_clip = 1000.0
    for actor, mini in ((actual_mini, 4), (configured_mini, 8)):
        data = _actor_data(actor, runtime={
            "actor_ppo_mini_batch_size": mini * 2, "actor_ppo_micro_batch_size_per_gpu": 2,
        }, normalized_mini=mini)
        actor.update_policy(data[:4])
    assert torch.allclose(actual_mini.actor_module.embedding.weight, configured_mini.actor_module.embedding.weight)


@pytest.mark.parametrize("observation", [False, True])
@pytest.mark.parametrize("use_task_runtime", [False, True])
@pytest.mark.parametrize("rows", [1, 17, 18])
def test_short_micro_batch_matches_unsplit_gradient(monkeypatch, observation, use_task_runtime, rows):
    actual = _actor(monkeypatch, observation=observation)
    reference = _actor(monkeypatch, observation=observation)
    actual.config.ppo_mini_batch_size = reference.config.ppo_mini_batch_size = rows
    actual.config.ppo_micro_batch_size_per_gpu = 8
    reference.config.ppo_micro_batch_size_per_gpu = rows
    data = _actor_data(actual, observation=observation).select_idxs(np.arange(rows) % 8)
    # Row-dependent advantages expose equal-weighting errors in a short tail.
    data.batch["advantages"] = torch.linspace(-0.5, 2.0, rows).unsqueeze(1).expand(-1, 4).clone()
    expected_data = deepcopy(data)
    if use_task_runtime:
        data.meta_info.update(actor_ppo_mini_batch_size_per_rank=rows,
                              task_runtime={"actor_ppo_micro_batch_size_per_gpu": 8})
        expected_data.meta_info.update(actor_ppo_mini_batch_size_per_rank=rows,
                                       task_runtime={"actor_ppo_micro_batch_size_per_gpu": rows})
    scales = []

    def hook(components, micro_data, scale, **kwargs):
        scales.append(scale)
        return components["total"]

    actual._diagnostic_loss_hook = hook
    actual.update_policy(data, optimizer_step=False)
    reference.update_policy(expected_data, optimizer_step=False)
    assert scales == pytest.approx([min(8, rows - start) / rows for start in range(0, rows, 8)])
    assert sum(scales) == pytest.approx(1)
    for parameter, expected in zip(actual.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-5, atol=1e-7)


def test_short_final_mini_batch_uses_its_own_row_count(monkeypatch):
    actual = _actor(monkeypatch)
    reference = _actor(monkeypatch)
    for actor in (actual, reference):
        actor.config.ppo_mini_batch_size = 5
        actor.config.grad_clip = 1000.0
    actual.config.ppo_micro_batch_size_per_gpu = 3
    reference.config.ppo_micro_batch_size_per_gpu = 5
    data = _actor_data(actual).slice(0, 7)
    data.batch["advantages"] = torch.arange(7).unsqueeze(1).expand(-1, 4).float()
    actual_metrics = actual.update_policy(deepcopy(data))
    reference_metrics = reference.update_policy(deepcopy(data))
    assert actual_metrics["actor/optimizer_updates"] == reference_metrics["actor/optimizer_updates"] == 2
    for parameter, expected in zip(actual.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(parameter, expected, rtol=1e-5, atol=1e-7)


def test_ce_observation_gradients_exclude_prediction_turn_from_policy(monkeypatch):
    actor = _actor(monkeypatch, observation=True)
    data = _actor_data(actor, observation=True)
    forward = actor._forward_micro_batch
    results = []

    def record(**kwargs):
        assert kwargs["return_full_log_probs"]
        result = forward(**kwargs)
        result[1].retain_grad()
        result[2].retain_grad()
        results.append(result)
        return result

    monkeypatch.setattr(actor, "_forward_micro_batch", record)
    metrics = actor.update_policy(data)
    assert min(metrics["actor/world_model_loss"]) > 0
    assert not any("paw_" in key for key in metrics)
    assert metrics["actor/observation_loss_coefficient"] == [1.0, 1.0]
    for _, policy_lp, full_lp in results:
        assert torch.all(policy_lp.grad[:, 0].abs() > 0)
        assert not torch.any(policy_lp.grad[:, 1:])
        assert not torch.any(full_lp.grad[:, :2])
        assert torch.all(full_lp.grad[:, 2:4].abs() > 0)
        assert not torch.any(full_lp.grad[:, 4:])


def test_empty_observation_mask_has_zero_loss(monkeypatch):
    actor = _actor(monkeypatch, observation=True)
    data = _actor_data(actor, observation=True)
    data.batch["world_model_mask"].zero_()
    metrics = actor.update_policy(data)
    assert metrics["actor/world_model_loss"] == [0.0, 0.0]
    assert metrics["actor/optimizer_updates"] == 1


def test_observation_row_mean_skips_empty_rows(monkeypatch):
    actor = _actor(monkeypatch, observation=True)
    actor.config.loss_agg_mode = "seq-mean-token-mean"
    data = _actor_data(actor, observation=True)
    data.batch["world_model_mask"][::2].zero_()
    metrics = actor.update_policy(data)
    assert all(np.isfinite(value) and value > 0 for value in metrics["actor/world_model_loss"])
    assert metrics["actor/optimizer_updates"] == 1


def test_actor_reports_task_context_overflow(monkeypatch):
    actor = _actor(monkeypatch)
    data = _actor_data(actor, runtime={"task_id": "webshop", "model_max_length": 4})
    with pytest.raises(ValueError, match="Task webshop actor sequence length 5"):
        actor.update_policy(data)


def _fsdp_worker():
    device = SimpleNamespace(current_device=lambda: "cpu", max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
    from verl.utils.gradient_diagnostics import JointGradientSession, measure_pair, validate_diagnostics
    from verl.trainer.ppo.training_modes import observation_prediction_enabled

    namespace = {
        "JointGradientSession": JointGradientSession, "measure_pair": measure_pair,
        "validate_diagnostics": validate_diagnostics, "observation_prediction_enabled": observation_prediction_enabled,
        "DataProto": DataProto, "Timer": Timer, "get_torch_device": lambda: device,
        "psutil": SimpleNamespace(virtual_memory=lambda: SimpleNamespace(used=0)),
        "fsdp_version": lambda model: 2, "torch": torch, "os": os, "np": np,
        "dist": SimpleNamespace(barrier=lambda: None), "logger": logging.getLogger(__name__),
    }
    cls = _backend_methods("verl/workers/fsdp_workers.py", "ActorRolloutRefWorker", {
        "update_actor", "joint_update_actor", "diagnose_joint_gradients", "clear_gradient_diagnostics",
        "compute_log_prob", "compute_ref_log_prob", "save_checkpoint", "load_checkpoint",
    }, namespace)
    worker = cls()
    worker.config = OmegaConf.create({
        "actor": {"ppo_mini_batch_size": 128, "ppo_micro_batch_size_per_gpu": 32, "ppo_epochs": 1},
        "rollout": {"n": 1, "temperature": 1.0, "log_prob_micro_batch_size_per_gpu": 32,
                    "log_prob_max_token_len_per_gpu": 100, "log_prob_use_dynamic_bsz": False},
        "ref": {"log_prob_micro_batch_size_per_gpu": 32, "log_prob_max_token_len_per_gpu": 100,
                "log_prob_use_dynamic_bsz": False},
    })
    worker.device_mesh = SimpleNamespace(size=lambda: 2)
    worker.ulysses_sequence_parallel_size = 1
    worker.world_size = 1
    worker._is_actor = worker._is_ref = True
    worker._is_offload_param = worker._is_offload_optimizer = worker._is_lora = False
    sharding = Mock()
    sharding.__enter__ = Mock(return_value=sharding)
    sharding.__exit__ = Mock(return_value=False)
    sharding.preprocess_data.side_effect = lambda data: data
    sharding.postprocess_data.side_effect = lambda data: data
    worker.ulysses_sharding_manager = sharding
    worker.actor_lr_scheduler = Mock(get_last_lr=lambda: [1e-6])
    worker.flops_counter = Mock(estimate_flops=lambda *args: (1., 1.))
    worker.actor = Mock(update_policy=lambda data: {})
    worker.actor.actor_module.disable_adapter.return_value = nullcontext()
    worker.actor.compute_log_prob.side_effect = lambda data, **kwargs: (torch.zeros(len(data), 1), torch.zeros(len(data), 1))
    worker.ref_policy = Mock()
    worker.ref_policy.compute_log_prob.side_effect = lambda data, **kwargs: (torch.zeros(len(data), 1), None)
    return worker


@pytest.mark.parametrize("mode", ["grpo", "ce", "paw", "v3"])
@pytest.mark.parametrize("short_micro_batches", [False, True])
def test_joint_gradient_norm_is_shared_and_preserves_native_update(monkeypatch, mode, short_micro_batches):
    observation = mode != "grpo"
    expected = _actor(monkeypatch, observation=observation, paw=mode == "paw", use_v3=mode == "v3")
    actual = _actor(monkeypatch, observation=observation, paw=mode == "paw", use_v3=mode == "v3")
    alfworld = _actor_data(expected, runtime={"actor_ppo_micro_batch_size_per_gpu": 2},
                           normalized_mini=8, observation=observation)
    webshop = _actor_data(expected, runtime={"actor_ppo_micro_batch_size_per_gpu": 1},
                          normalized_mini=8, observation=observation)
    webshop.batch["advantages"].mul_(-0.5)
    if short_micro_batches:
        alfworld = alfworld.select_idxs(np.arange(7))
        webshop = webshop.select_idxs(np.arange(5))
        for batch in (alfworld, webshop):
            batch.meta_info["actor_ppo_mini_batch_size_per_rank"] = len(batch)
            batch.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"] = 3
    alfworld.meta_info["joint_scheduler_step"] = True
    if mode == "v3":
        expected.config.paw.loss_coefficient = 0.3
    expected.update_policy(deepcopy(alfworld), optimizer_step=False, zero_grad=True, loss_scale=0.5)
    if mode == "v3":
        expected.config.paw.loss_coefficient = 0.0
    expected_metrics = expected.update_policy(deepcopy(webshop), optimizer_step=True, zero_grad=False, loss_scale=0.5)
    if mode == "v3":
        alfworld.meta_info["task_runtime"]["paw_loss_coefficient"] = 0.3
        webshop.meta_info["task_runtime"]["paw_loss_coefficient"] = 0.0

    worker = _fsdp_worker()
    worker.actor = actual
    metrics = worker.joint_update_actor(alfworld, webshop).meta_info["metrics"]

    assert metrics["joint/actor/grad_norm"] == pytest.approx(expected_metrics["actor/grad_norm"][-1])
    assert "joint/webshop/actor/grad_norm" not in metrics
    assert "joint/alfworld/actor/grad_norm" not in metrics
    assert metrics["joint/optimizer_steps"] == 1
    assert "joint/alfworld/actor/pg_loss" in metrics
    assert "joint/webshop/actor/pg_loss" in metrics
    if mode == "paw":
        assert metrics["joint/alfworld/actor/paw_loss_coefficient"] == 0.7
        assert metrics["joint/webshop/actor/paw_reward_coef_mean"] > 0
    if mode == "v3":
        assert metrics["joint/alfworld/actor/paw_loss_coefficient"] == pytest.approx(0.3)
        assert metrics["joint/webshop/actor/paw_loss_coefficient"] == 0.0
        assert metrics["joint/webshop/actor/world_model_loss_scaled"] == 0.0
        assert actual.config.paw.loss_coefficient == 0.7
        assert metrics["joint/alfworld/actor/paw_use_v3_grad_mass"] > 0
        assert metrics["joint/webshop/actor/paw_use_v3_grad_mass"] > 0
        assert not any("reward_coef" in key or "cmae_clip" in key for key in metrics)
    worker.actor_lr_scheduler.step.assert_called_once_with()
    for expected_parameter, actual_parameter in zip(expected.actor_module.parameters(), actual.actor_module.parameters()):
        assert torch.equal(expected_parameter, actual_parameter)


def test_rollout_rng_checkpoint_round_trip_continues_stream(tmp_path):
    worker = _fsdp_worker()
    worker._is_rollout = True
    worker.rank = 0
    worker.checkpoint_manager = Mock()
    worker.checkpoint_manager.save_checkpoint.side_effect = lambda local_path, **kwargs: Path(local_path).mkdir(exist_ok=True)
    generator = torch.Generator().manual_seed(71)
    torch.rand(8, generator=generator)
    worker.rollout_sharding_manager = SimpleNamespace(gen_random_states=generator.get_state())
    path = str(tmp_path / "actor")
    worker.save_checkpoint(path)
    expected = torch.rand(8, generator=generator)
    worker.rollout_sharding_manager.gen_random_states = generator.get_state()
    worker.load_checkpoint(path)
    restored = torch.Generator()
    restored.set_state(worker.rollout_sharding_manager.gen_random_states)
    assert torch.equal(torch.rand(8, generator=restored), expected)
    assert (Path(path) / "rollout_rng_world_size_1_rank_0.pt").is_file()


def test_missing_legacy_rollout_rng_checkpoint_is_accepted(tmp_path):
    worker = _fsdp_worker()
    worker._is_rollout = True
    worker.rank = 0
    worker.checkpoint_manager = Mock()
    original_state = torch.Generator().manual_seed(71).get_state()
    worker.rollout_sharding_manager = SimpleNamespace(gen_random_states=original_state.clone())
    worker.load_checkpoint(str(tmp_path))
    assert torch.equal(worker.rollout_sharding_manager.gen_random_states, original_state)


@pytest.mark.parametrize("rollout_n,sequence_parallel,expected_mini", [(1, 1, 128), (2, 1, 256), (1, 2, 256)])
def test_fsdp_normalizes_raw_mini_once(rollout_n, sequence_parallel, expected_mini):
    worker = _fsdp_worker()
    worker.config.rollout.n = rollout_n
    worker.ulysses_sequence_parallel_size = sequence_parallel
    data = DataProto.from_dict({"input_ids": torch.ones(2, 1)}, meta_info={
        "global_token_num": [1, 1], "task_runtime": {
            "actor_ppo_mini_batch_size": 256, "actor_ppo_micro_batch_size_per_gpu": 32,
        },
    })
    worker.update_actor(data)
    worker.update_actor(data)
    assert data.meta_info["actor_ppo_mini_batch_size_per_rank"] == expected_mini
    assert data.meta_info["task_runtime"]["actor_ppo_mini_batch_size"] == 256
    assert worker.config.actor.ppo_mini_batch_size == 128


def test_fsdp_accepts_local_mini_smaller_than_or_not_divisible_by_micro():
    worker = _fsdp_worker()
    for global_mini in (2, 36):
        data = DataProto.from_dict({"input_ids": torch.ones(2, 1)}, meta_info={
            "global_token_num": [1, 1], "task_runtime": {
                "actor_ppo_mini_batch_size": global_mini, "actor_ppo_micro_batch_size_per_gpu": 8,
            },
        })
        worker.update_actor(data)
        assert data.meta_info["actor_ppo_mini_batch_size_per_rank"] == global_mini // 2


@pytest.mark.parametrize("role", ["rollout", "ref", "lora_ref"])
def test_log_prob_uses_current_task_micro_batch(role):
    worker = _fsdp_worker()
    worker._is_lora = role == "lora_ref"
    data = DataProto.from_dict({"input_ids": torch.ones(2, 1)}, meta_info={
        "task_runtime": {"rollout_log_prob_micro_batch_size_per_gpu": 16, "ref_log_prob_micro_batch_size_per_gpu": 8},
    })
    if role == "rollout":
        worker.compute_log_prob(data)
    else:
        worker.compute_ref_log_prob(data)
    assert data.meta_info["micro_batch_size"] == (16 if role == "rollout" else 8)
    assert worker.config.rollout.log_prob_micro_batch_size_per_gpu == 32
    assert worker.config.ref.log_prob_micro_batch_size_per_gpu == 32


def _vllm_rollout(monkeypatch):
    namespace = {
        "DataProto": DataProto, "torch": torch, "np": np, "TensorDict": TensorDict,
        "contextmanager": contextmanager, "vllm_version": "cpu-test", "get_response_mask": get_response_mask,
        "pad_2d_list_to_length": pad_2d_list_to_length, "_repeat_interleave": lambda value, repeats: value.repeat_interleave(repeats, dim=0),
        "_pre_process_inputs": lambda pad, row: row[row.ne(pad)].tolist(),
    }
    cls = _backend_methods("verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py", "vLLMRollout", {"generate_sequences", "update_sampling_params"}, namespace)
    rollout = cls()
    rollout.config = OmegaConf.create({"response_length": 4, "prompt_length": 8, "val_kwargs": {"top_k": -1, "top_p": 1., "temperature": 0.}})
    rollout.max_model_len = 16
    rollout.pad_token_id = 0
    rollout.lora_kwargs = {}
    rollout.sampling_params = SimpleNamespace(max_tokens=4, n=1, stop=["</action>"], temperature=1., top_p=1., top_k=-1, min_p=0., best_of=1)
    calls = []

    def generate(prompts, sampling_params, **kwargs):
        calls.append((sampling_params.max_tokens, prompts))
        sample = SimpleNamespace(token_ids=[3, 4], logprobs=[{3: SimpleNamespace(logprob=-1.)}, {4: SimpleNamespace(logprob=-2.)}])
        return [SimpleNamespace(outputs=[sample]) for _ in prompts]

    rollout.inference_engine = SimpleNamespace(generate=generate)
    return rollout, calls


def _generation_data(runtime=None, do_sample=True, validate=False):
    metadata = {"eos_token_id": 2, "do_sample": do_sample, "validate": validate}
    if runtime is not None:
        metadata["task_runtime"] = runtime
    return DataProto.from_dict({
        "input_ids": torch.tensor([[0, 0, 0, 0, 0, 7, 8, 9]]),
        "attention_mask": torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1]]),
        "position_ids": torch.tensor([[0, 0, 0, 0, 0, 0, 1, 2]]),
    }, meta_info=metadata)


@pytest.mark.parametrize("do_sample,validate", [(True, False), (False, False), (True, True)])
def test_vllm_task_lengths_stop_eos_and_padding(monkeypatch, do_sample, validate):
    rollout, calls = _vllm_rollout(monkeypatch)
    for response_limit in [2, 6, 3]:
        runtime = {"task_id": "alfworld", "max_prompt_length": 3, "max_response_length": response_limit}
        output = rollout.generate_sequences(_generation_data(runtime, do_sample, validate))
        assert calls[-1][0] == response_limit
        assert output.batch["prompts"].shape == (1, 3)
        assert output.batch["responses"].shape == (1, response_limit)
        assert output.batch["responses"][0, :2].tolist() == [3, 4]
        if response_limit > 2:
            assert output.batch["responses"][0, 2].item() == 2
        assert rollout.sampling_params.max_tokens == 4
        assert rollout.config.response_length == 4
    legacy = rollout.generate_sequences(_generation_data())
    assert calls[-1][0] == 4
    assert legacy.batch["prompts"].shape == (1, 8)
    assert legacy.batch["responses"].shape == (1, 4)


def test_vllm_restores_task_sampling_params_after_failure(monkeypatch):
    rollout, calls = _vllm_rollout(monkeypatch)
    rollout.inference_engine.generate = Mock(side_effect=RuntimeError("engine failure"))
    with pytest.raises(RuntimeError, match="engine failure"):
        rollout.generate_sequences(_generation_data({"max_prompt_length": 3, "max_response_length": 6}))
    assert rollout.sampling_params.max_tokens == 4


def test_vllm_rejects_task_prompt_and_engine_overflow(monkeypatch):
    rollout, calls = _vllm_rollout(monkeypatch)
    with pytest.raises(ValueError, match="prompt length 3 exceeds task limit 2"):
        rollout.generate_sequences(_generation_data({"task_id": "alfworld", "max_prompt_length": 2, "max_response_length": 4}))
    with pytest.raises(ValueError, match="requested sequence length 17 exceeds engine capacity 16"):
        rollout.generate_sequences(_generation_data({"max_prompt_length": 3, "max_response_length": 14}))
    assert calls == []


@pytest.mark.parametrize("observation", [False, True])
@pytest.mark.parametrize("names", [("alfworld", "webshop"), ("alfworld", "webshop", "search")])
def test_joint_diagnostic_worker_session_and_native_resume(monkeypatch, observation, names):
    actor = _actor(monkeypatch, observation=observation)
    worker = _fsdp_worker()
    worker.actor = actor
    worker.actor_optimizer = actor.actor_optimizer
    worker.rank = 0
    worker.world_size = 2
    worker.config.actor.strategy = "fsdp"
    worker.config.actor.gradient_diagnostics = {"enabled": True}
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 2},
                       normalized_mini=8, observation=observation)
    before = deepcopy(actor.actor_module.state_dict())
    for index in range(2):
        info = dict(global_step=1, pair_index=index, K=2, first=index == 0, last=index == 1)
        info.update(obs_enabled_by_task=dict.fromkeys(names, observation), adv_estimator="grpo")
        batches = [deepcopy(data) for _ in names]
        for name, batch in zip(names, batches):
            batch.meta_info["gradient_diagnostics"] = info
            batch.meta_info["task_runtime"]["task_id"] = name
        result = worker.diagnose_joint_gradients(*batches)
        payload = result.non_tensor_batch["gradient_diagnostics"][0]
        assert set(payload["detail"]["tasks"]) == set(names)
        assert (payload["summary"] is not None) == (index == 1)
    assert worker._joint_gradient_session is None
    worker.actor_lr_scheduler.step.assert_not_called()
    assert all(torch.equal(value, actor.actor_module.state_dict()[key]) for key, value in before.items())
    assert all(p.grad is None for p in actor.actor_module.parameters())
    data.meta_info["joint_scheduler_step"] = True
    for batch in batches:
        batch.meta_info["joint_scheduler_step"] = True
    result = worker.joint_update_actor(*batches)
    rows = result.non_tensor_batch["gradient_update_records"][0]
    assert len(rows) == 1 and rows[0]["successful"]
    worker.actor_lr_scheduler.step.assert_called_once_with()
