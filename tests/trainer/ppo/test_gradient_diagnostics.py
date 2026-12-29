"""Analytic gradient statistics and native actor replay invariants."""

from copy import deepcopy
import json
import random
import weakref

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.utils.gradient_diagnostics import (
    JointGradientSession, accumulate_geometry, append_jsonl, diagnostic_due, gradient_shards,
    measure_pair, measure_single_batch, preserve_actor, rng_state, summarize_updates, validate_diagnostics,
)


def gradients(a, w, observation=True):
    result = {}
    for task, value in (("alfworld", a), ("webshop", w)):
        for component, scale in (("grpo", 0.75), ("obs", 0.25), ("total", 1.0)):
            if component != "obs" or observation:
                result[f"{task}/{component}"] = {"p": torch.tensor(value, dtype=torch.float32) * scale}
    return result


@pytest.mark.parametrize("policy", ["grpo", "gigpo"])
def test_joint_geometry_matches_clipped_vectors(policy):
    session = JointGradientSession({"alfworld": True, "search": True}, policy)
    sample = {
        "alfworld/" + policy: {"p": torch.tensor([2., 0.])},
        "search/" + policy: {"p": torch.tensor([0., 4.])},
        "alfworld/obs": {"p": torch.tensor([3., 0.])},
        "search/obs": {"p": torch.tensor([-3., -6.])},
    }
    for task in session.tasks:
        sample[task + "/total"] = {"p": sample[task + "/" + policy]["p"] + sample[task + "/obs"]["p"]}
    detail = session.update(sample, dict.fromkeys(sample, 1.0))
    agent = torch.tensor([1., 2.])
    wm = torch.tensor([0., -3.])
    for scope, norm in (("alfworld", 1), ("search", 2), ("joint", agent.norm().item())):
        assert detail["ratios"]["joint_obs_over_policy/" + scope]["value"] == pytest.approx(3 / norm)
    for name, scale in (("actual", 1), ("rescaled_0_2", .2)):
        combined = agent + scale * wm
        raw = torch.dot(combined, agent) / agent.square().sum()
        assert detail["projections"]["projection_retention/pre_clip_" + name]["value"] == pytest.approx(raw.item())
        projected = torch.dot(combined / combined.norm().clamp_min(1), agent)
        expected = projected / torch.dot(agent / agent.norm().clamp_min(1), agent)
        assert detail["projections"]["projection_retention/" + name]["value"] == pytest.approx(expected.item())


def test_joint_geometry_cancellation_and_cumulative_counts():
    history = {}
    for step, batches in [(1, [(1, -1), (0, 1)]), (10, [(1, 1)]), (10, [(1, 2)])]:
        session = JointGradientSession({"alfworld": True, "webshop": False})
        for left, right in batches:
            sample = gradients([left], [right])
            del sample["webshop/obs"]
            sample["alfworld/obs"]["p"].fill_(.75)
            session.update(sample, dict.fromkeys(sample, 1.0))
        summary = session.summary()
        accumulate_geometry(history, step, summary)
    metrics = summary["metrics"]
    prefix = "grad_diag/cumulative/joint_obs_over_policy/"
    assert metrics[prefix + "joint/total_count"] == 3
    assert metrics[prefix + "joint/valid_count"] == 2
    assert metrics[prefix + "joint/gt1_count"] == 0
    assert metrics[prefix + "joint/median"] == pytest.approx(2 / 3)
    assert metrics[prefix + "alfworld/valid_count"] == 2
    assert metrics[prefix + "webshop/valid_count"] == 3


@pytest.mark.parametrize("limit", [0.5, 1., 2.])
def test_clipped_total_averages_vectors_before_norm(limit, monkeypatch):
    monkeypatch.setattr("verl.utils.gradient_diagnostics.CHUNK", 1)
    session = JointGradientSession(True, "grpo", grad_clip=limit)
    vectors = []
    for left, right in [([6, 0], [2, 0]), ([-2, 0], [-6, 0]), ([0, 1], [0, 0]), ([1, 0], [-1, 0])]:
        sample = gradients(left, right)
        vector = (torch.tensor(left) + torch.tensor(right)) / 2
        vectors.append(vector)
        detail = session.update(sample, dict.fromkeys(sample, 0.))
        assert detail["components"]["joint/total"]["clipped_norm"] == pytest.approx(min(limit, vector.norm().item()))
    metrics = session.summary()["metrics"]
    for part, scale in (("total", 1.), ("grpo", .75)):
        matrix = torch.stack(vectors).double() * scale
        matrix *= limit / matrix.norm(dim=1, keepdim=True).clamp_min(limit)
        norm, trace = matrix.mean(0).norm().item(), matrix.var(0).sum().item()
        prefix = f"grad_diag/joint/{part}/clipped_"
        assert metrics[prefix + "mean_gradient_norm"] == pytest.approx(norm)
        assert metrics[prefix + "variance_trace"] == pytest.approx(trace)
        assert metrics[prefix + "relative_variance"] == pytest.approx(trace / norm ** 2)


def test_clipped_relative_variance_with_zero_mean():
    session = JointGradientSession(True)
    for value in (2., -4.):
        sample = gradients([value], [value])
        session.update(sample, dict.fromkeys(sample, 0.))
    for part in ("total", "grpo"):
        stats = session.summary()["components"]["joint/" + part]
        assert stats["clipped_variance_trace"] == pytest.approx(2.)
        assert stats["clipped_relative_variance"] is None
        assert not stats["clipped_relative_variance_valid"]


def test_joint_diagnostic_uses_configured_task_names():
    session = JointGradientSession({"alfworld": False, "search": False})
    sample = {key.replace("webshop/", "search/"): value
              for key, value in gradients([1, 2], [3, 4], False).items()}
    session.update(sample, dict.fromkeys(sample, 1.0))
    summary = session.summary()
    assert "search/grpo" in summary["components"]
    assert "search/total" in summary["components"]
    assert "webshop/total" not in summary["components"]
    assert summary["components"]["joint/total"]["mean_gradient_norm"] == pytest.approx(13 ** .5)


@pytest.mark.parametrize("observation,zero_obs,mini_size", [(False, False, 8), (True, False, 3), (True, True, 3)])
def test_single_native_minibatches_match_real_updates(monkeypatch, observation, zero_obs, mini_size):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    actor = _actor(monkeypatch, observation=observation)
    reference = _actor(monkeypatch, observation=observation)
    actor.actor_optimizer = torch.optim.AdamW(actor.actor_module.parameters(), lr=1e-3)
    reference.actor_optimizer = torch.optim.AdamW(reference.actor_module.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(actor.actor_optimizer, step_size=1)
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference.actor_optimizer, step_size=1)
    data = _actor_data(actor, normalized_mini=mini_size, observation=observation)
    if zero_obs:
        data.batch["world_model_mask"].zero_()
    metadata = deepcopy(data.meta_info)
    details, summary = measure_single_batch(actor, data, "webshop", observation)
    sizes = [min(mini_size, len(data) - i) for i in range(0, len(data), mini_size)]
    assert [d["tasks"]["webshop"]["rows_per_rank"] for d in details] == sizes
    assert ("obs_tokens" in details[0]["tasks"]["webshop"]) == observation
    assert summary["metrics"]["grad_diag/K"] == len(sizes)
    policy = summary["components"]["webshop/grpo"]
    assert policy["clipped_mean_gradient_norm"] is not None
    assert (policy["clipped_variance_trace"] is not None) == (len(sizes) > 1)
    if len(sizes) == 1:
        assert policy["clipped_relative_variance"] is None
    assert data.meta_info == metadata
    assert set(summary["components"]) == ({"webshop/grpo", "webshop/total", "webshop/obs"}
                                          if observation else {"webshop/grpo", "webshop/total"})
    assert summary["components"]["webshop/grpo"]["variance_valid"] == (len(sizes) > 1)
    assert all(not item["cosines"] for item in details)
    if observation:
        ratio = details[0]["ratios"]["webshop/obs_over_grpo"]["value"]
        assert ratio == pytest.approx(details[0]["components"]["webshop/obs"]["norm"]
                                      / details[0]["components"]["webshop/grpo"]["norm"])
    else:
        assert not summary["comparisons"]
    assert actor.update_policy(data) == reference.update_policy(data)
    scheduler.step()
    reference_scheduler.step()
    torch.testing.assert_close(actor.actor_optimizer.state_dict(), reference.actor_optimizer.state_dict(), rtol=0, atol=0)
    assert scheduler.state_dict() == reference_scheduler.state_dict()
    for actual, expected in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gigpo_replay_uses_policy_loss_and_gigpo_labels(monkeypatch):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    actor = _actor(monkeypatch, observation=True)
    data = _actor_data(actor, normalized_mini=8, observation=True)
    results = {}
    for estimator in ("grpo", "gigpo"):
        session = JointGradientSession(True, estimator)
        detail = measure_pair(actor, deepcopy(data), deepcopy(data), session)
        results[estimator] = detail["components"][f"joint/{estimator}"]
        assert f"grad_diag/norm_ratio/alfworld/obs_over_{estimator}" in session.summary()["metrics"]
    assert results["gigpo"] == results["grpo"]


def test_joint_variance_keeps_cross_task_covariance():
    session = JointGradientSession(True)
    samples = [gradients([1, 2], [-1, -2]), gradients([3, 4], [-3, -4]), gradients([5, 6], [-5, -6])]
    for sample in samples:
        sample["webshop/grpo"]["p"].neg_()
        detail = session.update(sample, dict.fromkeys(sample, 2.0))
        assert not detail["cosines"]
        assert detail["components"]["joint/grpo"]["norm"] == pytest.approx(sample["alfworld/grpo"]["p"].norm().item())
    summary = session.summary()
    a = summary["components"]["alfworld/total"]
    assert a["variance_trace"] == pytest.approx(8.0)
    assert a["mean_gradient_norm"] == pytest.approx(5.0)
    assert a["relative_variance"] == pytest.approx(8 / 25)
    joint = summary["components"]["joint/total"]
    assert joint["variance_trace"] == 0
    assert joint["relative_variance"] is None
    assert summary["metrics"]["grad_diag/joint/grpo/variance_trace"] == pytest.approx(8 * .75**2)
    assert summary["components"]["joint/grpo"]["mean_gradient_norm"] == pytest.approx(3.75)
    assert not any("cosine" in name for name in summary["metrics"])
    assert summary["metrics"]["grad_diag/norm_ratio/alfworld/obs_over_grpo"] == pytest.approx(1 / 3)


def test_single_pair_baseline_and_zero_gradient():
    session = JointGradientSession(False)
    sample = gradients([0, 0], [1, 0], False)
    detail = session.update(sample, dict.fromkeys(sample, 0.0))
    summary = session.summary()
    assert summary["components"]["joint/total"]["variance_trace"] is None
    assert summary["components"]["alfworld/obs"]["reason"] == "not_applicable"
    assert not detail["cosines"]
    assert summary["components"]["joint/grpo"]["variance_trace"] is None
    assert "grad_diag/cosine/alfworld_total__webshop_total" not in summary["metrics"]


def test_nonfinite_invalidates_whole_component_not_other_components():
    session = JointGradientSession(True)
    for k in range(3):
        sample = gradients([1, 2], [3, 4])
        if k == 1:
            sample["alfworld/grpo"]["p"][0] = float("nan")
        session.update(sample, dict.fromkeys(sample, 1.0))
    result = session.summary()
    assert not result["components"]["alfworld/grpo"]["valid"]
    assert result["components"]["alfworld/grpo"]["count"] == 3
    assert result["components"]["joint/total"]["valid"]
    assert not result["components"]["joint/grpo"]["valid"]
    assert "grad_diag/joint/grpo/variance_trace" not in result["metrics"]


def test_shard_padding_and_shared_parameters():
    model = torch.nn.Module()
    model.p = torch.nn.Parameter(torch.ones(5))
    model.shared = model.p
    model.p._shard_numel_padded = 2
    model.p.grad = torch.tensor([1., 2., 3., 100., 100.])
    shards = gradient_shards(model)
    assert len(shards) == 1
    assert shards["p"].tolist() == [1, 2, 3]


def test_replay_releases_totals_before_collecting_components(monkeypatch):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    actor = _actor(monkeypatch, observation=True, use_v3=True)
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 2},
                       normalized_mini=8, observation=True)
    session = JointGradientSession(True)
    copies, live_counts = [], []

    def track(model):
        shards = gradient_shards(model)
        copies.append([weakref.ref(tensor) for tensor in shards.values()])
        live_counts.append(sum(any(ref() is not None for ref in copy) for copy in copies))
        return shards

    monkeypatch.setattr("verl.utils.gradient_diagnostics.gradient_shards", track)
    for _ in range(2):
        measure_pair(actor, data, deepcopy(data), session)
        assert all(ref() is None for copy in copies for ref in copy)
        assert all(moment.mean is not None for moment in session.moments.values())
    assert live_counts == [1, 2, 1, 2, 3, 4] * 2


@pytest.mark.parametrize("enabled,interval,expected", [
    (False, 10, []), (True, 10, [1, 10, 20]), (True, 1, [1, 2, 9, 10, 11, 20]),
])
def test_schedule_and_validation(enabled, interval, expected):
    options = dict(enabled=enabled, interval=interval)
    assert [s for s in (1, 2, 9, 10, 11, 20) if diagnostic_due(options, s)] == expected
    config = OmegaConf.create(dict(strategy="fsdp", ppo_epochs=1, gradient_diagnostics=options))
    validate_diagnostics(config, 2)
    if enabled:
        with pytest.raises(ValueError):
            validate_diagnostics(config, 1)
        config.ppo_epochs = 2
        with pytest.raises(ValueError):
            validate_diagnostics(config, 2)


@pytest.mark.parametrize("interval", [0, -1, 1.5])
def test_validation_rejects_invalid_interval(interval):
    config = OmegaConf.create(dict(strategy="fsdp", gradient_diagnostics=dict(enabled=True, interval=interval)))
    with pytest.raises(ValueError, match="positive integer"):
        validate_diagnostics(config, 2)


@pytest.mark.parametrize("world_size,fsdp_size", [(2, -1), (4, -1), (4, 4), (4, 8), (8, -1)])
def test_validation_accepts_multi_rank_full_sharding(world_size, fsdp_size):
    config = OmegaConf.create(dict(strategy="fsdp", gradient_diagnostics=dict(enabled=True),
                                   fsdp_config=dict(fsdp_size=fsdp_size)))
    validate_diagnostics(config, world_size)


@pytest.mark.parametrize("world_size,fsdp_size", [(1, -1), (4, 0), (4, 1), (4, 2), (8, 4)])
def test_validation_rejects_non_full_sharding(world_size, fsdp_size):
    config = OmegaConf.create(dict(strategy="fsdp", gradient_diagnostics=dict(enabled=True),
                                   fsdp_config=dict(fsdp_size=fsdp_size)))
    with pytest.raises(ValueError, match=f"world_size={world_size}, fsdp_size={fsdp_size}"):
        validate_diagnostics(config, world_size)


@pytest.mark.parametrize("loss_type,use_weight,method,accepted", [
    ("cmae", False, "legacy", True), ("cmae", True, "legacy", False),
    ("cmae", True, "v3", False), ("use_v3", True, "legacy", False),
    ("use_v3", True, "v3", True), ("use_v3", False, "v3", False), ("ce", False, "legacy", False),
])
def test_validation_supports_standard_paw_and_v3(loss_type, use_weight, method, accepted):
    config = OmegaConf.create(dict(strategy="fsdp", gradient_diagnostics=dict(enabled=True),
        paw=dict(enabled=True, loss_type=loss_type, use_weight=dict(enabled=use_weight, method=method))))
    if accepted:
        validate_diagnostics(config, 2)
    else:
        with pytest.raises(ValueError, match="standard PAW CMAE"):
            validate_diagnostics(config, 2)


@pytest.mark.parametrize("empty", [None, "mask", "reward", "threshold"])
def test_paw_diagnostic_matches_weighted_cmae_gradient(monkeypatch, empty):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data
    from verl.trainer.ppo.core_algos import compute_world_model_loss

    actor = _actor(monkeypatch, observation=True, paw=True)
    actor.config.observation_prediction.loss_coefficient = 4.0
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 3},
                       normalized_mini=8, observation=True)
    if empty == "mask":
        data.batch["world_model_mask"].zero_()
    elif empty == "reward":
        data.batch["wm_ep_group_mean"].fill_(10.0)
    elif empty == "threshold":
        actor.config.paw.cmae_threshold = 0.0

    _, _, full_log_prob = actor._forward_micro_batch(data.batch, temperature=1.0, return_full_log_probs=True)
    expected_loss = compute_world_model_loss(full_log_prob, data.batch["world_model_mask"],
        loss_type="cmae", cmae_threshold=actor.config.paw.cmae_threshold,
        per_row_coef=(1 - data.batch["wm_ep_group_mean"] / 10).clamp_min(0)) * 0.7
    expected_gradients = torch.autograd.grad(expected_loss, tuple(actor.actor_module.parameters()))
    expected_norm = sum(g.square().sum() for g in expected_gradients).sqrt().item()
    detail = measure_pair(actor, deepcopy(data), deepcopy(data), JointGradientSession(True))
    for task in ("alfworld", "webshop"):
        actual = detail["components"][f"{task}/obs"]
        assert actual["loss"] == pytest.approx(expected_loss.item(), abs=1e-7)
        assert actual["norm"] == pytest.approx(expected_norm, abs=1e-7)
        assert detail["tasks"][task]["obs_loss_coefficient"] == 0.7
        assert detail["tasks"][task]["obs_loss_type"] == "cmae"
    if empty is not None:
        assert expected_norm == 0.0
    else:
        assert expected_norm > 0


@pytest.mark.parametrize("empty", [None, "mask", "use"])
def test_v3_diagnostic_matches_formula_and_stops_use_gradient(monkeypatch, empty):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    actor = _actor(monkeypatch, observation=True, use_v3=True)
    actor.config.observation_prediction.loss_coefficient = 4.0
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 3},
                       normalized_mini=8, observation=True)
    if empty == "mask":
        data.batch["world_model_mask"].zero_()
    elif empty == "use":
        data.batch["wm_use_token_resp"].zero_()
    data.batch["wm_use_token_resp"].requires_grad_(True)
    _, _, log_prob = actor._forward_micro_batch(data.batch, temperature=1.0, return_full_log_probs=True)
    p = log_prob[:, :-1].exp()
    u = torch.nn.functional.pad(data.batch["wm_use_token_resp"].detach(), (1, 0))[:, 1:]
    mask = data.batch["world_model_mask"][:, 1:]
    loss_mat = ((1 + u) * torch.log1p(u) - (p + u) * (p + u).log() + p * p.log()) / (2 * np.log(2))
    expected_loss = (loss_mat * mask).sum() / mask.sum().clamp_min(1)
    gradients = torch.autograd.grad(expected_loss, tuple(actor.actor_module.parameters()))
    expected_norm = sum(g.square().sum() for g in gradients).sqrt().item()
    webshop = deepcopy(data)
    webshop.meta_info["task_runtime"]["paw_loss_coefficient"] = 0.2
    detail = measure_pair(actor, data, webshop, JointGradientSession(True))
    for task, coefficient in (("alfworld", 0.7), ("webshop", 0.2)):
        actual = detail["components"][f"{task}/obs"]
        assert actual["loss"] == pytest.approx(expected_loss.item() * coefficient, abs=1e-7)
        assert actual["norm"] == pytest.approx(expected_norm * coefficient, abs=1e-7)
        assert detail["tasks"][task]["obs_loss_coefficient"] == coefficient
        assert detail["tasks"][task]["obs_loss_type"] == "use_v3"
    assert data.batch["wm_use_token_resp"].grad is None
    assert (expected_norm > 1e-7) == (empty is None)


def test_update_aggregation_and_strict_json(tmp_path):
    rows = [dict(successful=True, skipped=False, clipped=True, clip_coef=.25),
            dict(successful=True, skipped=False, clipped=False, clip_coef=1.),
            dict(successful=False, skipped=True, clipped=None, clip_coef=None)]
    metrics = summarize_updates(rows)
    assert metrics["grad_update/joint/clip_rate"] == .5
    assert metrics["grad_update/joint/clip_coef_mean"] == .625
    assert metrics["grad_update/joint/successful_updates"] == 2
    assert metrics["grad_update/joint/skipped_updates"] == 1
    path = tmp_path / "metrics.jsonl"
    append_jsonl(path, dict(value=float("inf"), metrics=metrics))
    assert json.loads(path.read_text())["value"] is None


@pytest.mark.parametrize("mode", ["grpo", "ce", "paw", "v3"])
@pytest.mark.parametrize("short_micro_batches", [False, True])
def test_native_actor_replay_preserves_training(monkeypatch, mode, short_micro_batches):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    observation = mode != "grpo"
    actor = _actor(monkeypatch, observation=observation, paw=mode == "paw", use_v3=mode == "v3")
    reference = _actor(monkeypatch, observation=observation, paw=mode == "paw", use_v3=mode == "v3")
    actor.config.observation_prediction.loss_coefficient = 0.3
    reference.config.observation_prediction.loss_coefficient = 0.3
    for target in (actor, reference):
        target.actor_optimizer = torch.optim.AdamW(target.actor_module.parameters(), lr=.001)
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 2},
                       normalized_mini=8, observation=observation)
    other = deepcopy(data)
    other.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"] = 1
    other.batch["advantages"].mul_(-.5)
    if short_micro_batches:
        data = data.select_idxs(np.arange(18) % 8)
        other = other.select_idxs(np.arange(17) % 8)
        data.meta_info["actor_ppo_mini_batch_size_per_rank"] = 18
        other.meta_info["actor_ppo_mini_batch_size_per_rank"] = 17
        data.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"] = 8
        other.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"] = 6
    for target in (actor, reference):
        target.update_policy(deepcopy(data))
    actor.actor_module.eval()
    reference.actor_module.eval()
    before = deepcopy(actor.actor_module.state_dict())
    optimizer_before = deepcopy(actor.actor_optimizer.state_dict())
    accumulation_before = actor.gradient_accumulation
    rng = rng_state()
    session = JointGradientSession(observation)
    measure_pair(actor, deepcopy(data), deepcopy(other), session)
    assert not actor.actor_module.training
    assert not hasattr(actor, "_diagnostic_loss_hook")
    assert actor.gradient_accumulation == accumulation_before
    optimizer_after = actor.actor_optimizer.state_dict()
    assert optimizer_after["param_groups"] == optimizer_before["param_groups"]
    assert optimizer_after["state"].keys() == optimizer_before["state"].keys()
    for key, values in optimizer_before["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(optimizer_after["state"][key][name], value, rtol=0, atol=0)
    assert all(torch.equal(value, actor.actor_module.state_dict()[key]) for key, value in before.items())
    assert all(p.grad is None for p in actor.actor_module.parameters())
    assert random.getstate() == rng[0]
    assert np.array_equal(np.random.get_state()[1], rng[1][1])
    assert torch.equal(torch.get_rng_state(), rng[2])
    for target in (actor, reference):
        target.update_policy(deepcopy(data), optimizer_step=False, loss_scale=.5)
        target.update_policy(deepcopy(other), zero_grad=False, loss_scale=.5)
    for a, b in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_native_actor_exception_restores_rng_and_hook(monkeypatch):
    from tests.trainer.ppo.test_task_worker_runtime import _actor, _actor_data

    actor = _actor(monkeypatch, observation=True)
    data = _actor_data(actor, runtime={"actor_ppo_micro_batch_size_per_gpu": 2}, normalized_mini=8, observation=True)
    original = object()
    actor._diagnostic_loss_hook = original
    state = rng_state()

    def fail(*args, **kwargs):
        torch.rand(3)
        raise RuntimeError("injected failure")

    monkeypatch.setattr(actor, "_forward_micro_batch", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        measure_pair(actor, data, deepcopy(data), JointGradientSession(True))
    assert actor._diagnostic_loss_hook is original
    assert torch.equal(torch.get_rng_state(), state[2])
    assert all(p.grad is None for p in actor.actor_module.parameters())


def test_native_clipping_and_nonfinite_skip(monkeypatch):
    from tests.trainer.ppo.test_task_worker_runtime import _actor

    actor = _actor(monkeypatch)
    parameter = next(actor.actor_module.parameters())
    parameter.grad = torch.full_like(parameter, .5)
    norm = actor._optimizer_step()
    record = actor._last_optimizer_step_stats
    assert record["successful"] and not record["skipped"] and record["clipped"]
    assert record["clip_coef"] == pytest.approx(float((1. / (norm + 1e-6)).clamp(max=1.)))
    before = parameter.detach().clone()
    parameter.grad = torch.full_like(parameter, float("nan"))
    actor._optimizer_step()
    assert actor._last_optimizer_step_stats["skipped"]
    assert actor._last_optimizer_step_stats["clip_coef"] is None
    assert torch.equal(before, parameter)


def test_buffer_modes_and_random_state_restore(monkeypatch):
    from tests.trainer.ppo.test_task_worker_runtime import _actor

    actor = _actor(monkeypatch)
    actor.actor_module.register_buffer("counter", torch.tensor(4.))
    actor.actor_module.eval()
    before = rng_state()
    with preserve_actor(actor) as reset:
        actor.actor_module.train()
        actor.actor_module.counter.add_(10)
        torch.rand(5)
        np.random.rand(5)
        random.random()
        reset()
        assert actor.actor_module.counter.item() == 4
        assert not actor.actor_module.training
        assert torch.equal(torch.get_rng_state(), before[2])
        actor.actor_module.counter.add_(1)
        actor.actor_module.train()
    assert actor.actor_module.counter.item() == 4
    assert not actor.actor_module.training
