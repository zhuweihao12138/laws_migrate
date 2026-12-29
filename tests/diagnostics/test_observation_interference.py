"""CPU checks of diagnostic math, native losses, populated Adam restore and outputs."""
import contextlib
import copy
import json
import random
from types import SimpleNamespace, MethodType

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from diagnostics.observation_interference.batches import action_content_masks, check_disjoint, check_groups, make_common_probe, native_indices, save_batch, selected_batch
from diagnostics.observation_interference.gradients import move_equal_norm, statistics
from diagnostics.observation_interference.progress import heartbeat
from diagnostics.observation_interference.report import generate_report
from diagnostics.observation_interference.run import describe, parse_args
from diagnostics.observation_interference.state import Snapshot, clone_cpu, equal_tree
from diagnostics.observation_interference.storage import atomic_json, initialize_output
from verl import DataProto


@pytest.fixture
def native_actor(monkeypatch):
    from verl.utils import torch_functional
    from verl.utils.debug import performance
    from verl.workers.actor import dp_actor
    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: ("0", "0", "0", "0"))
    monkeypatch.setattr(torch_functional, "FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False)
    monkeypatch.setattr(dp_actor, "get_torch_device", lambda: SimpleNamespace(current_device=lambda: "cpu"))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(16, 16)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.embedding(input_ids))

    torch.manual_seed(13)
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    config = OmegaConf.create(dict(use_remove_padding=False, use_torch_compile=False, ulysses_sequence_parallel_size=1,
                                  paw=dict(enabled=False), observation_prediction=dict(enabled=True, loss_coefficient=1.),
                                  ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=2, ppo_epochs=1,
                                  use_dynamic_bsz=False, use_kl_loss=True, kl_loss_type="low_var_kl", kl_loss_coef=.001,
                                  clip_ratio=.2, clip_ratio_low=None, clip_ratio_high=None, entropy_coeff=.001,
                                  loss_agg_mode="token-mean", policy_loss=dict(loss_mode="vanilla"), grad_clip=1.))
    actor = dp_actor.DataParallelPPOActor(config, model, optimizer)
    data = DataProto.from_dict(dict(
        responses=torch.tensor([[3, 4, 2, 5, 6, 2, 0]] * 4),
        input_ids=torch.tensor([[1, 3, 4, 2, 5, 6, 2, 0]] * 4),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]] * 4),
        position_ids=torch.tensor([[0, 1, 2, 3, 4, 5, 6, 0]] * 4),
        wm_obs_mask_resp=torch.tensor([[0., 0., 0., 1., 1., 1., 0.]] * 4),
        world_model_mask=torch.tensor([[0., 0., 0., 0., 0., 1., 1., 0.]] * 4),
        advantages=torch.tensor([[1.] * 7, [-1.] * 7, [.5] * 7, [-.3] * 7])),
        meta_info=dict(temperature=1., task_runtime=dict(actor_ppo_micro_batch_size_per_gpu=2)))
    with torch.no_grad():
        _, lp = actor._forward_micro_batch(data.batch, temperature=1.)
    data.batch["old_log_probs"] = lp.clone()
    data.batch["ref_log_prob"] = lp.clone() - .1
    return actor, model, optimizer, scheduler, data


def test_native_loss_hook_identity_and_component_sum(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    # Populate m/v/step before snapshot, as on the real trained checkpoints.
    actor.update_policy(copy.deepcopy(data))
    scheduler.step()
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    actor.update_policy(copy.deepcopy(data))
    normal = clone_cpu(model.state_dict())
    snapshot.restore(model, optimizer, scheduler, actor)
    actor._diagnostic_loss_hook = lambda parts, *_args, **_kwargs: parts["total"]
    actor.update_policy(copy.deepcopy(data))
    assert equal_tree(normal, clone_cpu(model.state_dict()))
    original_step = actor._optimizer_step
    gradients = {}
    try:
        for component in ("grpo", "obs_ce", "entropy", "kl", "total"):
            snapshot.restore(model, optimizer, scheduler, actor)
            actor._diagnostic_loss_hook = lambda parts, *_args, key=component, **_kwargs: parts[key]

            def capture():
                gradients[component] = torch.cat([p.grad.detach().flatten().clone() for p in model.parameters()])
                return gradients[component].norm()

            actor._optimizer_step = capture
            actor.update_policy(copy.deepcopy(data))
        assert torch.allclose(gradients["total"], sum(gradients[k] for k in ("grpo", "obs_ce", "entropy", "kl")), atol=.003, rtol=.03)
    finally:
        actor._optimizer_step = original_step
        del actor._diagnostic_loss_hook
        assert snapshot.restore(model, optimizer, scheduler, actor)["restored"]


def test_zero_ce_same_update_and_action_mask_excludes_observation(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    actor.config.observation_prediction.loss_coefficient = 0.
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    actor.update_policy(copy.deepcopy(data))
    expected = clone_cpu(model.state_dict())
    snapshot.restore(model, optimizer, scheduler, actor)
    actor._diagnostic_loss_hook = lambda p, *_args, **_kwargs: p["grpo"] + p["entropy"] + p["kl"]
    actor.update_policy(copy.deepcopy(data))
    assert equal_tree(expected, clone_cpu(model.state_dict()))
    seen = []

    def capture(parts, micro, scale, *, log_prob, response_mask):
        seen.append(response_mask)
        assert torch.equal(response_mask[:, 3:], torch.zeros_like(response_mask[:, 3:]))
        return parts["grpo"]

    snapshot.restore(model, optimizer, scheduler, actor)
    actor._diagnostic_loss_hook = capture
    actor.update_policy(copy.deepcopy(data))
    assert len(seen) == 2


def test_populated_adam_rng_scheduler_restore_branch_order(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    actor.update_policy(copy.deepcopy(data))
    scheduler.step()
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    assert len(snapshot.optimizer["state"]) > 0

    def run(obs):
        assert snapshot.restore(model, optimizer, scheduler, actor)["restored"]
        actor.config.observation_prediction.loss_coefficient = obs
        # All RNG streams must be reset even when a branch consumes them.
        draws = (random.random(), float(np.random.rand()), torch.rand(3))
        actor.update_policy(copy.deepcopy(data))
        scheduler.step()
        return clone_cpu(model.state_dict()), draws

    first = {obs: run(obs) for obs in (0, 1)}
    second = {obs: run(obs) for obs in (1, 0)}
    assert equal_tree(first, second)
    check = snapshot.restore(model, optimizer, scheduler, actor)
    assert all(value for key, value in check.items() if key != "parameter_max_abs_delta")
    assert check["parameter_max_abs_delta"] == 0
    # No CPU alias: mutating a live parameter cannot mutate snapshot storage.
    saved = clone_cpu(snapshot.parameters)
    with torch.no_grad():
        next(model.parameters()).add_(1)
    assert equal_tree(snapshot.parameters, saved)


@pytest.mark.parametrize("right,cosine", [([1., 0.], 1.), ([0., 1.], 0.), ([-1., 0.], -1.), ([0., 0.], None)])
def test_analytic_cosines(right, cosine):
    row = statistics({"a": torch.tensor([1., 0.])}, {"a": torch.tensor(right)})[0]
    assert row["cosine"] == cosine
    assert row["valid"] == (cosine is not None)


def test_shard_reduction_is_global_dot_not_average_cosine(monkeypatch):
    import diagnostics.observation_interference.gradients as gradients
    # Rank 0 has (1,0) vs (1,0); rank 1 has (0,10) vs (0,-10).
    monkeypatch.setattr(gradients, "reduce_values", lambda values, op=None: [values[0]+100, values[1]+100, values[2]-100])
    row = gradients.statistics({"x": torch.tensor([1., 0.])}, {"x": torch.tensor([1., 0.])})[0]
    assert row["cosine"] == pytest.approx(-99/101)
    assert row["cosine"] != 0  # Averaging rank cosines would incorrectly give zero.


def test_equal_norm_changes_only_parameters_and_restores(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    actor.update_policy(copy.deepcopy(data))
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    gradient = {k: torch.ones_like(p) for k, p in model.named_parameters()}
    result = move_equal_norm(model, gradient, .05)
    actual = torch.cat([(p.detach()-snapshot.parameters[k]).flatten() for k, p in model.named_parameters()]).norm().item()
    assert result["valid"] and actual == pytest.approx(.05, rel=.001)
    assert equal_tree(snapshot.optimizer, clone_cpu(optimizer.state_dict()))
    assert snapshot.restore(model, optimizer, scheduler, actor)["restored"]
    assert not move_equal_norm(model, {k: g*0 for k, g in gradient.items()}, .05)["valid"]


def test_real_rank_minibatch_selection_preserves_fixed_advantages():
    batch = DataProto.from_dict(dict(advantages=torch.arange(1024).view(-1, 1)),
                               meta_info=dict(task_runtime=dict(task_id="alfworld")))
    selected = selected_batch(batch, 256, 32)
    assert native_indices(1024, 256) == list(range(128)) + list(range(512, 640))
    assert selected.batch["advantages"].flatten().tolist() == native_indices(1024, 256)
    equal = selected_batch(batch, 64, 8)
    assert equal.batch["advantages"].flatten().tolist() == list(range(32))+list(range(512, 544))
    with pytest.raises(ValueError, match="full native mini"):
        native_indices(128, 256)


class CharacterTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)

    def __call__(self, text, **kwargs):
        return dict(input_ids=[ord(x) for x in text], offset_mapping=[(i, i+1) for i in range(len(text))])


def test_action_span_fail_closed_and_task_disjointness():
    texts = ["<think>x</think><action>look</action>", "<think>x</think><action>look"]
    width = max(map(len, texts))
    ids = torch.tensor([[ord(x) for x in text]+[0]*(width-len(text)) for text in texts])
    batch = DataProto.from_dict(dict(responses=ids, attention_mask=ids.ne(0).long()),
                               non_tensors=dict(diagnostic_task_id=np.array(["train1", "train2"], dtype=object)))
    action_content_masks(batch, CharacterTokenizer())
    assert batch.batch["diagnostic_action_mask"].sum(1).tolist() == [4, 0]
    assert batch.non_tensor_batch["diagnostic_action_parse_reason"][1]
    probe = copy.deepcopy(batch)
    probe.non_tensor_batch["diagnostic_task_id"] = np.array(["test1", "test2"], dtype=object)
    assert check_disjoint([batch], probe)["overlap"] == []
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint([batch], batch)


def test_noncanonical_generated_bpe_keeps_original_action_tokens():
    class Noncanonical(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            return dict(input_ids=[999], offset_mapping=[(0, len(text))])
    text = "<think>x</think><action>look</action>"
    ids = torch.tensor([[ord(char) for char in text]])
    batch = DataProto.from_dict(dict(responses=ids.clone(), attention_mask=torch.ones_like(ids)))
    action_content_masks(batch, Noncanonical())
    assert batch.batch["diagnostic_action_mask"].sum().item() == 4
    assert torch.equal(batch.batch["responses"], ids)
    assert batch.non_tensor_batch["diagnostic_action_parse_reason"].tolist() == [""]


def test_groups_are_complete_before_advantage_and_minibatch_selection():
    batch = DataProto.from_dict(dict(input_ids=torch.ones(4, 1)), non_tensors=dict(
        uid=np.array(["u0", "u0", "u1", "u1"], dtype=object),
        traj_uid=np.array(["t0", "t1", "t2", "t3"], dtype=object),
        diagnostic_task_id=np.array(["goal0", "goal0", "goal1", "goal1"], dtype=object)))
    assert check_groups(batch, 2, 2)["trajectories"] == 4
    batch.non_tensor_batch["diagnostic_task_id"][1] = "other_goal"
    with pytest.raises(ValueError, match="GRPO groups"):
        check_groups(batch, 2, 2)


def test_success_probe_alignment_copies_have_zero_nll_weight(tmp_path):
    batch = DataProto.from_dict(dict(input_ids=torch.ones(4, 1), diagnostic_action_mask=torch.ones(4, 1)),
                               non_tensors=dict(diagnostic_success=np.array([True, True, True, False], dtype=object),
                                                diagnostic_action_parse_reason=np.array([""]*4, dtype=object)),
                               meta_info=dict(task_runtime=dict(actor_ppo_micro_batch_size_per_gpu=1), action_mask_version=2))
    save_batch(tmp_path / "batches/grpo280/alfworld/probe.pkl", batch)
    manifest = make_common_probe(tmp_path)
    selected = DataProto.load_from_disk(tmp_path / "common_probe/alfworld.pkl")
    assert manifest["alfworld"]["original_rows"] == 3 and len(selected) == 4
    assert selected.batch["diagnostic_nll_weight"].tolist() == [1., 1., 1., 0.]
    assert not manifest["webshop"]["available"]


def test_cli_smoke_counts_resume_identity_and_progress(tmp_path, capsys):
    config = parse_args(["all", "--output-dir", str(tmp_path / "formal")])
    assert describe(config)["collection_trajectories"] == 4608
    smoke = parse_args(["smoke", "--output-dir", str(tmp_path / "smoke")])
    assert smoke["replicates"] == 1 and smoke["goals"] == 2
    staged = parse_args(["interventions", "--smoke-profile", "--output-dir", str(tmp_path / "smoke")])
    assert staged["smoke"] and staged["replicates"] == 1
    initialize_output(config)
    with pytest.raises(ValueError, match="already exists"):
        initialize_output(config)
    config.update(resume=True, stage="gradients")
    initialize_output(config)
    config["seed"] += 1
    with pytest.raises(ValueError, match="differs"):
        initialize_output(config)
    import time
    with heartbeat("slow-test", seconds=.01, label="model/task/component"):
        time.sleep(.035)
    output = capsys.readouterr().out
    assert "slow-test/waiting" not in output and "slow-test/done" in output


def test_preflight_does_not_prevent_fresh_experiment(tmp_path):
    config = parse_args(["preflight", "--output-dir", str(tmp_path)])
    initialize_output(config)
    config["stage"] = "all"
    initialize_output(config)
    assert json.loads((tmp_path / "manifest.json").read_text())["started"] is True


def test_gpu_auto_selects_idle_pair_and_override(monkeypatch):
    from diagnostics.observation_interference import gpus
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = [dict(index=str(i), uuid=f"GPU-diagnostic-unit-test-{i}", name="test", total=24000, used=0, util=0, idle=i!=0) for i in range(4)]
    monkeypatch.setattr(gpus, "inventory", lambda: devices)
    with gpus.selected_pair() as chosen:
        assert {g["index"] for g in chosen}.issubset({"1", "2", "3"})
    with gpus.selected_pair("0,3") as chosen:
        assert [g["index"] for g in chosen] == ["0", "3"]
    with pytest.raises(ValueError, match="Two distinct"):
        with gpus.selected_pair("0"):
            pass


def test_report_paired_extra_effect_and_empty_report(tmp_path):
    path = tmp_path / "parts/m"
    atomic_json(tmp_path / "manifest.json", {"config": dict(models={"m": "local"}, selected_models=["m"], replicates=1, smoke=True)})
    before = {"common_success/alfworld": dict(action_nll=1., reply_nll=2.)}
    for branch, value in (("webshop-action", 1.1), ("webshop-action+obs", 1.4)):
        atomic_json(path / f"intervention_000_native_{branch}.json",
                    dict(model="m", repeat=0, mode="native", branch=branch, task="webshop", valid=True, reason="",
                         before=before, after={"common_success/alfworld": dict(action_nll=value, reply_nll=2.)},
                         update=dict(valid=True, reason="", optimizer_updates=1, optimizer_step_attempts=1),
                         restore_before=dict(restored=True), restore_after=dict(restored=True)))
    summary = generate_report(tmp_path)
    row = next(x for x in summary["observation_extra_effects"] if x["metric"] == "action_nll")
    assert row["mean"] == pytest.approx(.3)
    assert summary["all_requested_units_present"] is False and summary["smoke"] is True
    assert not any("gradient_cosines" in name for name in summary["figures"])
    assert (tmp_path / "tables/update_checks.csv").exists()
    empty = tmp_path / "empty"
    generate_report(empty)
    assert "尚无 GPU 实验结果" in (empty / "report.md").read_text()


def test_runtime_files_are_local_and_cleanup_restores_environment(tmp_path, monkeypatch):
    import os
    import tempfile
    from diagnostics.observation_interference import resources
    monkeypatch.setattr(resources, "TEMP_ROOT", tmp_path)
    monkeypatch.setenv("TMPDIR", "previous-directory")
    previous_tempdir = tempfile.tempdir
    with pytest.raises(RuntimeError, match="branch failed"):
        with resources.workspace_runtime() as directory:
            assert directory.parent == tmp_path
            assert tempfile.gettempdir() == str(directory)
            kwargs = resources.ray_options(dict(num_cpus=2))
            assert kwargs["address"] == "local" and kwargs["_temp_dir"] == str(tmp_path)
            assert kwargs["_plasma_directory"] == str(directory)
            with tempfile.NamedTemporaryFile() as f:
                assert str(directory) in f.name
            session = tmp_path / "session_unit_test"
            session.mkdir()
            (session / "log").write_text("local")
            resources.clean_ray_session(session)
            assert not session.exists()
            with pytest.raises(ValueError, match="unrelated"):
                resources.clean_ray_session(tmp_path.parent)
            raise RuntimeError("branch failed")
    assert not directory.exists()
    assert os.environ["TMPDIR"] == "previous-directory" and tempfile.tempdir == previous_tempdir
