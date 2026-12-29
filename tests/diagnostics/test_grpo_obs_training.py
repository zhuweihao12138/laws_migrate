"""Native loss/Adam invariance and bounded replay storage, entirely on CPU."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from diagnostics.grpo_obs_training.recording import WindowStore, behavior_metrics, episode_records, selected_episodes
from diagnostics.grpo_obs_training.run import parse_args, training_config, worker_classes
from diagnostics.grpo_obs_training.worker import ActorObserver, measure_components, scoring_state
from diagnostics.observation_interference.state import Snapshot
from tests.diagnostics.test_observation_interference import native_actor
from tests.trainer.ppo.test_mixed_env_training import cpu_training

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("observation", [False, True])
@pytest.mark.parametrize("sample", [False, True])
def test_observer_preserves_native_loss_adam_and_rng(native_actor, observation, sample):
    actor, model, optimizer, scheduler, data = native_actor
    actor.config.observation_prediction.enabled = observation
    actor.update_policy(copy.deepcopy(data))
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    expected_metrics = actor.update_policy(copy.deepcopy(data))
    expected = Snapshot(model, optimizer, scheduler, actor)
    snapshot.restore(model, optimizer, scheduler, actor)
    observer = ActorObserver(actor, model, optimizer, scheduler)
    actual_metrics = observer.run(copy.deepcopy(data), sample=sample)
    assert expected.check(model, optimizer, scheduler, actor)["restored"]
    for key, value in expected_metrics.items():
        assert actual_metrics[key] == value
    assert set(actual_metrics) - set(expected_metrics)
    assert all(key.startswith("obs_diag/") for key in set(actual_metrics) - set(expected_metrics))
    assert len(observer.detail["optimizer_steps"]) == 1
    if sample:
        assert actual_metrics["obs_diag/sampled_update_norm"][0] > 0
        assert ("obs_diag/obs_ce_grad_norm" in actual_metrics) == observation


def test_zero_grpo_is_not_a_zero_cosine(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    data.batch["advantages"].zero_()
    before = Snapshot(model, optimizer, scheduler, actor)
    metrics, _ = measure_components(actor, data, model, optimizer, scheduler)
    assert metrics["grpo_grad_norm"] == 0
    assert metrics["grpo_obs_cosine"] is None
    assert metrics["obs_to_grpo_norm_ratio"] is None
    assert metrics["gradient_pair_valid"] is False
    assert before.check(model, optimizer, scheduler, actor)["restored"]


def test_zero_obs_has_zero_ratio_but_undefined_cosine(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    data.batch["world_model_mask"].zero_()
    metrics, _ = measure_components(actor, data, model, optimizer, scheduler)
    assert metrics["grpo_grad_norm"] > 0
    assert metrics["obs_ce_grad_norm"] == 0
    assert metrics["obs_to_grpo_norm_ratio"] == 0
    assert metrics["grpo_obs_cosine"] is None


def test_worker_wraps_production_keyword_call_and_scheduler(native_actor, monkeypatch):
    from diagnostics.grpo_obs_training.worker import TrainingDiagnosticWorker
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from verl import DataProto
    actor, model, optimizer, scheduler, data = native_actor
    actor.update_policy(copy.deepcopy(data))
    state = Snapshot(model, optimizer, scheduler, actor)

    def parent_update(worker, data):
        # Production Worker uses a keyword argument here.
        result = worker.actor.update_policy(data=data)
        worker.actor_lr_scheduler.step()
        return DataProto(meta_info=dict(metrics=result))

    monkeypatch.setattr(ActorRolloutRefWorker, "update_actor", parent_update)
    worker = object.__new__(TrainingDiagnosticWorker)
    worker.actor, worker.actor_module_fsdp = actor, model
    worker.actor_optimizer, worker.actor_lr_scheduler = optimizer, scheduler
    original = actor.update_policy
    expected_metrics = parent_update(worker, copy.deepcopy(data)).meta_info["metrics"]
    expected_state = Snapshot(model, optimizer, scheduler, actor)
    state.restore(model, optimizer, scheduler, actor)
    data.meta_info["obs_diag_sample"] = True
    actual = worker.update_actor(copy.deepcopy(data)).meta_info["metrics"]
    assert expected_state.check(model, optimizer, scheduler, actor)["restored"]
    assert actor.update_policy == original
    assert len(worker._obs_diag_detail["optimizer_steps"]) == 1
    assert all(actual[key] == value for key, value in expected_metrics.items())


def test_scoring_restores_modes_buffers_rng_without_optimizer(native_actor):
    actor, model, optimizer, scheduler, data = native_actor
    model.register_buffer("counter", torch.tensor(2.))
    before = Snapshot(model, optimizer, scheduler, actor)
    with scoring_state(model):
        actor.compute_log_prob(copy.deepcopy(data_with_metadata(data)))
        torch.rand(5)
        model.counter.add_(1)
    assert before.check(model, optimizer, scheduler, actor)["restored"]


def data_with_metadata(data):
    result = copy.deepcopy(data)
    result.meta_info.update(micro_batch_size=2, use_dynamic_bsz=False)
    return result


def test_off_switch_selects_production_classes_and_default_is_200():
    args, spec = parse_args(["--dry-run"])
    config = training_config(args, spec, "grpo")
    assert config.trainer.total_training_steps == config.trainer.total_epochs == 200
    assert config.trainer.observation_diagnostics.enabled is False
    assert worker_classes(False)[1] is None
    assert worker_classes(False)[0].__name__ == "RayPPOTrainer"
    on, spec = parse_args(["--dry-run", "--diagnostics"])
    assert training_config(on, spec, "grpo_obs").trainer.observation_diagnostics.enabled
    assert worker_classes(True)[0].fit.__qualname__.startswith("TrainingDiagnosticTrainer")
    by_config, spec = parse_args(["--dry-run", "+trainer.observation_diagnostics.enabled=true"])
    assert training_config(by_config, spec, "grpo").trainer.observation_diagnostics.enabled
    spec["trainer"]["observation_diagnostics"]["reference_run"] = str(ROOT / "outputs/reference/grpo")
    assert training_config(on, spec, "grpo_obs").trainer.observation_diagnostics.reference_run == str(ROOT / "outputs/reference/grpo")


def test_disabled_entry_skips_analysis_and_uses_separate_temporary_caches(monkeypatch, tmp_path):
    import contextlib
    import os
    from diagnostics.grpo_obs_training import run, analysis
    from diagnostics.observation_interference import gpus
    paths = []
    monkeypatch.setattr(gpus, "selected_pair", lambda *_: contextlib.nullcontext())

    def execute(args, config, mode):
        assert not config.trainer.observation_diagnostics.enabled
        paths.append(Path(os.environ["TMPDIR"]))
    monkeypatch.setattr(run, "execute_mode", execute)
    monkeypatch.setattr(analysis, "analyze", lambda *_: pytest.fail("Disabled diagnostics must not analyze/save results"))
    assert run.main(["--output-dir", str(tmp_path / "off")]) == 0
    assert len(set(paths)) == 2
    assert not any(path.exists() for path in paths)
    assert not (tmp_path / "off").exists()


def fake_batch():
    from verl import DataProto
    return DataProto.from_dict({"x": torch.ones(2, 2)}, non_tensors={"id": np.array(["a", "b"], dtype=object)})


def cache_steps(store, start, end):
    for step in range(start, end + 1):
        store.cache_batch(step, fake_batch(), {"step": step})


def checkpoint(store, step):
    path = store.checkpoints / f"global_step_{step}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "model").write_text(str(step))
    store.checkpoint_saved(step)


def test_window_is_bounded_pins_both_endpoints_and_survives_rotation(tmp_path):
    reference = {str(s): dict(alfworld=.8, webshop=.8) for s in (2, 4, 6)}
    store = WindowStore(tmp_path / "diagnostic", tmp_path / "checkpoints", reference, width=2)
    (store.root / "initial").mkdir(parents=True)
    (store.root / "initial/model.json").write_text("{}")
    cache_steps(store, 1, 2)
    store.evaluation(2, dict(alfworld=.5, webshop=.8))
    checkpoint(store, 2)
    assert store.state["candidate"]["start"] == 0
    cache_steps(store, 3, 4)
    store.evaluation(4, dict(alfworld=.5, webshop=.8))
    assert store.state["confirmed"]
    assert len(list((store.root / "rolling").iterdir())) == 2
    assert (store.root / "window/step_000001/batch.pkl").exists()
    (store.checkpoints / "global_step_2/model").unlink()
    assert (store.root / "window/checkpoints/global_step_2/model").read_text() == "2"
    store.finish()
    resumed = WindowStore(store.root, store.checkpoints, reference, width=2)
    assert resumed.state == store.state


def test_false_candidate_releases_window_and_end_candidate_is_kept(tmp_path):
    reference = {str(s): dict(alfworld=.8, webshop=.8) for s in (2, 4, 6)}
    store = WindowStore(tmp_path / "d", tmp_path / "c", reference, width=2)
    (store.root / "initial").mkdir(parents=True)
    (store.root / "initial/model.json").write_text("{}")
    cache_steps(store, 1, 2)
    store.evaluation(2, dict(alfworld=.5, webshop=.8))
    checkpoint(store, 2)
    cache_steps(store, 3, 4)
    store.evaluation(4, dict(alfworld=.8, webshop=.8))
    checkpoint(store, 4)
    assert not (store.root / "window").exists()
    cache_steps(store, 5, 6)
    store.evaluation(6, dict(alfworld=.8, webshop=.5))
    checkpoint(store, 6)
    store.finish()
    assert not store.state["confirmed"]
    assert (store.root / "window/manifest.json").exists()
    assert (store.root / "window/checkpoints/global_step_4/model").exists()


def test_resume_removes_only_future_records(tmp_path):
    from diagnostics.grpo_obs_training.recording import Recorder
    recorder = Recorder(tmp_path / "d")
    for step in (1, 2, 3):
        recorder.write("updates", step, {"step": step})
    recorder.rewind(2)
    assert (recorder.root / "updates/step_000002.json").exists()
    assert not (recorder.root / "updates/step_000003.json").exists()


def test_episode_statistics_ignore_alignment_copies():
    batch = SimpleNamespace(non_tensor_batch={
        "traj_uid": np.array(["a", "a", "a", "b"], dtype=object), "step_idx": np.array([0, 1, 1, 0]),
        "diagnostic_task_id": np.array(["goal"] * 4),
        "diagnostic_success": np.array([False, False, False, True]),
        "episode_lengths": np.array([2, 2, 2, 1]), "episode_rewards": np.array([0, 0, 0, 10]),
        "diagnostic_reply": np.array(["<action>look</action>"] * 4),
        "diagnostic_action": np.array(["look"] * 4),
        "diagnostic_observation": np.array(["same"] * 4), "diagnostic_next_observation": np.array(["same"] * 4),
    })
    episodes = episode_records(batch, 2)
    metrics = behavior_metrics(episodes)
    assert len(episodes) == 2 and len(episodes[0]["rows"]) == 2
    assert metrics["max_steps_ratio"] == .5
    assert metrics["stalled_transition_ratio"] == pytest.approx(1/3)
    assert metrics["action_parse_failure_ratio"] == 0
    assert len(selected_episodes(episodes)) == 2


def test_replay_uses_each_ranks_native_first_rows_and_rejects_drift():
    from verl import DataProto
    from diagnostics.grpo_obs_training.replay import first_native_batch, verify_scores
    batch = DataProto.from_dict({"row": torch.arange(32).view(-1, 1)},
        meta_info=dict(task_runtime=dict(actor_ppo_mini_batch_size=8)))
    selected = first_native_batch(batch)
    assert selected.batch["row"].flatten().tolist() == [0, 1, 2, 3, 16, 17, 18, 19]
    expected = {t: dict(action_nll=1.) for t in ("alfworld", "webshop")}
    assert max(verify_scores({t: 1. for t in expected}, expected, 1e-6).values()) == 0
    with pytest.raises(RuntimeError, match="differs from original"):
        verify_scores({t: 2. for t in expected}, expected, 1e-6)


def test_actual_fit_observer_keeps_existing_metrics_and_alternation(cpu_training, tmp_path):
    from verl import DataProto
    from diagnostics.grpo_obs_training.recording import Recorder
    from diagnostics.grpo_obs_training.trainer import TrainingDiagnosticTrainer, ActorGroupAdapter, CollectorAdapter
    from tests.trainer.ppo.test_mixed_env_training import _trainer, _ActorWorker

    class Worker(_ActorWorker):
        world_size = 2

        def training_probe_score(self, data):
            return DataProto.from_dict(dict(nll_sum=torch.full((2,), 1. + self.updates / 10),
                                             action_tokens=torch.ones(2)))

        def training_diagnostic_state(self, command, **kwargs):
            return [{}, {}]

    class Collector:
        def __init__(self, original):
            self.original, self.config = original, original.config

        def multi_turn_loop(self, gen_batch, group, envs, is_train=True):
            batch = self.original.multi_turn_loop(gen_batch, group, envs, is_train=is_train)
            envs.step(len(batch))
            batch.non_tensor_batch.update({
                "diagnostic_task_id": np.array([f"{is_train}-{i}" for i in range(len(batch))], dtype=object),
                "diagnostic_reply": np.array(["<action>look</action>"] * len(batch), dtype=object),
                "diagnostic_action": np.array(["look"] * len(batch), dtype=object),
                "diagnostic_observation": np.array(["old"] * len(batch), dtype=object),
                "diagnostic_next_observation": np.array(["new"] * len(batch), dtype=object),
                "diagnostic_success": (batch.non_tensor_batch["episode_rewards"] > 0),
            })
            return batch

    baseline = _trainer(tmp_path / "baseline")
    baseline.config.trainer.val_seeds = [0]
    baseline.fit()
    expected_logs = copy.deepcopy(cpu_training)
    cpu_training.clear()
    trainer = _trainer(tmp_path / "diagnostic")
    trainer.__class__ = TrainingDiagnosticTrainer
    trainer.config.trainer.val_seeds = [0]
    OmegaConf.update(trainer.config, "trainer.observation_diagnostics", dict(gradient_interval=10), force_add=True)
    trainer.diagnostic_root = tmp_path / "diagnostic/observation_diagnostics"
    trainer.shared = tmp_path / "shared"
    trainer.record = Recorder(trainer.diagnostic_root)
    trainer.window = WindowStore(trainer.diagnostic_root, tmp_path / "diagnostic")
    trainer.probes = {t: fake_batch() for t in ("alfworld", "webshop")}
    trainer.probe_manifest = {t: dict(task_ids=[]) for t in trainer.probes}
    trainer._behavior, trainer._evaluation_episodes = {}, {}
    group = Worker()
    trainer.actor_rollout_wg = ActorGroupAdapter(group, trainer)
    for task in trainer.task_contexts.values():
        for env in (task.envs.env, task.val_envs.env):
            env.step = lambda count: ({}, np.zeros(count), np.ones(count, dtype=bool), [])
        task.collector = CollectorAdapter(Collector(task.collector), trainer, task.name)
    trainer.fit()
    assert group.requests == baseline.actor_rollout_wg.requests
    assert group.saved == [2, 4]
    assert [task.completed_updates for task in trainer.task_contexts.values()] == [2, 2]
    assert len(cpu_training) == len(expected_logs) == 4
    for (step, actual), (_, expected) in zip(cpu_training, expected_logs):
        for key, value in expected.items():
            assert actual[key] == value
        task = "alfworld" if step % 2 else "webshop"
        added = set(actual) - set(expected)
        assert added and all(key.startswith(f"train/{task}/obs_diag/") for key in added)
    assert len(list((trainer.diagnostic_root / "probe_scores").glob("*.json"))) == 4


def test_window_resume_keeps_pending_candidate_and_discards_future(tmp_path):
    reference = {"2": dict(alfworld=.8, webshop=.8)}
    store = WindowStore(tmp_path / "d", tmp_path / "c", reference, width=2)
    (store.root / "initial").mkdir(parents=True)
    cache_steps(store, 1, 2)
    store.evaluation(2, dict(alfworld=.5, webshop=.8))
    checkpoint(store, 2)
    state = copy.deepcopy(store.state)
    cache_steps(store, 3, 3)
    store.restore(2, state)
    assert (store.root / "window/step_000001/batch.pkl").exists()
    assert not (store.root / "rolling/step_000003").exists()


def test_crash_after_rejected_candidate_resumes_previous_checkpoint_window(tmp_path):
    reference = {str(s): dict(alfworld=.8, webshop=.8) for s in (2, 4)}
    store = WindowStore(tmp_path / "d", tmp_path / "c", reference, width=2)
    (store.root / "initial").mkdir(parents=True)
    cache_steps(store, 1, 2)
    store.evaluation(2, dict(alfworld=.5, webshop=.8))
    checkpoint(store, 2)
    checkpoint_state = copy.deepcopy(store.state)
    cache_steps(store, 3, 4)
    store.evaluation(4, dict(alfworld=.8, webshop=.8))
    assert (store.root / "window_previous").exists()
    assert not (store.root / "window").exists()
    store.restore(2, checkpoint_state)
    assert (store.root / "window/step_000001/batch.pkl").exists()
    assert not (store.root / "window_previous").exists()
    assert store.state == checkpoint_state


def test_saved_window_replays_real_adam_and_runs_four_branches(native_actor, tmp_path, monkeypatch):
    from verl import DataProto
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from diagnostics.grpo_obs_training.replay import ReplayRunner, replay_worker_class, score_probes
    from diagnostics.grpo_obs_training.worker import training_fingerprint
    from diagnostics.observation_interference.batches import save_batch
    from diagnostics.observation_interference.state import rng_state
    from diagnostics.observation_interference.storage import atomic_json
    from verl.trainer import main_ppo
    actor, model, optimizer, scheduler, data = native_actor
    actor.update_policy(copy.deepcopy(data))
    OmegaConf.update(actor.config, "strategy", "fsdp", force_add=True)
    OmegaConf.update(actor.config, "fsdp_config", dict(fsdp_size=-1), force_add=True)
    initial = Snapshot(model, optimizer, scheduler, actor)
    cls = replay_worker_class()
    worker = object.__new__(cls)
    worker.actor, worker.actor_module_fsdp = actor, model
    worker.actor_optimizer, worker.actor_lr_scheduler = optimizer, scheduler
    worker._world_size, worker._rank = 1, 0
    worker.ulysses_sequence_parallel_size = 1
    worker._is_offload_param = worker._is_offload_optimizer = worker._is_lora = False
    worker.config = OmegaConf.create(dict(actor=actor.config))

    class Sharding:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def preprocess_data(self, data):
            return data

        def postprocess_data(self, data):
            return data

    worker.ulysses_sharding_manager = Sharding()

    def native_update(self, data):
        values = self.actor.update_policy(data=data)
        self.actor_lr_scheduler.step()
        return DataProto(meta_info=dict(metrics=values))

    monkeypatch.setattr(ActorRolloutRefWorker, "update_actor", native_update)

    class Group:
        world_size = 1

        def __getattr__(self, name):
            function = getattr(worker, name)
            if name in ("training_diagnostic_state", "diagnostic_control", "replay_control"):
                return lambda *args, **kwargs: [function(*args, **kwargs)]
            return function

    group = Group()
    run = tmp_path / "pair/grpo_obs"
    shared = run.parent / "shared"
    diagnostic = run / "observation_diagnostics"
    initial_dir = diagnostic / "initial"
    worker.training_diagnostic_state("save_initial", directory=str(initial_dir))
    probe = copy.deepcopy(data)
    probe.batch["diagnostic_action_mask"] = (1 - probe.batch["wm_obs_mask_resp"]) * probe.batch["attention_mask"][:, -7:]
    probe.meta_info["probe_micro_batch_size"] = 2
    for task in ("alfworld", "webshop"):
        save_batch(shared / "probes" / f"{task}.pkl", copy.deepcopy(probe))
    store = WindowStore(diagnostic, run / "checkpoints", {"2": dict(alfworld=.8, webshop=.8)}, width=2)
    data.meta_info["task_runtime"]["actor_ppo_mini_batch_size"] = 4
    data.meta_info["actor_ppo_mini_batch_size_per_rank"] = 4
    for step in (1, 2):
        before = score_probes(group, shared)
        store.cache_batch(step, data, dict(rng=rng_state(), world_size=1))
        torch.save(worker._random_state(), diagnostic / "rolling" / f"step_{step:06d}" / "rank_0.pt")
        group.update_actor(copy.deepcopy(data))
        after = score_probes(group, shared)
        atomic_json(diagnostic / "probe_scores" / f"step_{step:06d}.json",
            dict(before={t: dict(action_nll=v) for t, v in before.items()},
                 after={t: dict(action_nll=v) for t, v in after.items()}))
    endpoint = run / "checkpoints/global_step_2"
    atomic_json(endpoint / "observation_diagnostics_fingerprints.json",
                [training_fingerprint(model, optimizer, scheduler)])
    store.evaluation(2, dict(alfworld=.1, webshop=.1))
    store.checkpoint_saved(2)
    initial.restore(model, optimizer, scheduler, actor)
    monkeypatch.setattr(main_ppo, "build_trainer", lambda *args, **kwargs:
                        SimpleNamespace(init_workers=lambda: None, actor_rollout_wg=group))
    config = OmegaConf.create(dict(actor_rollout_ref=dict(rollout=dict(n=1))))
    destination = ReplayRunner().run(config, str(run), str(diagnostic / "window"), 2, 1e-6)
    result = json.loads(Path(destination).read_text())
    assert len(result["replay_verification"]) == 2
    assert len(result["branches"]) == 4
    assert all(row["valid"] for branch in ("without_obs", "with_obs")
               for row in result["branches"][branch + "_equal_length"]["movement"])
