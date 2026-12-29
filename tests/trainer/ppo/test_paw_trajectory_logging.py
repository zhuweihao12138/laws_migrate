import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from agent_system.multi_turn_rollout.paw_obs_segments import SEG_TEXT_SEP
from verl.trainer.ppo.paw_trajectory_logging import (
    finalize_trajectory_samples,
    prepare_trajectory_samples,
    sample_trajectories,
    trajectory_log_due,
    write_json_atomic,
)
from verl.trainer.ppo.paw_use_weight import compute_paw_use_token_q


def _batch():
    # Mixed row order plus one duplicated padding row; A is successful, B is not.
    nt = {
        "traj_uid": ["A", "B", "A", "A", "A"], "step_idx": [1, 0, 0, 2, 0],
        "episode_lengths": [3, 1, 3, 3, 3], "episode_rewards": [10, 0, 10, 10, 10],
        "paw_log_success": [True, False, True, True, True],
        "paw_log_instruction": ["put apple 1 on table 1"] * 5,
        "paw_log_observation": ["o1", "b0", "o0", "o2", "o0"],
        "paw_log_next_observation": ["o2", "b1", "o1", "o3", "o1"],
        "paw_log_response": ["response"] * 5,
        "paw_log_done": [False, False, False, True, False],
        "paw_log_termination_reason": [None, "max_steps", None, "environment_done", None],
        "paw_action_text": ["take apple 1", "look", "go to table 1", "put apple 1", "go to table 1"],
        "wm_selector_score": [0.1, float("nan"), 0.5, 0.4, 0.5],
        "wm_selector_kept": [False, True, True, True, True],
    }
    return SimpleNamespace(
        non_tensor_batch={k: np.array(v, dtype=object) for k, v in nt.items()},
        batch={"world_model_mask": torch.tensor([[0, 0], [0, 1], [1, 1], [0, 0], [1, 1]]),
               "wm_ep_group_mean": torch.tensor([5, 0, 5, 10, 5])},
    )


def test_cadence_is_per_task_and_disabled_by_default():
    assert not trajectory_log_due({}, 10)
    config = {"enabled": True}
    assert [i for i in range(1, 22) if trajectory_log_due(config, i)] == [1, 10, 20]
    assert not trajectory_log_due({**config, "num_trajectories": 0}, 1)
    assert not trajectory_log_due({**config, "every_n_task_updates": 0, "log_first_update": False}, 1)
    assert not trajectory_log_due({**config, "log_first_update": False}, 1)


def test_whole_trajectory_sampling_preserves_unselected_wm_steps_and_global_rng():
    batch = _batch()
    before = copy.deepcopy(np.random.get_state())
    config = {"num_trajectories": 4, "num_random": 0, "seed": 9}
    chosen, size = sample_trajectories(batch.non_tensor_batch, config, "webshop", 10)
    assert size == 2
    assert [(item["uid"], item["rows"], item["category"]) for item in chosen] == [
        ("A", [2, 0, 3], "success"), ("B", [1], "unsuccessful")
    ]
    assert repr(np.random.get_state()) == repr(before)
    assert chosen == sample_trajectories(batch.non_tensor_batch, config, "webshop", 10)[0]


def test_sampling_limit_fill_and_anomaly():
    batch = _batch()
    config = {"num_trajectories": 1, "num_random": 0}
    chosen, _ = sample_trajectories(batch.non_tensor_batch, config, "webshop", 1)
    assert len(chosen) == 1 and chosen[0]["uid"] == "A"
    batch.non_tensor_batch["paw_tgt_align_fail"] = np.array([False, True, False, False, False])
    chosen, _ = sample_trajectories(batch.non_tensor_batch, {**config, "extra_anomaly_trajectories": 1}, "webshop", 1)
    assert [item["uid"] for item in chosen] == ["A", "B"]
    assert chosen[1]["category"] == "anomaly"


@pytest.mark.parametrize("mode", ["attention", "reverse", "shuffle", "uniform"])
@pytest.mark.parametrize("form", ["gce", "mult"])
def test_diagnostics_match_actual_values_and_do_not_advance_algorithm_rng(mode, form):
    targets = torch.tensor([[1, 2, 3], [0, 0, 0], [0, 0, 0]], dtype=torch.int16)
    mass = torch.tensor([[0., 0., 0., 0., 0., 0.], [.1, .6, .2, 0., 0., 0.], [0., 0., 0., .3, 0., 0.]])
    counts = torch.ones_like(mass)
    counts[1, 1] = 2
    kwargs = dict(
        wm_tgt_seg_resp=targets, wm_use_mass=mass,
        traj_uid=np.array(["A"] * 3), step_idx=np.array([0, 1, 2]),
        num_segments=3, beta=.5, gamma=.5, q_min=.3, weight_mode=mode, loss_form=form,
        seg_texts=np.array([SEG_TEXT_SEP.join(["table 1", "apple 1", "bowl 1"]), "", ""]),
        action_texts=np.array(["look", "take apple 1", "go to table 1"]),
        mass_norm="token", seg_token_counts=counts,
    )
    rng_off = np.random.default_rng(5)
    off = compute_paw_use_token_q(**kwargs, rng=rng_off)
    diagnostics = {}
    rng_on = np.random.default_rng(5)
    on = compute_paw_use_token_q(**kwargs, rng=rng_on, diagnostic_rows={0, 2}, diagnostics=diagnostics, num_examples=4)
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
    assert rng_on.bit_generator.state == rng_off.bit_generator.state
    segments = diagnostics[0]["segments"]
    assert segments[1]["mass_t1"] == pytest.approx(.6)
    assert segments[1]["use_t1"] == pytest.approx(.3)
    assert segments[1]["is_key"]
    assert diagnostics[2]["segments"] == []
    for index, entry in enumerate(segments):
        assert "w_raw" not in entry and "use_combined" not in entry
        if form == "gce":
            assert entry["q"] == on[0][0, index].item()
        else:
            assert "q" not in entry


@pytest.mark.parametrize("steps,min_segments", [([0, 3, 4], 1), ([0, 1, 2], 4)])
def test_neutral_diagnostics(steps, min_segments):
    diagnostics = {}
    q, *_ = compute_paw_use_token_q(
        torch.tensor([[1, 2], [0, 0], [0, 0]]), torch.ones(3, 4),
        np.array(["A"] * 3), np.array(steps), 2, 1., .5, .3,
        seg_texts=np.array([SEG_TEXT_SEP.join(["a", "b"]), "", ""]),
        diagnostic_rows={0}, diagnostics=diagnostics, min_segments=min_segments,
    )
    assert diagnostics[0]["status"] == "neutral"
    assert torch.equal(q, torch.ones_like(q))
    assert all(s["rank_attention"] is None and s["q"] == 1. for s in diagnostics[0]["segments"])


def test_pretty_json_final_masks_missing_values_and_atomic_failure(tmp_path):
    batch = _batch()
    document = prepare_trajectory_samples(batch, {"num_random": 0}, "webshop", 20, 10)
    document = finalize_trajectory_samples(document, batch, {}, 10., 1.)
    path = tmp_path / "samples_session_g000020.json"
    write_json_atomic(path, document)
    text = path.read_text()
    parsed = json.loads(text, parse_constant=lambda s: pytest.fail(s))
    a, b = parsed["trajectories"]
    assert a["complete"] and a["length"] == 3 and a["episode_reward"] == 10
    assert [s["step_idx"] for s in a["steps"]] == [0, 1, 2]
    assert [s["wm"]["training"]["mask_token_count"] for s in a["steps"]] == [2, 0, 0]
    assert a["steps"][0]["wm"]["training"]["reward_adaptive_coefficient"] == .5
    assert a["steps"][-1]["wm"]["training"]["reward_adaptive_coefficient"] == 0.
    assert b["steps"][0]["wm"]["selection"]["selector_score"] is None
    for key in ("traj_uid", "task_update_step", "training_reward", "env_reward", "exclusion_reasons",
                "loss_form", "weight_mode", "mass_norm", "beta", "w_raw", "use_combined"):
        assert f'"{key}"' not in text
    assert '\n  "schema_version"' in text
    with pytest.raises(TypeError):
        write_json_atomic(path, {"bad": object()})
    assert path.read_text() == text
    assert list(tmp_path.iterdir()) == [path]


def test_base_config_is_off_and_launchers_opt_in():
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer")
        assert not config.actor_rollout_ref.actor.paw.use_weight.trajectory_logging.enabled
    for pattern in ("examples/grpo_trainer/*.sh", "examples/gigpo_trainer/*/*.sh"):
        for path in root.glob(pattern):
            source = path.read_text(errors="replace")
            if "trajectory_logging.enabled=" in source:
                assert "paw_use_weight" in path.name
            if "paw.use_weight.method=v3" in source:
                # V3 logs token-use metrics and does not use the legacy segment logger.
                assert 'trajectory_logging.enabled="${PAW_TRAJ_LOG_ENABLED:-True}"' not in source
                continue
            if "paw_use_weight" in path.name and "actor_rollout_ref.actor.paw.use_weight.enabled=" in source:
                assert 'trajectory_logging.enabled="${PAW_TRAJ_LOG_ENABLED:-True}"' in source


@pytest.mark.parametrize("capture,is_train", [(True, True), (False, True), (True, False)])
def test_collector_retains_terminal_observations_and_original_response(monkeypatch, capture, is_train):
    from verl import DataProto
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

    class Tokenizer:
        pad_token_id = 0

        def batch_decode(self, responses, **kwargs):
            return ["<think>inspect</think><action>look</action>"] * responses.size(0)

        def decode(self, ids, **kwargs):
            return "prompt"

    class Envs:
        tasks = ["goal A", "goal B"]
        count = 0

        def reset(self, kwargs=None):
            return {"text": ["o0", "o0"], "anchor": ["o0", "o0"], "image": None}, [{}, {}]

        def step(self, actions):
            self.count += 1
            actions[:] = ["mutated by projection"] * 2
            obs = [f"o{self.count}"] * 2
            return {"text": obs, "anchor": obs, "image": None}, np.array([10., 0.]), np.array([True, False]), [{}, {}]

        def success_evaluator(self, **kwargs):
            return {"success_rate": np.array([True, False])}

    class Actor:
        world_size = 1

        def generate_sequences(self, batch):
            ids = batch.batch["input_ids"]
            inputs = torch.cat([ids, torch.tensor([[3, 4]] * len(batch))], dim=1)
            return DataProto.from_single_dict({
                "prompts": ids, "input_ids": inputs, "responses": inputs[:, -2:],
                "attention_mask": torch.ones_like(inputs),
                "position_ids": torch.arange(inputs.size(1)).expand(len(batch), -1),
            })

    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(actor={"paw": {"enabled": True, "use_weight": {"enabled": True}}}),
        env=SimpleNamespace(max_steps=2, rollout=SimpleNamespace(n=2)),
        algorithm=SimpleNamespace(filter_groups=SimpleNamespace(enable=False)),
    )
    collector = TrajectoryCollector(config, Tokenizer())

    def preprocess(**kwargs):
        return DataProto.from_single_dict({
            "input_ids": torch.ones(2, 2, dtype=torch.long),
            "attention_mask": torch.ones(2, 2, dtype=torch.long),
            "position_ids": torch.arange(2).expand(2, -1),
            "raw_prompt_ids": np.array(["raw", "raw"], dtype=object),
        })

    def append(batch, next_obs, **kwargs):
        # Simulate the later WM append; logged policy_response must be unchanged.
        batch.batch["responses"] = torch.full((2, 3), 99)
        return batch

    monkeypatch.setattr(collector, "preprocess_batch", preprocess)
    monkeypatch.setattr(collector, "_add_use_source_seg_ids", lambda *args: None)
    monkeypatch.setattr(collector, "_compute_wm_append_keep_mask", lambda *args, **kwargs: torch.ones(2, dtype=torch.bool))
    monkeypatch.setattr(collector, "_append_observation_prediction", append)
    gen = DataProto.from_single_dict({"input_ids": torch.ones(1 if is_train else 2, 2)})
    if capture:
        gen.meta_info["paw_trajectory_capture"] = {"include_prompt": True, "include_token_ids": True}
    result = collector.multi_turn_loop(gen, Actor(), Envs(), is_train=is_train)
    nt = result.non_tensor_batch
    if not capture or not is_train:
        assert not any(key.startswith("paw_log_") for key in nt)
        return
    assert nt["step_idx"].tolist() == [0, 0, 1]
    assert nt["paw_log_success"].tolist() == [True, False, False]
    assert nt["paw_log_next_observation"].tolist() == ["o1", "o1", "o2"]
    assert nt["paw_log_termination_reason"].tolist() == ["environment_done", None, "max_steps"]
    assert nt["paw_log_done"].tolist() == [True, False, False]
    assert all(response == "<think>inspect</think><action>look</action>" for response in nt["paw_log_response"])
    assert all(np.array_equal(ids, [3, 4]) for ids in nt["paw_log_output_ids"])
    assert nt["paw_log_instruction"].tolist() == ["goal A", "goal B", "goal B"]


def test_mixed_resume_signature_ignores_new_logging_options():
    from omegaconf import OmegaConf
    from verl.trainer.ppo.mixed_env import mixed_config_signature, resolve_task_configs

    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_alfworld_webshop_mixed")
    tasks = {name: SimpleNamespace(config=cfg, request_parameters={})
             for name, cfg in resolve_task_configs(config).items()}
    original = mixed_config_signature(tasks)
    for task in tasks.values():
        logging = task.config.actor_rollout_ref.actor.paw.use_weight.trajectory_logging
        logging.enabled = True
        logging.num_trajectories = 20
    assert mixed_config_signature(tasks) == original
    for task in tasks.values():
        OmegaConf.set_struct(task.config, False)
        del task.config.actor_rollout_ref.actor.paw.use_weight.trajectory_logging
    assert mixed_config_signature(tasks) == original


def _trainer(tmp_path):
    from omegaconf import OmegaConf
    from agent_system.multi_turn_rollout.paw_obs_segments import get_obs_profile
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({
        "env": {"env_name": "alfworld/AlfredTWEnv"},
        "trainer": {"default_local_dir": str(tmp_path), "experiment_name": "test-run"},
        "actor_rollout_ref": {"actor": {"paw": {"loss_coefficient": 1.}}},
    })
    trainer._paw_use_config = {
        "loss_form": "gce", "mass_norm": "token", "min_segments": 1, "max_segments": 3,
        "log_examples_n": 0, "trajectory_logging": {"enabled": True, "num_random": 0},
    }
    trainer._current_task = None
    trainer._paw_trajectory_pending = None
    trainer._wm_ep_rmax = 10.
    trainer._paw_use_rng = np.random.default_rng(5)
    trainer._paw_obs_profile = get_obs_profile("alfworld/AlfredTWEnv")
    trainer.global_steps = 10
    trainer.total_training_steps = 100
    return trainer


def test_controller_mapping_to_final_file_and_write_failure(tmp_path, monkeypatch):
    from verl.trainer.ppo import ray_trainer

    trainer = _trainer(tmp_path)
    batch = _batch()
    batch.batch["wm_tgt_seg_resp"] = torch.zeros(5, 3, dtype=torch.int16)
    batch.batch["wm_tgt_seg_resp"][2] = torch.tensor([1, 2, 3])
    batch.batch["wm_use_seg_ids"] = torch.tensor([[1, 2, 3], [0, 0, 0], [0, 0, 0], [4, 5, 6], [0, 0, 0]])
    batch.batch["wm_use_mass"] = torch.zeros(5, 6)
    batch.batch["wm_use_mass"][0, :3] = torch.tensor([.1, .5, .2])
    batch.non_tensor_batch["paw_seg_texts"] = np.array(["", "", SEG_TEXT_SEP.join(["table 1", "apple 1", "bowl 1"]), "", ""])
    metrics = {}
    trainer._apply_paw_use_weight(batch, metrics)
    assert not any(key.startswith("paw_log_") for key in batch.non_tensor_batch)
    trainer._flush_paw_trajectory_samples(batch, metrics)
    files = list(tmp_path.glob("alfworld/paw_trajectory_samples/samples_*.json"))
    assert len(files) == 1 and "_u" not in files[0].name
    document = json.loads(files[0].read_text())
    segment = document["trajectories"][0]["steps"][0]["paw_use"]["segments"][1]
    assert segment["mass_t1"] == pytest.approx(.5)
    assert segment["q"] == batch.batch["wm_q_resp"][2, 1].item()
    assert segment["is_key"]
    assert metrics["paw_trajectory/write_failures"] == 0
    assert len(list(files[0].parent.glob("manifest_*.json"))) == 1
    # A resumed process gets its own session even when writing to the original directory.
    resumed = _trainer(tmp_path)
    pending = prepare_trajectory_samples(_batch(), {"num_random": 0}, "alfworld", 10, 10)
    resumed._paw_trajectory_pending = (copy.deepcopy(pending), {})
    resumed._flush_paw_trajectory_samples(_batch(), {})
    assert len(list(files[0].parent.glob("samples_*.json"))) == 2

    def fail(*args):
        raise OSError("disk unavailable")

    trainer._paw_trajectory_pending = (pending, {})
    monkeypatch.setattr(ray_trainer, "write_json_atomic", fail)
    trainer._flush_paw_trajectory_samples(_batch(), metrics)
    assert metrics["paw_trajectory/write_failures"] == 1
    assert trainer._paw_trajectory_pending is None
