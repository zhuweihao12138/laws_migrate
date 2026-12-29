"""Mixed launchers must preserve mode and task parameters without starting services."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest


ROOT = Path(__file__).resolve().parents[3]
MODES = {
    "grpo": (False, False, False),
    "grpo_obs": (True, False, False),
    "paw": (True, True, False),
    "paw_use_weight_v1": (True, True, True),
    "paw_use_weight_v3": (True, True, True),
}
LAUNCHERS = {mode: f"run_alfworld_webshop_{mode}_qwen2.5_1.5b.sh" for mode in MODES}
LAUNCHERS["paw_use_weight_v1_resume"] = "run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b_resume.sh"
JOINT_LAUNCHERS = {
    "paw_joint": "run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh",
    "paw_joint_resume": "run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh",
}
V3_JOINT_LAUNCHERS = {
    "paw_use_weight_v3_joint": "run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b.sh",
    "paw_use_weight_v3_joint_resume": "run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_resume.sh",
}
ALL_JOINT_LAUNCHERS = {**JOINT_LAUNCHERS, **V3_JOINT_LAUNCHERS}
V3_COEFFICIENT_LAUNCHERS = {
    "paw_use_weight_v3": LAUNCHERS["paw_use_weight_v3"],
    **V3_JOINT_LAUNCHERS,
    "paw_use_weight_v3_resume": "run_alfworld_webshop_paw_use_weight_v3_qwen2.5_1.5b_resume.sh",
    "paw_use_weight_v3_joint_5880": "run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_5880.sh",
    "paw_use_weight_v3_joint_5880_resume": "run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_5880_resume.sh",
}
EPOCHS = {mode: (400 if mode in {"paw_use_weight_v1", "paw_use_weight_v3"} else 320) for mode in MODES}


@pytest.mark.parametrize("mode", MODES)
def test_trajectory_logging_is_only_enabled_for_use_weight(launcher, mode):
    result, calls, _ = launcher(mode, overrides={
        "PAW_TRAJ_LOG_ENABLED": "True", "PAW_TRAJ_LOG_FREQ": "7", "PAW_TRAJ_LOG_N": "2",
    })
    assert result.returncode == 0, result.stderr
    logging = _config(calls[-1]).actor_rollout_ref.actor.paw.use_weight.trajectory_logging
    assert logging.enabled == (mode == "paw_use_weight_v1")
    if logging.enabled:
        assert logging.every_n_task_updates == 7 and logging.num_trajectories == 2


def test_trajectory_logging_environment_and_hydra_override(launcher):
    result, calls, _ = launcher("paw_use_weight_v1", overrides={"PAW_TRAJ_LOG_ENABLED": "False"})
    assert result.returncode == 0, result.stderr
    assert not _config(calls[-1]).actor_rollout_ref.actor.paw.use_weight.trajectory_logging.enabled
    result, calls, _ = launcher("paw_use_weight_v1", args=(
        "actor_rollout_ref.actor.paw.use_weight.trajectory_logging.enabled=True",
        "actor_rollout_ref.actor.paw.use_weight.trajectory_logging.num_trajectories=3",
    ), overrides={"PAW_TRAJ_LOG_ENABLED": "False"})
    assert result.returncode == 0, result.stderr
    logging = _config(calls[-1]).actor_rollout_ref.actor.paw.use_weight.trajectory_logging
    assert logging.enabled and logging.num_trajectories == 3


@pytest.mark.parametrize("mode", ["paw", "paw_use_weight_v1", "paw_use_weight_v1_resume"])
@pytest.mark.parametrize("setting", ["default", "environment", "hydra"])
def test_selector_valid_only_defaults_and_overrides(launcher, tmp_path, mode, setting):
    from verl.trainer.ppo.mixed_env import resolve_task_configs

    overrides = {}
    if mode.endswith("_resume"):
        checkpoint = tmp_path / "original" / "global_step_20"
        (checkpoint / "actor").mkdir(parents=True)
        (checkpoint / "data.pt").touch()
        (checkpoint / "mixed_state.pt").touch()
        overrides["RESUME_CKPT"] = str(checkpoint)
    if setting != "default":
        overrides["PAW_SELECTOR_VALID_ONLY"] = "True"
    args = ("actor_rollout_ref.actor.paw.selector_valid_only=False",) if setting == "hydra" else ()
    result, calls, _ = launcher(mode, args=args, overrides=overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    config = _config(calls[-1])
    expected = setting == "environment"
    assert config.actor_rollout_ref.actor.paw.selector_valid_only == expected
    assert all(task.actor_rollout_ref.actor.paw.selector_valid_only == expected
               for task in resolve_task_configs(config).values())


@pytest.fixture
def launcher(tmp_path):
    scripts_dir = tmp_path / "examples/grpo_trainer"
    scripts_dir.mkdir(parents=True)
    launchers = {**LAUNCHERS, **ALL_JOINT_LAUNCHERS, **V3_COEFFICIENT_LAUNCHERS}
    launchers["obs_scope"] = "run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh"
    launchers["search_joint"] = "run_alfworld_search_grpo_joint_qwen2.5_1.5b.sh"
    launchers["search_joint_obs"] = "run_alfworld_search_grpo_joint_obs_qwen2.5_1.5b.sh"
    launchers["search_joint_v4"] = "run_alfworld_search_paw_use_weight_v4_joint_qwen2.5_1.5b.sh"
    # Each entrypoint, including the dedicated resume script, must work independently.
    shutil.copy(ROOT / "examples/resume_experiment_name.sh", scripts_dir.parent)
    script_paths = {}
    for filename in set(launchers.values()):
        (path,) = (ROOT / "examples/grpo_trainer").glob(f"*/{filename}")
        copied = scripts_dir / path.parent.name / filename
        copied.parent.mkdir(exist_ok=True)
        shutil.copy(path, copied)
        script_paths[filename] = copied
        # Keep launcher side effects inside the test workspace.
        copied.write_text(copied.read_text().replace(
            'export SWANLAB_LOG_DIR="/tmp/$USER/swanlog"',
            f'export SWANLAB_LOG_DIR="{tmp_path}/swanlog"',
        ))
    (scripts_dir / "setup_tmpdir.sh").write_text(
        'export TMPDIR="$TMP_BASE/mixed_test"\nmkdir -p "$TMPDIR"\ntrap \'rm -rf "$TMPDIR"\' EXIT\n'
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['PYTHON_CALL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps({'args': sys.argv[1:], 'gpus': os.environ['CUDA_VISIBLE_DEVICES']}) + '\\n')\n"
        "print('mock python: ' + sys.argv[2])\n"
        "key = 'PREPARE_EXIT' if sys.argv[2] == 'examples.data_preprocess.prepare' else 'TRAIN_EXIT'\n"
        "sys.exit(int(os.environ.get(key, '0')))\n"
    )
    python.chmod(0o755)
    env = dict(os.environ)
    for key in [
        "CUDA_VISIBLE_DEVICES", "MODEL_PATH", "MODEL_HUB", "ENGINE", "DATA_HOME", "FIX_GOAL_SPLIT",
        "PROJECT_NAME", "EXPERIMENT_NAME", "RAY_NUM_CPUS", "WEBSHOP_CONDA_ENV", "RESUME_CKPT",
        "PAW_SELECTION_RATIO", "PAW_SELECTOR_VALID_ONLY", "PAW_WEIGHT_MODE", "PAW_Q_MIN", "PAW_BETA_MAX", "PAW_USE_WARMUP",
        "PAW_CMAE_THRESHOLD", "PAW_LOSS_FORM", "PAW_W_AMP", "PAW_MASS_NORM", "PAW_MIN_SEGMENTS",
        "OBSERVATION_LOSS_COEFFICIENT", "OBSERVATION_TOKEN_SELECTION_RATIO", "VLLM_GPU_MEMORY_UTILIZATION",
        "PAW_V3_FUTURE_ACTION_COUNT", "PAW_V3_INCLUDE_THINK", "PAW_V3_ATTENTION_LAYERS", "reward_adaptive",
        "PAW_LOSS_COEFFICIENT", "PAW_REWARD_ADAPTIVE", "GRADIENT_DIAGNOSTICS_ENABLED", "SWANLAB_LOG_DIR",
        "ALFWORLD_PAW_LOSS_COEFFICIENT", "WEBSHOP_PAW_LOSS_COEFFICIENT",
        "ALFWORLD_SEARCH_TRAIN_METHOD", "OBSERVATION_LOSS_ENABLED", "PAW_V4_FUTURE_ACTION_COUNT",
        "PAW_V4_INCLUDE_THINK", "PAW_V4_ATTENTION_LAYERS",
    ]:
        env.pop(key, None)
    env.update({
        "PATH": f"{bin_dir}:{env['PATH']}", "TMP_BASE": str(tmp_path / "tmp"),
        "OUTPUT_DIR": str(tmp_path / "logs"), "PYTHON_CALL_LOG": str(tmp_path / "calls.jsonl"),
        "GPU_RESERVE_PERCENT": "0",
    })

    def run(mode, args=(), overrides=None, script_edits=None):
        script = script_paths[launchers[mode]]
        if script_edits:
            source = script.read_text()
            for old, new in script_edits.items():
                assert source.count(old) == 1
                source = source.replace(old, new)
            script.write_text(source)
        run_env = {**env, **(overrides or {})}
        result = subprocess.run(
            ["bash", str(script), *args],
            env=run_env, capture_output=True, text=True, timeout=60,
        )
        calls_path = Path(run_env["PYTHON_CALL_LOG"])
        calls = [json.loads(line) for line in calls_path.read_text().splitlines()] if calls_path.exists() else []
        return result, calls, Path(run_env["OUTPUT_DIR"]) / "train.log"

    return run


def _config(call):
    args = call["args"][2:]
    assert args[0] == "--config-name"
    assert args[1] in {"ppo_alfworld_webshop_mixed", "ppo_alfworld_webshop_joint", "ppo_alfworld_search_joint"}
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        return compose(config_name=args[1], overrides=args[2:])


@pytest.mark.parametrize("mode", ["search_joint", "search_joint_obs", "search_joint_v4"])
def test_search_joint_launcher_configuration(launcher, mode):
    result, calls, _ = launcher(mode, args=("--cfg", "job"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1
    args = calls[-1]["args"][2:]
    assert args[-2:] == ["--cfg", "job"]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name=args[1], overrides=args[2:-2])
    search = cfg.env.mixed.tasks.search
    assert list(cfg.env.mixed.task_order) == ["alfworld", "search"]
    assert cfg.data.train_batch_size == 8 and search.data.train_batch_size == 128
    assert search.env.rollout.n == 5
    assert search.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 1
    assert search.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu == 1
    assert search.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu == 1
    assert cfg.trainer.test_freq == cfg.trainer.save_freq == 60
    assert cfg.trainer.temp_save_freq == 10
    actor = cfg.actor_rollout_ref.actor
    assert actor.observation_prediction.enabled == (mode != "search_joint")
    assert actor.paw.enabled == actor.paw.use_weight.enabled == (mode == "search_joint_v4")
    if mode == "search_joint_v4":
        assert actor.paw.loss_type == "use_v4" and actor.paw.use_weight.method == "v4"
        assert actor.paw.selection_ratio == 1 and actor.paw.reward_adaptive is False
        assert actor.paw.use_weight.future_action_count == 3
        assert list(actor.paw.use_weight.attention_layers) == [9, 11, 14, 16, 18]
        assert actor.paw.use_weight.include_think_in_query is False


@pytest.mark.parametrize("mode,overrides,expected_name", [
    ("search_joint_obs", {"OBSERVATION_LOSS_COEFFICIENT": "0.2", "OBSERVATION_TOKEN_SELECTION_RATIO": "0.5"},
     "obscoef0.2_obsratio0.5"),
    ("search_joint_v4", {"PAW_V4_FUTURE_ACTION_COUNT": "2", "PAW_V4_INCLUDE_THINK": "True",
                         "PAW_V4_ATTENTION_LAYERS": "[9,14]"}, "future2_layers9-14_think-action"),
])
def test_search_joint_method_overrides(launcher, tmp_path, mode, overrides, expected_name):
    result, calls, _ = launcher(mode, args=("vllm", "trainer.total_training_steps=2"),
                                overrides={**overrides, "SEARCH_URL": "http://example.invalid/retrieve",
                                           "SWANLAB_LOG_DIR": str(tmp_path / "swanlog")})
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[-1])
    assert expected_name in cfg.trainer.experiment_name
    assert cfg.trainer.total_training_steps == 2
    actor = cfg.actor_rollout_ref.actor
    if mode == "search_joint_obs":
        assert actor.observation_prediction.loss_coefficient == 0.2
        assert actor.observation_prediction.token_selection_ratio == 0.5
    else:
        assert actor.paw.use_weight.future_action_count == 2
        assert list(actor.paw.use_weight.attention_layers) == [9, 14]
        assert actor.paw.use_weight.include_think_in_query


@pytest.mark.parametrize("scope", ["alfworld", "webshop", "inherit"])
def test_joint_obs_task_scope(launcher, scope):
    from types import SimpleNamespace
    from verl.trainer.ppo.mixed_env import mixed_config_signature, resolve_task_configs, task_request_parameters

    result, calls, _ = launcher("obs_scope", overrides={"OBS_TASK_SCOPE": scope})
    assert result.returncode == 0, result.stderr
    cfg = _config(calls[-1])
    def signature(configs):
        return mixed_config_signature({name: SimpleNamespace(config=task, request_parameters=task_request_parameters(name, task))
                                       for name, task in configs.items()})
    tasks = resolve_task_configs(cfg)
    for name, task in tasks.items():
        assert task_request_parameters(name, task)["observation_prediction_enabled"] == (scope in ("inherit", name))
    if scope != "inherit":
        assert f"obs_only_{scope}" in cfg.trainer.experiment_name
        for name in tasks:
            cfg.env.mixed.tasks[name].actor_rollout_ref.actor.observation_prediction.enabled = name != scope
        assert signature(tasks) != signature(resolve_task_configs(cfg))


@pytest.mark.parametrize("mode", JOINT_LAUNCHERS)
def test_paw_joint_launchers_share_config_and_resume(launcher, tmp_path, mode):
    checkpoint = tmp_path / "experiment with spaces/global_step_20"
    (checkpoint / "actor").mkdir(parents=True)
    (checkpoint / "data.pt").touch()
    (checkpoint / "mixed_state.pt").touch()
    overrides = {"RESUME_CKPT": str(checkpoint)} if mode.endswith("resume") else {}
    result, calls, _ = launcher(mode, overrides=overrides)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 3
    cfg = _config(calls[-1])
    actor = cfg.actor_rollout_ref.actor
    assert cfg.env.mixed.update_mode == "joint"
    assert cfg.data.train_batch_size == 8 and cfg.env.rollout.n == 8
    assert actor.paw.enabled and actor.paw.loss_type == "cmae"
    assert actor.paw.selection_ratio == 0.75 and actor.paw.cmae_threshold == 0.2
    assert actor.paw.loss_coefficient == 1.0 and actor.paw.reward_adaptive
    assert not actor.paw.use_weight.enabled and not actor.paw.selector_valid_only
    assert actor.observation_prediction.enabled and actor.gradient_diagnostics.enabled
    assert actor.observation_prediction.loss_coefficient == 1.0
    assert actor.observation_prediction.token_selection_ratio == 1.0
    assert cfg.env.mixed.tasks.alfworld.env.alfworld.envs_per_worker == 4
    assert cfg.env.mixed.tasks.alfworld.env.alfworld.val_envs_per_worker == 4
    assert cfg.trainer.total_epochs == 320 and cfg.trainer.test_freq == 10
    assert cfg.trainer.save_freq == 10 and cfg.trainer.temp_save_freq == 5
    assert not cfg.trainer.test_before_interval
    assert "grpo_paw_joint_" in cfg.trainer.experiment_name
    assert calls[-1]["gpus"] == "0,1"
    if mode.endswith("resume"):
        assert cfg.trainer.resume_mode == "resume_path"
        assert cfg.trainer.resume_from_path == str(checkpoint)
        assert cfg.trainer.default_local_dir == str(checkpoint.parent)
    else:
        assert cfg.trainer.resume_mode == "disable"


@pytest.mark.parametrize("mode", ALL_JOINT_LAUNCHERS)
def test_paw_joint_config_inspection_has_no_filesystem_setup(launcher, mode):
    result, calls, log = launcher(mode, args=("--cfg", "job"), overrides={"GPU_RESERVE_PERCENT": "90"})
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and calls[0]["args"][-2:] == ["--cfg", "job"]
    assert not log.parent.exists()
    assert not (log.parent.parent / "tmp").exists()


@pytest.mark.parametrize("mode", V3_JOINT_LAUNCHERS)
def test_v3_joint_launchers_share_config_and_resume(launcher, tmp_path, mode):
    from verl.trainer.ppo.mixed_env import resolve_task_configs

    checkpoint = tmp_path / "experiment with spaces/global_step_20"
    (checkpoint / "actor").mkdir(parents=True)
    (checkpoint / "data.pt").touch()
    (checkpoint / "mixed_state.pt").touch()
    overrides = {"RESUME_CKPT": str(checkpoint)} if mode.endswith("resume") else {}
    result, calls, _ = launcher(mode, overrides=overrides)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 3
    cfg = _config(calls[-1])
    actor = cfg.actor_rollout_ref.actor
    assert cfg.env.mixed.update_mode == "joint"
    assert cfg.data.train_batch_size == 8 and cfg.env.rollout.n == 8
    assert actor.paw.enabled and actor.paw.loss_type == "use_v3"
    assert actor.paw.selection_ratio == 1.0 and actor.paw.loss_coefficient == 1.0
    tasks = resolve_task_configs(cfg)
    assert tasks["alfworld"].actor_rollout_ref.actor.paw.loss_coefficient == 1.0
    assert tasks["webshop"].actor_rollout_ref.actor.paw.loss_coefficient == 0.5
    assert not actor.paw.reward_adaptive
    assert actor.paw.use_weight.enabled and actor.paw.use_weight.method == "v3"
    assert actor.paw.use_weight.future_action_count == 3
    assert list(actor.paw.use_weight.attention_layers) == [9, 11, 14, 16, 18]
    assert not actor.paw.use_weight.include_think_in_query
    assert actor.observation_prediction.enabled and actor.gradient_diagnostics.enabled
    assert actor.observation_prediction.loss_coefficient == actor.observation_prediction.token_selection_ratio == 1.0
    assert cfg.env.mixed.tasks.alfworld.env.alfworld.envs_per_worker == 4
    assert cfg.env.mixed.tasks.alfworld.env.alfworld.val_envs_per_worker == 4
    assert cfg.trainer.total_epochs == 320 and cfg.trainer.test_freq == 10
    assert cfg.trainer.save_freq == 10 and cfg.trainer.temp_save_freq == 5
    assert not cfg.trainer.test_before_interval
    assert "grpo_paw_use_weight_v3_joint_" in cfg.trainer.experiment_name
    assert "future3_layers9-11-14-16-18_action-only_pawcoef_alfworld1_webshop0.5_" in cfg.trainer.experiment_name
    assert calls[-1]["gpus"] == "0,1"
    if mode.endswith("resume"):
        assert cfg.trainer.resume_mode == "resume_path"
        assert cfg.trainer.resume_from_path == str(checkpoint)
        assert cfg.trainer.default_local_dir == str(checkpoint.parent)
    else:
        assert cfg.trainer.resume_mode == "disable"


def test_v3_joint_environment_and_hydra_overrides(launcher):
    from verl.trainer.ppo.mixed_env import resolve_task_configs

    result, calls, _ = launcher("paw_use_weight_v3_joint", args=(
        "vllm", "actor_rollout_ref.actor.paw.loss_coefficient=0.6",
    ), overrides={
        "PAW_LOSS_COEFFICIENT": "0.4", "PAW_V3_FUTURE_ACTION_COUNT": "1",
        "PAW_V3_ATTENTION_LAYERS": "[9,18]", "PAW_V3_INCLUDE_THINK": "True",
        "GRADIENT_DIAGNOSTICS_ENABLED": "False",
    })
    assert result.returncode == 0, result.stderr
    cfg = _config(calls[-1])
    paw = cfg.actor_rollout_ref.actor.paw
    assert paw.loss_coefficient == 0.6
    tasks = resolve_task_configs(cfg)
    assert tasks["alfworld"].actor_rollout_ref.actor.paw.loss_coefficient == 1.0
    assert tasks["webshop"].actor_rollout_ref.actor.paw.loss_coefficient == 0.5
    assert paw.use_weight.future_action_count == 1
    assert list(paw.use_weight.attention_layers) == [9, 18]
    assert paw.use_weight.include_think_in_query
    assert not cfg.actor_rollout_ref.actor.gradient_diagnostics.enabled
    assert "future1_layers9-18_think-action_pawcoef_alfworld1_webshop0.5_" in cfg.trainer.experiment_name


@pytest.mark.parametrize("mode", V3_COEFFICIENT_LAUNCHERS)
@pytest.mark.parametrize("use_defaults", [False, True])
def test_v3_launchers_set_and_name_task_coefficients(launcher, tmp_path, mode, use_defaults):
    from verl.trainer.ppo.mixed_env import resolve_task_configs, task_request_parameters

    if use_defaults:
        overrides = {}
        alfworld, webshop = ("1", "0.5") if mode in V3_JOINT_LAUNCHERS else ("1.0", "1.0")
    else:
        alfworld, webshop = "0.35", "0"
        overrides = {"ALFWORLD_PAW_LOSS_COEFFICIENT": alfworld, "WEBSHOP_PAW_LOSS_COEFFICIENT": webshop}
    suffix = f"_pawcoef_alfworld{alfworld}_webshop{webshop}"
    if mode.endswith("resume"):
        checkpoint = tmp_path / f"experiment{suffix}" / "global_step_20"
        (checkpoint / "actor").mkdir(parents=True)
        (checkpoint / "data.pt").touch()
        (checkpoint / "mixed_state.pt").touch()
        overrides["RESUME_CKPT"] = str(checkpoint)
    result, calls, _ = launcher(mode, overrides=overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[-1])
    assert cfg.trainer.experiment_name.count(f"{suffix}_") == 1
    tasks = resolve_task_configs(cfg)
    assert {name: task_request_parameters(name, task)["paw_loss_coefficient"] for name, task in tasks.items()} == {
        "alfworld": float(alfworld), "webshop": float(webshop),
    }


def test_paw_joint_environment_and_hydra_overrides(launcher):
    result, calls, _ = launcher("paw_joint", args=("vllm", "actor_rollout_ref.actor.paw.loss_coefficient=0.6"), overrides={
        "PAW_LOSS_COEFFICIENT": "0.4", "PAW_SELECTION_RATIO": "0.5", "PAW_CMAE_THRESHOLD": "0.3",
        "PAW_REWARD_ADAPTIVE": "False", "PAW_SELECTOR_VALID_ONLY": "True", "GRADIENT_DIAGNOSTICS_ENABLED": "False",
    })
    assert result.returncode == 0, result.stderr
    cfg = _config(calls[-1])
    assert cfg.actor_rollout_ref.actor.paw.loss_coefficient == 0.6
    assert cfg.actor_rollout_ref.actor.paw.selection_ratio == 0.5
    assert cfg.actor_rollout_ref.actor.paw.cmae_threshold == 0.3
    assert not cfg.actor_rollout_ref.actor.paw.reward_adaptive
    assert cfg.actor_rollout_ref.actor.paw.selector_valid_only
    assert not cfg.actor_rollout_ref.actor.gradient_diagnostics.enabled
    assert "_cmae0.3_selector0.5_pawcoef0.4_adaptiveFalse_validonlyTrue_" in cfg.trainer.experiment_name


@pytest.mark.parametrize("missing", ["unset", "actor", "data.pt", "mixed_state.pt", "step_name"])
@pytest.mark.parametrize("mode", ["paw_joint_resume", "paw_use_weight_v3_joint_resume"])
def test_paw_joint_resume_rejects_incomplete_checkpoint_before_setup(launcher, tmp_path, missing, mode):
    overrides = {}
    if missing != "unset":
        checkpoint = tmp_path / ("wrong_name" if missing == "step_name" else "global_step_20")
        checkpoint.mkdir()
        if missing != "actor":
            (checkpoint / "actor").mkdir()
        for name in ("data.pt", "mixed_state.pt"):
            if name != missing:
                (checkpoint / name).touch()
        overrides["RESUME_CKPT"] = str(checkpoint)
    result, calls, log = launcher(mode, overrides=overrides)
    assert result.returncode == 2
    assert not calls and not log.parent.exists()


@pytest.mark.parametrize("failure", ["PREPARE_EXIT", "TRAIN_EXIT"])
@pytest.mark.parametrize("mode", ["paw_joint", "paw_use_weight_v3_joint"])
def test_paw_joint_failure_survives_tee(launcher, failure, mode):
    result, calls, _ = launcher(mode, overrides={failure: "37"})
    assert result.returncode == 37
    assert len(calls) == (1 if failure == "PREPARE_EXIT" else 3)


@pytest.mark.parametrize("mode", LAUNCHERS)
@pytest.mark.parametrize("disable", [False, True])
def test_validation_interval_defaults_and_override(launcher, tmp_path, mode, disable):
    overrides = {}
    if mode.endswith("_resume"):
        checkpoint = tmp_path / "original" / "global_step_20"
        (checkpoint / "actor").mkdir(parents=True)
        (checkpoint / "data.pt").touch()
        (checkpoint / "mixed_state.pt").touch()
        overrides["RESUME_CKPT"] = str(checkpoint)
    args = ("trainer.test_before_interval=False",) if disable else ()
    result, calls, _ = launcher(mode, args=args, overrides=overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[-1])
    assert cfg.trainer.test_freq == cfg.trainer.save_freq == 20
    assert cfg.trainer.test_before_interval == (not disable)


def test_single_task_validation_default_is_unchanged():
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer")
    assert cfg.trainer.test_before_interval is False


@pytest.mark.parametrize("mode", MODES)
def test_modes_task_defaults_and_budget(launcher, mode):
    result, calls, log = launcher(mode)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 3
    for prepare, validation_size in zip(calls[:2], ["128", "256"]):
        args = prepare["args"]
        assert args[:2] == ["-m", "examples.data_preprocess.prepare"]
        assert "--env_placeholder" in args
        assert args[args.index("--train_data_size") + 1] == "16"
        assert args[args.index("--val_data_size") + 1] == validation_size
    cfg = _config(calls[2])
    actor = cfg.actor_rollout_ref.actor
    assert (actor.observation_prediction.enabled, actor.paw.enabled, actor.paw.use_weight.enabled) == MODES[mode]
    assert cfg.env.mixed.enabled and list(cfg.env.mixed.task_order) == ["alfworld", "webshop"]
    for task, expected in [("alfworld", (256, 32, 32, 32, 2048, 50)), ("webshop", (64, 8, 16, 16, 4096, 15))]:
        tc = cfg.env.mixed.tasks[task]
        ar = tc.actor_rollout_ref
        assert (ar.actor.ppo_mini_batch_size, ar.actor.ppo_micro_batch_size_per_gpu,
                ar.rollout.log_prob_micro_batch_size_per_gpu, ar.ref.log_prob_micro_batch_size_per_gpu,
                tc.data.max_prompt_length, tc.env.max_steps) == expected
        assert tc.data.max_response_length == ar.rollout.response_length == 512
        assert ar.rollout.prompt_length == tc.data.max_prompt_length
        assert tc.data.val_batch_size == 128
    assert cfg.env.mixed.tasks.webshop.env.resources_per_worker.runtime_env.conda == "verl-agent-webshop"
    assert cfg.env.mixed.tasks.webshop.env.webshop.fix_goal_split
    assert cfg.data.train_batch_size == 16
    assert "alfworld/text/train.parquet" in cfg.data.train_files
    assert cfg.trainer.total_epochs == EPOCHS[mode] and cfg.trainer.total_training_steps is None
    assert cfg.trainer.test_freq == cfg.trainer.save_freq == 20
    assert cfg.ray_init.num_cpus == 64 and cfg.trainer.n_gpus_per_node == 2
    assert list(cfg.trainer.logger) == ["console", "swanlab"]
    assert cfg.actor_rollout_ref.rollout.max_model_len == 4608
    assert cfg.actor_rollout_ref.rollout.gpu_memory_utilization == 0.5
    assert actor.optim.lr == 1e-6 and actor.entropy_coeff == 0.001
    assert actor.use_kl_loss and actor.kl_loss_coef == 0.001 and actor.kl_loss_type == "low_var_kl"
    assert not actor.fsdp_config.param_offload and not actor.fsdp_config.optimizer_offload
    assert cfg.actor_rollout_ref.model.use_remove_padding
    assert cfg.actor_rollout_ref.model.enable_gradient_checkpointing
    assert cfg.actor_rollout_ref.rollout.n == 1 and cfg.env.rollout.n == 8
    assert cfg.actor_rollout_ref.rollout.val_kwargs.temperature == 0.4
    assert cfg.actor_rollout_ref.rollout.val_kwargs.do_sample
    assert not cfg.trainer.val_before_train and cfg.trainer.max_actor_ckpt_to_keep == 5
    name = cfg.trainer.experiment_name
    assert "alfworld_webshop" in name and "_fixsplitTrue_" in name
    if actor.paw.enabled and mode != "paw_use_weight_v3":
        assert "_cmae0.2_selector0.75_" in name
    if mode == "grpo_obs":
        assert actor.observation_prediction.loss_coefficient == 0.3
        assert actor.observation_prediction.token_selection_ratio == 0.2
        assert "_obscoef0.3_obsratio0.2_" in name
    if mode == "paw_use_weight_v1":
        weight = actor.paw.use_weight
        assert weight.loss_form == "gce" and weight.mass_norm == "token" and weight.min_segments == 1
        assert weight.q_min == 0.3 and weight.beta_max == 1.0 and weight.warmup_ratio == 0.1
        assert "_useattention_gce_token_ms1_q0.3_b1.0_reward_adaptiveTrue_warmup0.1_" in name
    assert calls[2]["gpus"] == ("0,1" if mode == "paw_use_weight_v3" else "6,7")
    assert log.read_text() == result.stdout


def test_v3_launcher_defaults_and_overrides(launcher):
    result, calls, _ = launcher("paw_use_weight_v3")
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[-1])
    paw = cfg.actor_rollout_ref.actor.paw
    weight = paw.use_weight
    assert paw.loss_type == "use_v3"
    assert paw.loss_coefficient == 1.0 and not paw.reward_adaptive
    assert weight.enabled and weight.method == "v3"
    assert weight.future_action_count == 3
    assert list(weight.attention_layers) == [9, 11, 14, 16, 18]
    assert not weight.include_think_in_query
    assert "v3_future3_layers9-11-14-16-18_action-only" in cfg.trainer.experiment_name

    result, calls, _ = launcher("paw_use_weight_v3", overrides={
        "PAW_V3_FUTURE_ACTION_COUNT": "1",
        "PAW_V3_INCLUDE_THINK": "true",
        "PAW_V3_ATTENTION_LAYERS": "[9, 18]",
    })
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[-1])
    weight = cfg.actor_rollout_ref.actor.paw.use_weight
    assert weight.future_action_count == 1 and weight.include_think_in_query
    assert list(weight.attention_layers) == [9, 18]
    assert "v3_future1_layers9-18_think-action" in cfg.trainer.experiment_name


@pytest.mark.parametrize("mode", MODES)
def test_editing_script_parameters_changes_both_task_configs(launcher, mode):
    from verl.trainer.ppo.mixed_env import resolve_task_configs

    result, calls, _ = launcher(mode, script_edits={
        "train_data_size=16": "train_data_size=8",
        "group_size=8": "group_size=4",
        "alfworld_val_data_size=128": "alfworld_val_data_size=64",
        "webshop_val_data_size=256": "webshop_val_data_size=96",
        "alfworld_val_batch_size=128": "alfworld_val_batch_size=32",
        "webshop_val_batch_size=128": "webshop_val_batch_size=48",
        "alfworld_max_prompt_length=2048": "alfworld_max_prompt_length=1024",
        "webshop_max_response_length=512": "webshop_max_response_length=256",
        "alfworld_ppo_mini_batch_size=256": "alfworld_ppo_mini_batch_size=128",
        "webshop_ppo_micro_batch_size_per_gpu=8": "webshop_ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6": "actor_rollout_ref.actor.optim.lr=2e-6",
        f"trainer.total_epochs={EPOCHS[mode]}": "trainer.total_epochs=100",
        "trainer.save_freq=20": "trainer.save_freq=10",
        "trainer.test_freq=20": "trainer.test_freq=5",
        "env.mixed.tasks.alfworld.env.max_steps=50": "env.mixed.tasks.alfworld.env.max_steps=25",
        "env.mixed.tasks.webshop.env.webshop.envs_per_worker=8":
            "env.mixed.tasks.webshop.env.webshop.envs_per_worker=4",
    })
    assert result.returncode == 0, result.stdout + result.stderr
    for prepare, size in zip(calls[:2], ["64", "96"]):
        args = prepare["args"]
        assert args[args.index("--train_data_size") + 1] == "8"
        assert args[args.index("--val_data_size") + 1] == size
    cfg = _config(calls[2])
    assert cfg.trainer.total_epochs == 100
    assert cfg.trainer.save_freq == 10 and cfg.trainer.test_freq == 5
    assert cfg.data.train_batch_size == 8 and cfg.env.rollout.n == 4
    assert cfg.actor_rollout_ref.actor.ppo_mini_batch_size == 128
    tasks = resolve_task_configs(cfg)
    assert list(tasks) == ["alfworld", "webshop"]
    alfworld, webshop = tasks.values()
    for task in tasks.values():
        assert task.actor_rollout_ref.actor.optim.lr == 2e-6
        assert task.env.rollout.n == 4 and task.data.train_batch_size == 8
    assert alfworld.data.val_batch_size == 32 and webshop.data.val_batch_size == 48
    assert alfworld.data.max_prompt_length == alfworld.actor_rollout_ref.rollout.prompt_length == 1024
    assert webshop.data.max_response_length == webshop.actor_rollout_ref.rollout.response_length == 256
    assert alfworld.actor_rollout_ref.actor.ppo_mini_batch_size == 128
    assert webshop.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 4
    assert alfworld.env.max_steps == 25 and webshop.env.webshop.envs_per_worker == 4


def test_engine_environment_and_hydra_overrides(launcher):
    result, calls, _ = launcher(
        "paw_use_weight_v1",
        args=["hf", "trainer.total_epochs=2", "trainer.total_training_steps=4",
              'trainer.logger=["console","swanlab"]',
              "env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16"],
        overrides={"CUDA_VISIBLE_DEVICES": "0,1", "MODEL_PATH": "/tmp/model with spaces/Qwen",
                   "DATA_HOME": "/tmp/data with spaces", "RAY_NUM_CPUS": "48"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[2])
    assert cfg.actor_rollout_ref.rollout.name == "hf"
    assert cfg.actor_rollout_ref.model.path == "/tmp/model with spaces/Qwen"
    assert cfg.data.train_files.startswith("/tmp/data with spaces/")
    assert cfg.env.mixed.tasks.webshop.data.val_files.startswith("/tmp/data with spaces/")
    assert cfg.env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 16
    assert cfg.trainer.total_epochs == 2 and cfg.trainer.total_training_steps == 4
    assert cfg.ray_init.num_cpus == 48
    assert list(cfg.trainer.logger) == ["console", "swanlab"]
    assert calls[2]["gpus"] == "0,1"


@pytest.mark.parametrize("loss_form, strength_key, strength, name_strength", [
    ("gce", "PAW_Q_MIN", "0.15", "q0.15"),
    ("mult", "PAW_W_AMP", "0.8", "a0.8"),
])
def test_weight_parameters_match_experiment_name(launcher, loss_form, strength_key, strength, name_strength):
    result, calls, _ = launcher("paw_use_weight_v1", overrides={
        "FIX_GOAL_SPLIT": "False", "PAW_SELECTION_RATIO": "0.6", "PAW_CMAE_THRESHOLD": "0.4",
        "PAW_WEIGHT_MODE": "shuffle", "PAW_LOSS_FORM": loss_form, "PAW_MASS_NORM": "sum",
        "PAW_MIN_SEGMENTS": "2", "PAW_BETA_MAX": "0.7", "PAW_USE_WARMUP": "0.2",
        strength_key: strength,
    })
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[2])
    paw = cfg.actor_rollout_ref.actor.paw
    weight = paw.use_weight
    assert paw.selection_ratio == 0.6 and paw.cmae_threshold == 0.4
    assert not cfg.env.mixed.tasks.webshop.env.webshop.fix_goal_split
    assert weight.weight_mode == "shuffle" and weight.loss_form == loss_form
    assert weight.mass_norm == "sum" and weight.min_segments == 2
    assert weight.beta_max == 0.7 and weight.warmup_ratio == 0.2
    assert (weight.q_min if loss_form == "gce" else weight.w_amp) == float(strength)
    name = cfg.trainer.experiment_name
    assert "_cmae0.4_selector0.6_fixsplitFalse_" in name
    assert f"_useshuffle_{loss_form}_sum_ms2_{name_strength}_b0.7_reward_adaptiveTrue_warmup0.2_" in name


@pytest.mark.parametrize("mode", ["grpo_obs", "paw"])
def test_auxiliary_parameters_match_experiment_name(launcher, mode):
    result, calls, _ = launcher(mode, overrides={
        "OBSERVATION_LOSS_COEFFICIENT": "0.25", "OBSERVATION_TOKEN_SELECTION_RATIO": "0.4",
        "PAW_SELECTION_RATIO": "0.5",
        "PAW_CMAE_THRESHOLD": "0.3", "FIX_GOAL_SPLIT": "False",
    })
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[2])
    actor = cfg.actor_rollout_ref.actor
    assert "_fixsplitFalse_" in cfg.trainer.experiment_name
    if mode == "grpo_obs":
        assert actor.observation_prediction.loss_coefficient == 0.25
        assert actor.observation_prediction.token_selection_ratio == 0.4
        assert "_obscoef0.25_obsratio0.4_" in cfg.trainer.experiment_name
    else:
        assert actor.paw.selection_ratio == 0.5 and actor.paw.cmae_threshold == 0.3
        assert "_cmae0.3_selector0.5_" in cfg.trainer.experiment_name


@pytest.mark.parametrize("mode", MODES)
def test_config_inspection_has_no_setup_side_effects(launcher, mode):
    result, calls, log = launcher(mode, args=["--cfg", "job", "trainer.total_epochs=1"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 1 and calls[0]["args"][1] == "verl.trainer.main_ppo"
    assert calls[0]["args"][-3:] == ["--cfg", "job", "trainer.total_epochs=1"]
    assert not log.parent.exists()
    assert not (log.parent.parent / "tmp").exists()


@pytest.mark.parametrize("failure", ["PREPARE_EXIT", "TRAIN_EXIT"])
def test_failure_exit_survives_tee(launcher, failure):
    result, calls, log = launcher("paw", overrides={failure: "37"})
    assert result.returncode == 37
    assert len(calls) == (1 if failure == "PREPARE_EXIT" else 3)
    assert "mock python:" in log.read_text()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layout", ["current", "legacy", "legacy_without_timestamp", "resumed"])
def test_resume_reuses_original_checkpoint_directory(launcher, tmp_path, mode, layout):
    original = "original experiment_20261123_014051"
    experiment = tmp_path / (f"{original}_resume60_resume_90_20261125_010101" if layout == "resumed" else original)
    checkpoint_root = experiment
    if layout == "legacy":
        checkpoint_root = experiment / "20261012_201612" / "checkpoints"
    elif layout == "legacy_without_timestamp":
        checkpoint_root = experiment / "checkpoints"
    checkpoint = checkpoint_root / "global_step_20"
    (checkpoint / "actor").mkdir(parents=True)
    (checkpoint / "data.pt").touch()
    (checkpoint / "mixed_state.pt").touch()
    result, calls, log = launcher(mode, overrides={"RESUME_CKPT": f"{checkpoint}/"})
    assert result.returncode == 0, result.stdout + result.stderr
    cfg = _config(calls[2])
    assert cfg.trainer.resume_mode == "resume_path"
    assert cfg.trainer.resume_from_path == str(checkpoint)
    assert cfg.trainer.default_local_dir == str(checkpoint.parent)
    assert cfg.trainer.experiment_name == f"{original}_resume_20"
    assert "resume=" in log.read_text()


@pytest.mark.parametrize("missing", ["actor", "data.pt", "mixed_state.pt"])
def test_incomplete_resume_fails_before_setup(launcher, tmp_path, missing):
    checkpoint = tmp_path / "original" / "global_step_20"
    checkpoint.mkdir(parents=True)
    if missing != "actor":
        (checkpoint / "actor").mkdir()
    for name in ["data.pt", "mixed_state.pt"]:
        if name != missing:
            (checkpoint / name).touch()
    result, calls, log = launcher("paw", overrides={"RESUME_CKPT": str(checkpoint)})
    assert result.returncode == 2
    assert "Incomplete mixed checkpoint" in result.stderr
    assert calls == [] and not log.parent.exists()


def test_resume_requires_step_directory(launcher, tmp_path):
    result, calls, log = launcher("paw", overrides={"RESUME_CKPT": str(tmp_path)})
    assert result.returncode == 2
    assert "global_step_<number>" in result.stderr
    assert calls == [] and not log.parent.exists()


def test_env_placeholder_writes_correct_parquet_without_geometry(tmp_path, monkeypatch):
    from examples.data_preprocess import prepare

    def reject_source_dataset(*args, **kwargs):
        raise AssertionError("Environment placeholders must not load a source dataset")

    monkeypatch.setattr(prepare.datasets, "load_dataset", reject_source_dataset)
    monkeypatch.setattr(sys, "argv", ["prepare", "--mode", "text", "--env_placeholder",
                                     "--train_data_size", "16", "--val_data_size", "256",
                                     "--local_dir", str(tmp_path)])
    prepare.main()
    import pyarrow.parquet as pq

    train = pq.read_table(tmp_path / "text/train.parquet").to_pylist()
    validation = pq.read_table(tmp_path / "text/test.parquet").to_pylist()
    assert len(train) == 16 and len(validation) == 256
    assert train[0] == {"data_source": "text", "prompt": [{"role": "user", "content": ""}],
                        "ability": "agent", "extra_info": {"split": "train", "index": 0}}
    assert validation[-1]["extra_info"] == {"split": "test", "index": 255}


def test_env_placeholder_rejects_visual_mode(monkeypatch):
    from examples.data_preprocess import prepare

    monkeypatch.setattr(sys, "argv", ["prepare", "--mode", "visual", "--env_placeholder"])
    with pytest.raises(SystemExit, match="2"):
        prepare.main()


def test_composed_config_resolves_into_independent_task_views():
    from verl.trainer.ppo.mixed_env import required_environment_cpus, resolve_task_configs

    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_alfworld_webshop_mixed")
    tasks = resolve_task_configs(cfg)
    assert list(tasks) == ["alfworld", "webshop"]
    assert all(not task.env.mixed.enabled for task in tasks.values())
    assert "runtime_env" not in tasks["alfworld"].env.resources_per_worker
    assert tasks["webshop"].env.resources_per_worker.runtime_env.conda == "verl-agent-webshop"
    assert tasks["alfworld"].data.val_files.endswith("alfworld/text/test.parquet")
    assert tasks["webshop"].data.val_files.endswith("webshop/text/test.parquet")
    assert required_environment_cpus(tasks) == pytest.approx(35.2)
