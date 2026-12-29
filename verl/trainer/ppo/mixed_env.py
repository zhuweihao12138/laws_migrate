"""Task contexts for mixed training with shared model and optimizer state."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

from verl.trainer.ppo.training_modes import observation_prediction_enabled


def resolve_task_configs(config):
    mixed = config.env.get("mixed", {})
    if not mixed.get("enabled", False):
        return {}
    update_mode = mixed.get("update_mode", "round_robin")
    if update_mode not in {"round_robin", "joint"}:
        raise ValueError("env.mixed.update_mode must be 'round_robin' or 'joint'.")
    if update_mode == "joint" and int(config.actor_rollout_ref.actor.ppo_epochs) != 1:
        raise ValueError("Joint mixed training currently requires actor.ppo_epochs=1.")
    order = list(mixed.get("task_order", []))
    definitions = mixed.get("tasks", {})
    if not order or len(order) != len(set(order)) or set(order) != set(definitions):
        raise ValueError("env.mixed.task_order must list each configured task exactly once.")
    if config.actor_rollout_ref.actor.strategy not in {"fsdp", "fsdp2"}:
        raise ValueError("Mixed environment training requires an FSDP actor.")
    if config.actor_rollout_ref.rollout.mode != "sync":
        raise ValueError("Mixed environment training currently requires synchronous rollout.")
    if config.algorithm.adv_estimator != "grpo" and not (
        update_mode == "joint" and config.algorithm.adv_estimator == "gigpo"
    ):
        raise ValueError("Mixed training supports GRPO, and joint mixed training also supports GiGPO.")
    if config.actor_rollout_ref.rollout.name != "vllm":
        raise ValueError("Mixed environment training currently requires the vLLM rollout backend.")
    if config.actor_rollout_ref.rollout.n != 1:
        raise ValueError("Use env.rollout.n for trajectory grouping; rollout.n must remain 1.")
    tasks = {}
    permitted_actor = {"ppo_mini_batch_size", "ppo_micro_batch_size_per_gpu", "paw", "observation_prediction"}
    permitted_rollout = {"log_prob_micro_batch_size_per_gpu", "prompt_length", "response_length"}
    permitted_data = {"max_prompt_length", "max_response_length", "val_files", "val_batch_size"}
    if update_mode == "joint":
        permitted_actor.update({"entropy_coeff", "invalid_action_penalty_coef"})
        permitted_rollout.add("val_kwargs")
        permitted_data.update({"train_files", "train_batch_size", "truncation"})
        if len(order) < 2:
            raise ValueError("Joint training requires at least two tasks.")
    for name in order:
        if not isinstance(name, str) or not name or "/" in name:
            raise ValueError("Mixed task names must be non-empty strings without '/'.")
        overrides = definitions[name]
        if set(overrides) - {"env", "data", "actor_rollout_ref"}:
            raise ValueError(f"Unsupported configuration section for mixed task {name!r}.")
        ar_overrides = overrides.get("actor_rollout_ref", {})
        if set(ar_overrides) - {"actor", "rollout", "ref"}:
            raise ValueError("Mixed tasks share model parameters; only request settings can vary.")
        for section, allowed in (("actor", permitted_actor), ("rollout", permitted_rollout), ("ref", {"log_prob_micro_batch_size_per_gpu"})):
            if set(ar_overrides.get(section, {})) - allowed:
                raise ValueError(f"Unsupported per-task actor_rollout_ref.{section} override in {name!r}.")
        actor_overrides = ar_overrides.get("actor", {})
        if "observation_prediction" in actor_overrides:
            obs = actor_overrides.observation_prediction
            if not isinstance(obs, DictConfig) or set(obs) != {"enabled"}:
                raise ValueError(f"Only observation_prediction.enabled can be overridden for {name!r}.")
            if obs.enabled is not None and not isinstance(obs.enabled, bool):
                raise ValueError("Per-task observation_prediction.enabled must be boolean or null.")
        if "paw" in actor_overrides:
            paw_overrides = actor_overrides.paw
            if not isinstance(paw_overrides, DictConfig) or set(paw_overrides) != {"loss_coefficient"}:
                raise ValueError(f"Only paw.loss_coefficient can be overridden for mixed task {name!r}.")
            paw = config.actor_rollout_ref.actor.paw
            if not paw.enabled or paw.loss_type != "use_v3" or not paw.use_weight.enabled or paw.use_weight.method != "v3":
                raise ValueError(f"Per-task paw.loss_coefficient for {name!r} requires PAW use-weight v3.")
        data_overrides = overrides.get("data", {})
        if set(data_overrides) - permitted_data:
            raise ValueError("Unsupported per-task data override in mixed training.")
        if "train_batch_size" in data_overrides and "train_files" not in data_overrides:
            raise ValueError("A task-specific train_batch_size requires task-specific train_files.")
        if "val_kwargs" in ar_overrides.get("rollout", {}):
            if set(ar_overrides.rollout.val_kwargs) - {"do_sample", "temperature", "top_k", "top_p"}:
                raise ValueError("Unsupported per-task validation sampling parameter.")
        base_config = deepcopy(config)
        OmegaConf.set_struct(base_config, False)
        task_config = OmegaConf.merge(base_config, overrides)
        if "observation_prediction" in actor_overrides and obs.enabled is None:
            task_config.actor_rollout_ref.actor.observation_prediction.enabled = (
                config.actor_rollout_ref.actor.observation_prediction.enabled
            )
        with open_dict(task_config.env):
            task_config.env.mixed = {"enabled": False, "task_order": [], "tasks": {}}
        task_config.actor_rollout_ref.rollout.prompt_length = task_config.data.max_prompt_length
        task_config.actor_rollout_ref.rollout.response_length = task_config.data.max_response_length
        OmegaConf.resolve(task_config)
        if "paw" in actor_overrides:
            coefficient = task_config.actor_rollout_ref.actor.paw.loss_coefficient
            if type(coefficient) not in (int, float) or not math.isfinite(coefficient) or coefficient < 0:
                raise ValueError(f"paw.loss_coefficient for mixed task {name!r} must be finite and non-negative.")
        validate_task_runtime(task_config)
        tasks[name] = task_config
    modes = {observation_prediction_enabled(task.actor_rollout_ref.actor) for task in tasks.values()}
    if len(modes) > 1 and (update_mode != "joint" or config.actor_rollout_ref.actor.paw.enabled):
        raise ValueError("One-sided observation supervision requires joint training with PAW disabled.")
    return tasks


def validate_task_runtime(config):
    actor = config.actor_rollout_ref.actor
    observation_prediction_enabled(actor)
    dp_size = config.trainer.n_gpus_per_node * config.trainer.nnodes // actor.ulysses_sequence_parallel_size
    raw_mini = int(actor.ppo_mini_batch_size)
    micro = int(actor.ppo_micro_batch_size_per_gpu or 0)
    if dp_size < 1 or raw_mini < 1 or raw_mini % dp_size or micro < 1:
        raise ValueError("Each task's mini batch must divide evenly across DP ranks; micro batch must be positive.")
    for section in (config.actor_rollout_ref.rollout, config.actor_rollout_ref.ref):
        if int(section.log_prob_micro_batch_size_per_gpu or 0) < 1:
            raise ValueError("Each mixed task requires a positive log-prob micro batch per GPU.")
    if config.data.max_prompt_length < 1 or config.data.max_response_length < 1 or config.env.max_steps < 1:
        raise ValueError("Task prompt/response lengths and max_steps must be positive.")
    if int(config.data.val_batch_size or 0) < 1:
        raise ValueError("Each mixed task requires a positive validation batch size.")
    if config.env.rollout.n < 2 or config.data.train_batch_size < 1 or config.data.train_batch_size % dp_size:
        raise ValueError("Mixed GRPO requires env.rollout.n>=2 and train_batch_size divisible by DP size.")


def task_request_parameters(name, config, model_max_length=None):
    ar = config.actor_rollout_ref
    result = {
        "task_id": name,
        "observation_prediction_enabled": observation_prediction_enabled(ar.actor),
        "actor_ppo_mini_batch_size": int(ar.actor.ppo_mini_batch_size),
        "actor_ppo_micro_batch_size_per_gpu": int(ar.actor.ppo_micro_batch_size_per_gpu),
        "rollout_log_prob_micro_batch_size_per_gpu": int(ar.rollout.log_prob_micro_batch_size_per_gpu),
        "ref_log_prob_micro_batch_size_per_gpu": int(ar.ref.log_prob_micro_batch_size_per_gpu),
        "max_prompt_length": int(config.data.max_prompt_length),
        "max_response_length": int(config.data.max_response_length),
    }
    if model_max_length is not None:
        result["model_max_length"] = int(model_max_length)
    paw = ar.actor.get("paw", {})
    if paw.get("enabled", False) and paw.get("loss_type") == "use_v3":
        result["paw_loss_coefficient"] = float(paw.get("loss_coefficient", 1.0))
    return result


def required_environment_cpus(task_configs):
    total = 0.0
    for config in task_configs.values():
        group = config.env.rollout.n
        kind = config.env.env_name.lower()
        if kind == "search":
            # Search environments are local threaded clients, not Ray actors.
            continue
        if "alfworld" in kind:
            train_per_worker = config.env.alfworld.envs_per_worker
            val_per_worker = config.env.alfworld.val_envs_per_worker
            val_splits = max(1, len(config.env.alfworld.get("eval_datasets", None) or []))
        elif "webshop" in kind:
            train_per_worker = val_per_worker = config.env.webshop.envs_per_worker
            val_splits = 1
        else:
            train_per_worker = val_per_worker = 1
            val_splits = 1
        total += float(config.env.resources_per_worker.num_cpus) * (
            math.ceil(config.data.train_batch_size * group / train_per_worker)
            + val_splits * math.ceil(config.data.val_batch_size / val_per_worker)
        )
    return total


class CountingEnvironment:
    """Track real resets, including extra resets from dynamic group filtering."""

    def __init__(self, env):
        self.env = env
        self.reset_count = 0
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        result = self.env.reset(*args, **kwargs)
        self.reset_count += 1
        return result

    def reseed(self, seed):
        self.env.reseed(seed)
        self.reset_count = 0

    def restore_progress(self, count):
        if count and not hasattr(self.env, "skip"):
            raise ValueError("Mixed environment resume requires an environment with skip().")
        if count:
            self.env.skip(count)
        self.reset_count = int(count)

    def close(self):
        if not self.closed:
            self.closed = True
            self.env.close()


def wrap_validation_envs(envs):
    return {key: CountingEnvironment(env) for key, env in envs.items()} if isinstance(envs, dict) else CountingEnvironment(envs)


@dataclass
class TaskRuntime:
    name: str
    config: object
    envs: object
    val_envs: object
    collector: object
    val_dataset: object = None
    val_dataloader: object = None
    model_max_length: int = None
    completed_updates: int = 0
    paw_use_rng: object = field(default=None)
    train_dataset: object = None
    train_dataloader: object = None
    train_iterator: object = field(default=None, repr=False)
    actor_entropy_override: bool = False
    validation_sampling_override: bool = False

    def __post_init__(self):
        if self.paw_use_rng is None:
            self.paw_use_rng = np.random.default_rng(self.config.env.seed)

    @property
    def request_parameters(self):
        result = task_request_parameters(self.name, self.config, self.model_max_length)
        if self.actor_entropy_override:
            result["entropy_coeff"] = float(self.config.actor_rollout_ref.actor.entropy_coeff)
        if self.validation_sampling_override:
            result["val_kwargs"] = OmegaConf.to_container(self.config.actor_rollout_ref.rollout.val_kwargs, resolve=True)
        return result

    def next_train_batch(self):
        if self.train_iterator is None:
            self.train_iterator = iter(self.train_dataloader)
        try:
            return next(self.train_iterator)
        except StopIteration:
            self.train_iterator = iter(self.train_dataloader)
            return next(self.train_iterator)

    def validation_items(self):
        if isinstance(self.val_envs, dict):
            return list(self.val_envs.items())
        return [(None, self.val_envs)]

    def state_dict(self):
        state = {
            "completed_updates": self.completed_updates,
            "train_resets": self.envs.reset_count,
            "val_resets": {split or "": env.reset_count for split, env in self.validation_items()},
            "paw_use_rng": self.paw_use_rng.bit_generator.state,
        }
        if self.train_dataloader is not None:
            state["train_dataloader"] = self.train_dataloader.state_dict()
        return state

    def restore(self, state, restore_envs=True):
        self.completed_updates = int(state["completed_updates"])
        self.paw_use_rng.bit_generator.state = state["paw_use_rng"]
        if self.train_dataloader is not None:
            self.train_dataloader.load_state_dict(state["train_dataloader"])
            self.train_iterator = None
        if restore_envs:
            data_driven = self.config.env.env_name.lower() == "search"
            if data_driven:
                self.envs.reset_count = int(state["train_resets"])
            else:
                self.envs.restore_progress(state["train_resets"])
            if not self.config.trainer.get("val_seeds", None):
                for split, env in self.validation_items():
                    count = state["val_resets"][split or ""]
                    if data_driven:
                        env.reset_count = int(count)
                    else:
                        env.restore_progress(count)

    def close(self):
        errors = []
        for env in [self.envs, *[env for _, env in self.validation_items()]]:
            try:
                env.close()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]


def _mixed_config_definitions(tasks):
    definitions = []
    for name, task in tasks.items():
        config = task.config
        paw = OmegaConf.to_container(config.actor_rollout_ref.actor.paw, resolve=True)
        # Logging does not change training semantics. Also preserve signatures of
        # checkpoints created before trajectory_logging existed.
        (paw.get("use_weight") or {}).pop("trajectory_logging", None)
        # Missing/disabled selection keeps the historical checkpoint signature.
        if not paw.get("enabled", False) or not paw.get("selector_valid_only", False):
            paw.pop("selector_valid_only", None)
        runtime = dict(task.request_parameters)
        # The coefficient is already in the PAW config below. Keep existing checkpoint signatures.
        runtime.pop("paw_loss_coefficient", None)
        runtime.pop("observation_prediction_enabled", None)
        definitions.append({
            "name": name,
            "env": OmegaConf.to_container(config.env, resolve=True),
            "data": {key: OmegaConf.to_container(config.data, resolve=True)[key] for key in (
                "train_files", "train_batch_size", "val_files", "val_batch_size", "max_prompt_length", "max_response_length",
            )},
            "runtime": runtime,
            "paw": paw,
            "observation_prediction": OmegaConf.to_container(config.actor_rollout_ref.actor.get("observation_prediction", {}), resolve=True),
        })
        if config.algorithm.adv_estimator == "gigpo":
            definitions[-1]["algorithm"] = {
                "adv_estimator": "gigpo",
                "gamma": config.algorithm.gamma,
                "gigpo": OmegaConf.to_container(config.algorithm.gigpo, resolve=True),
            }
        if getattr(task, "train_dataset", None) is not None:
            definitions[-1]["independent_train_data"] = {
                key: config.data.get(key) for key in ("truncation", "shuffle", "seed", "dataloader_num_workers")
            }
        if config.env.env_name.lower() == "search":
            definitions[-1]["invalid_action_penalty_coef"] = float(config.actor_rollout_ref.actor.invalid_action_penalty_coef)
    return definitions


def _mixed_definitions_signature(definitions):
    return hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()


def mixed_config_signature(tasks):
    return _mixed_definitions_signature(_mixed_config_definitions(tasks))


def compatible_mixed_config_signatures(tasks, alfworld_worker_layout=None):
    """Accept historical defaults and an explicitly declared source packing."""
    definitions = _mixed_config_definitions(tasks)
    signatures = _historical_mixed_config_signatures(definitions)
    if alfworld_worker_layout is not None:
        keys = {"envs_per_worker", "val_envs_per_worker"}
        if set(alfworld_worker_layout) != keys or any(
            type(alfworld_worker_layout[key]) is not int or alfworld_worker_layout[key] < 1
            for key in keys
        ):
            raise ValueError("resume_alfworld_worker_layout requires two positive integer worker counts.")
        source = deepcopy(definitions)
        found = False
        for task in source:
            if "alfworld" in task["env"]["env_name"].lower():
                # Packing changes actor placement, not per-environment seeds or progress.
                task["env"]["alfworld"].update(dict(alfworld_worker_layout))
                found = True
        if not found:
            raise ValueError("resume_alfworld_worker_layout requires an ALFWorld task.")
        signatures.add(_mixed_definitions_signature(source))
        signatures.update(_historical_mixed_config_signatures(source))
    return signatures


def _historical_mixed_config_signatures(definitions):
    """Recognize equivalent configurations written by older launchers."""
    signatures = set()
    # Older WebShop environments used the training worker size for validation.
    if all("val_envs_per_worker" in task["env"].get("webshop", {})
           and task["env"]["webshop"]["val_envs_per_worker"] == task["env"]["webshop"].get("envs_per_worker")
           for task in definitions):
        historical = deepcopy(definitions)
        for task in historical:
            del task["env"]["webshop"]["val_envs_per_worker"]
        signatures.add(_mixed_definitions_signature(historical))
    # token_selection_ratio=1.0 preserves the historical full-token behavior;
    # accept checkpoints created before this field was added.
    if all(task["observation_prediction"].get("token_selection_ratio", 1.0) == 1.0 for task in definitions):
        historical = deepcopy(definitions)
        for task in historical:
            task["observation_prediction"].pop("token_selection_ratio", None)
        signatures.add(_mixed_definitions_signature(historical))
    # PAW v4 used the full behavior before ablation_mode was added to the
    # configuration. Accept that historical signature only for the equivalent
    # default mode. Other ablation modes must remain signature-distinct.
    if all((task["paw"].get("use_weight") or {}).get("ablation_mode", "full") == "full"
           for task in definitions):
        historical = deepcopy(definitions)
        for task in historical:
            (task["paw"].get("use_weight") or {}).pop("ablation_mode", None)
        signatures.add(_mixed_definitions_signature(historical))
    if any((task["paw"].get("use_weight") or {}).get("enabled", False) for task in definitions):
        return signatures
    for loss_form, min_segments in (("gce", 1), ("mult", 2)):
        historical = deepcopy(definitions)
        for task in historical:
            use_weight = task["paw"].setdefault("use_weight", {})
            use_weight["loss_form"] = loss_form
            use_weight["min_segments"] = min_segments
        signatures.add(_mixed_definitions_signature(historical))
    return signatures
