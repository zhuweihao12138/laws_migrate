"""Ray orchestration; no fit(), long training, or checkpoint writes."""
import itertools
import json
from pathlib import Path

from .progress import emit, heartbeat
from .resources import clean_ray_session, ray_options
from .storage import atomic_json


TASKS = ("alfworld", "webshop")
COMPONENTS = tuple(f"{task}/{component}" for task in TASKS for component in ("grpo", "obs_ce"))


def training_config(spec):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    config_dir = Path(__file__).resolve().parents[2] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name=spec["training_config"])
    for key, value in spec["overrides"].items():
        OmegaConf.update(config, key, value, force_add=True)
    config.actor_rollout_ref.model.path = spec["reference_model"]
    config.data.train_batch_size = spec["goals"]
    config.env.rollout.n = spec["group_size"]
    if spec.get("smoke", False):
        # A wiring check does not need CUDA graph capture/warmup.
        config.actor_rollout_ref.rollout.enforce_eager = True
        for prefix in ("actor_rollout_ref", "env.mixed.tasks.alfworld.actor_rollout_ref", "env.mixed.tasks.webshop.actor_rollout_ref"):
            for suffix, value in (("actor.ppo_mini_batch_size", 16), ("actor.ppo_micro_batch_size_per_gpu", 4),
                                  ("rollout.log_prob_micro_batch_size_per_gpu", 4), ("ref.log_prob_micro_batch_size_per_gpu", 4)):
                OmegaConf.update(config, prefix + "." + suffix, value)
        for task in TASKS:
            OmegaConf.update(config, f"env.mixed.tasks.{task}.env.max_steps", 2)
    OmegaConf.resolve(config)
    if (config.algorithm.adv_estimator != "grpo" or config.algorithm.use_kl_in_reward
            or config.actor_rollout_ref.actor.paw.enabled or not config.actor_rollout_ref.actor.observation_prediction.enabled
            or config.actor_rollout_ref.actor.observation_prediction.loss_coefficient != 1):
        raise ValueError("Protocol is fixed: GRPO + ordinary CE(coef=1), PAW off, no reward KL")
    if config.trainer.n_gpus_per_node != 2 or config.trainer.nnodes != 1:
        raise ValueError("Protocol uses the existing two-rank checkpoints")
    if config.actor_rollout_ref.rollout.free_cache_engine and not config.actor_rollout_ref.rollout.enforce_eager:
        raise ValueError("vLLM requires enforce_eager=True when free_cache_engine=True")
    return config


class DiagnosticRunner:
    def run(self, stage, spec, model):
        from omegaconf import OmegaConf
        from verl.trainer.main_ppo import build_trainer
        from verl.trainer.ppo.mixed_env import resolve_task_configs
        from .worker import DiagnosticWorker
        self.spec, self.model = spec, model
        self.out = Path(spec["output_dir"])
        self.config = training_config(spec)
        self.tasks = resolve_task_configs(self.config)
        OmegaConf.update(self.config, "actor_rollout_ref.diagnostic_cached_only", stage != "collect", force_add=True)
        self.config.trainer.default_local_dir = str(self.out / "unused_checkpoints")
        with heartbeat("model/init", spec["heartbeat_seconds"], model=model):
            self.trainer = build_trainer(self.config, actor_worker_cls=DiagnosticWorker, create_environments=False, show_config=False)
            self.trainer.init_workers()
        atomic_json(self.out / "parts" / model / "training_config.json", OmegaConf.to_container(self.config, resolve=True))
        self.wg = self.trainer.actor_rollout_wg
        checkpoint = Path(spec["models"][model])
        if model != "initial":
            with heartbeat("checkpoint/load", spec["heartbeat_seconds"], model=model):
                self.wg.load_checkpoint(str(checkpoint.resolve()), del_local_after_load=False)
        self.wg.diagnostic_control("seed", seed=spec["seed"])
        if stage == "collect":
            self.collect()
        else:
            states = self.wg.diagnostic_control("begin")
            atomic_json(self.out / "parts" / model / "baseline_state.json", states)
            if stage in {"gradients", "analysis"}:
                self.gradients()
            if stage in {"interventions", "analysis"}:
                self.interventions()
        return dict(model=model, stage=stage, completed=True)

    def call(self, method, data=None, **kwargs):
        with heartbeat(method, self.spec["heartbeat_seconds"], model=self.model,
                       label=data.meta_info.get("diagnostic_label", "") if data is not None else kwargs.get("command", "")):
            result = getattr(self.wg, method)(data, **kwargs) if data is not None else getattr(self.wg, method)(**kwargs)
        if method == "diagnostic_control":
            return result[0]
        return result.non_tensor_batch["diagnostic_result"][0]

    def control(self, command, **kwargs):
        if command in {"statistics", "move"}:
            kwargs.setdefault("threshold", self.spec["zero_norm_threshold"])
        return self.call("diagnostic_control", command=command, **kwargs)

    def collect(self):
        from verl import DataProto
        from verl.trainer.main_ppo import create_rl_dataset
        from verl.trainer.ppo.mixed_env import task_request_parameters
        from verl.utils.dataset.rl_dataset import collate_fn
        from agent_system.multi_turn_rollout import TrajectoryCollector
        from .batches import action_content_masks, check_disjoint, check_groups, save_batch, write_trajectories
        from .environments import create_pool
        for task, config in self.tasks.items():
            compute_batches, probe = [], None
            collect_probe = bool(self.spec.get("collect_probe", True))
            for repeat in range(self.spec["replicates"] + int(collect_probe)):
                is_probe = collect_probe and repeat == self.spec["replicates"]
                name = "probe" if is_probe else f"compute_{repeat:03d}"
                destination = self.out / "batches" / self.model / task / f"{name}.pkl"
                done = destination.with_suffix(".complete.json")
                if self.spec["resume"] and done.exists() and destination.exists():
                    emit("collect/resume", model=self.model, task=task, batch=name)
                    batch = DataProto.load_from_disk(destination)
                else:
                    seed = int(self.spec["seed"]) + (100000 if is_probe else 1000 * repeat)
                    self.wg.diagnostic_control("seed", seed=seed)
                    env = None
                    try:
                        with heartbeat("environment/init", self.spec["heartbeat_seconds"], task=task, batch=name):
                            env = create_pool(task, config, seed=seed, goals=self.spec["goals"],
                                              group_size=self.spec["group_size"], probe=is_probe)
                        dataset = create_rl_dataset(config.data.val_files if is_probe else config.data.train_files,
                                                    config.data, self.trainer.tokenizer, self.trainer.processor)
                        if len(dataset) < self.spec["goals"]:
                            raise ValueError("Placeholder dataset is smaller than the requested goal count")
                        gen = DataProto.from_single_dict(collate_fn([dataset[i] for i in range(self.spec["goals"])]))
                        gen.meta_info.update(task_runtime=task_request_parameters(task, config), temperature=1.0,
                                             multi_turn=config.actor_rollout_ref.rollout.multi_turn.enable,
                                             diagnostic_capture=True, diagnostic_label=f"{self.model}/{task}/{name}")
                        collector = TrajectoryCollector(config, self.trainer.tokenizer, self.trainer.processor)
                        with heartbeat("collect/rollout", self.spec["heartbeat_seconds"], model=self.model, task=task, batch=name):
                            # is_train controls append/grouping, while the pool itself selects held-out goals.
                            batch = collector.multi_turn_loop(gen, self.wg, env, is_train=True)
                        check_groups(batch, self.spec["goals"], self.spec["group_size"])
                        batch = self.prepare(batch, config)
                        action_content_masks(batch, self.trainer.tokenizer)
                        save_batch(destination, batch)
                        write_trajectories(self.out / "trajectories" / self.model / task / f"{name}.jsonl", batch)
                        atomic_json(done, dict(rows=len(batch), seed=seed, goals=self.spec["goals"], group_size=self.spec["group_size"],
                                               probe=is_probe, optimizer_updates=0,
                                               actual_task_ids=sorted(set(map(str, batch.non_tensor_batch["diagnostic_task_id"])))))
                    finally:
                        if env is not None:
                            env.close()
                if is_probe:
                    probe = batch
                else:
                    compute_batches.append(batch)
            atomic_json(self.out / "batches" / self.model / task / "selection.json",
                        check_disjoint(compute_batches, probe))

    def prepare(self, batch, config):
        import torch
        from agent_system.multi_turn_rollout.utils import adjust_batch
        from verl.trainer.ppo.ray_trainer import (_restore_attention, _strip_wm_for_logprob,
                                                apply_invalid_action_penalty, compute_advantage, compute_response_mask)
        from verl.trainer.ppo.reward import compute_reward
        trainer, metrics = self.trainer, {}
        trainer._set_task_mode()
        batch = adjust_batch(config, batch)
        batch.batch["response_mask"] = compute_response_mask(batch)
        trainer._prepare_observation_masks(batch, metrics, paw_enabled=False)
        if config.trainer.balance_batch:
            trainer._balance_batch(batch, metrics)
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        reward, extra = compute_reward(batch, trainer.reward_fn)
        for wg, method in ((self.wg, "compute_log_prob"), (trainer.ref_policy_wg, "compute_ref_log_prob")):
            saved = _strip_wm_for_logprob(batch)
            try:
                with heartbeat(method, self.spec["heartbeat_seconds"], model=self.model):
                    result = getattr(wg, method)(batch)
            finally:
                _restore_attention(batch, saved)
            if "entropys" in result.batch:
                result.batch.pop("entropys")
            batch = batch.union(result)
        batch.batch["token_level_scores"] = reward
        if extra:
            import numpy as np
            batch.non_tensor_batch.update({k: np.array(v) for k, v in extra.items()})
        if config.actor_rollout_ref.actor.use_invalid_action_penalty:
            batch, _ = apply_invalid_action_penalty(batch, config.actor_rollout_ref.actor.invalid_action_penalty_coef)
        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
        return compute_advantage(batch, adv_estimator="grpo", gamma=config.algorithm.gamma, lam=config.algorithm.lam,
                                 num_repeat=1, norm_adv_by_std_in_grpo=True,
                                 multi_turn=config.actor_rollout_ref.rollout.multi_turn.enable, paw_reward_adaptive=False)

    def load_compute(self, task, repeat, layout="native"):
        from verl import DataProto
        from .batches import selected_batch
        batch = DataProto.load_from_disk(self.out / "batches" / self.model / task / f"compute_{repeat:03d}.pkl")
        actor = self.tasks[task].actor_rollout_ref.actor
        mini, micro = int(actor.ppo_mini_batch_size), int(actor.ppo_micro_batch_size_per_gpu)
        if layout == "equal64":
            mini, micro = self.spec["equal_batch_size"], self.spec["equal_micro_batch_size"]
            if self.spec.get("smoke"):
                mini, micro = 16, 4
        selected = selected_batch(batch, mini, micro)
        atomic_json(self.out / "parts" / self.model / f"selection_{repeat:03d}_{task}_{layout}.json",
                    dict(indices=selected.meta_info["selected_indices"], uid=list(map(str, selected.non_tensor_batch["uid"])),
                         traj_uid=list(map(str, selected.non_tensor_batch["traj_uid"])), global_mini=mini, micro=micro))
        return selected

    def measure(self, task, component, repeat, layout="native", cache=True):
        batch = self.load_compute(task, repeat, layout)
        key = f"{task}/{component}"
        batch.meta_info.update(diagnostic_component=component, diagnostic_key=key, diagnostic_cache=cache,
                               diagnostic_zero_threshold=self.spec["zero_norm_threshold"],
                               diagnostic_label=f"{self.model}/repeat{repeat}/{layout}/{key}")
        return self.call("diagnostic_measure", batch)

    def gradients(self):
        for repeat in range(self.spec["replicates"]):
            for layout in self.spec.get("layouts", ("native", "equal64")):
                path = self.out / "parts" / self.model / f"gradients_{repeat:03d}_{layout}.json"
                if self.spec["resume"] and path.exists():
                    emit("gradients/resume", model=self.model, repeat=repeat, layout=layout)
                    continue
                self.control("clear_gradients")
                losses, norms, cosines = {}, [], []
                for key in COMPONENTS:
                    task, component = key.split("/")
                    losses[key] = self.measure(task, component, repeat, layout)
                    for row in self.control("statistics", left=key):
                        norms.append(dict(component=key, **row))
                for left, right in itertools.combinations(COMPONENTS, 2):
                    for row in self.control("statistics", left=left, right=right):
                        cosines.append(dict(left=left, right=right, **row))
                self.control("clear_gradients")
                # KL and entropy are reported separately, not included in the four raw vectors.
                for task in TASKS:
                    for component in ("kl", "entropy"):
                        key = f"{task}/{component}"
                        losses[key] = self.measure(task, component, repeat, layout)
                        norms.extend(dict(component=key, **row) for row in self.control("statistics", left=key))
                        # Principal vectors have been released; retain one auxiliary at a time.
                        self.control("drop_gradient", key=key)
                atomic_json(path, dict(model=self.model, repeat=repeat, layout=layout, losses=losses, norms=norms, cosines=cosines))
        self.control("clear_gradients")

    def scores(self, label):
        from verl import DataProto
        from .batches import action_content_masks
        scores = {}
        for task in TASKS:
            for kind, path in (("own", self.out / "batches" / self.model / task / "probe.pkl"),
                               ("common_success", self.out / "common_probe" / f"{task}.pkl")):
                if not path.exists():
                    scores[f"{kind}/{task}"] = dict(available=False, reason="common_success_probe_missing")
                    continue
                batch = DataProto.load_from_disk(path)
                if batch.meta_info.get("action_mask_version") != 2:
                    action_content_masks(batch, self.trainer.tokenizer)
                batch.meta_info["diagnostic_label"] = f"{label}/score/{kind}/{task}"
                result = self.call("diagnostic_score", batch)
                if kind == "common_success":
                    result = {key: value for key, value in result.items() if key.startswith(("reply_", "action_")) or key == "examples"}
                scores[f"{kind}/{task}"] = dict(available=True, **result)
        return scores

    def interventions(self):
        from .interventions import run_interventions
        run_interventions(self)


def run_models(stage, spec):
    import ray
    from omegaconf import OmegaConf
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    for model in spec["selected_models"]:
        if spec["resume"] and completed_stage(stage, spec, model):
            emit("stage/resume", model=model, stage=stage, status="all_units_complete")
            continue
        config = training_config(spec)
        session_directory = None
        try:
            with heartbeat("ray/init", spec["heartbeat_seconds"], stage=stage, model=model):
                kwargs = OmegaConf.to_container(config.ray_init, resolve=True)
                kwargs["runtime_env"] = OmegaConf.to_container(OmegaConf.merge(get_ppo_ray_runtime_env(), kwargs.get("runtime_env", {})))
                ray.init(**ray_options(kwargs))
                session_directory = ray._private.worker._global_node.get_session_dir_path()
            runner = ray.remote(num_cpus=1)(DiagnosticRunner).remote()
            with heartbeat("stage", spec["heartbeat_seconds"], stage=stage, model=model):
                ray.get(runner.run.remote(stage, spec, model))
        finally:
            with heartbeat("ray/shutdown", spec["heartbeat_seconds"], stage=stage, model=model):
                ray.shutdown()
                clean_ray_session(session_directory)


def completed_stage(stage, spec, model):
    out = Path(spec["output_dir"])
    prefix = out / "parts" / model
    if stage == "collect":
        filenames = ["selection.json"]
        if spec.get("collect_probe", True):
            filenames.extend(["probe.pkl", "probe.complete.json"])
        filenames.extend(name for repeat in range(spec["replicates"]) for name in
                         (f"compute_{repeat:03d}.pkl", f"compute_{repeat:03d}.complete.json"))
        return all((out / "batches" / model / task / filename).exists()
                   for task in TASKS for filename in filenames)
    if stage == "analysis":
        return completed_stage("gradients", spec, model) and completed_stage("interventions", spec, model)
    if stage == "gradients":
        return all((prefix / f"gradients_{repeat:03d}_{layout}.json").exists()
                   for repeat in range(spec["replicates"])
                   for layout in spec.get("layouts", ("native", "equal64")))
    if stage == "interventions":
        branches = [("native", f"{task}-action" + suffix) for task in TASKS for suffix in ("", "+obs")]
        branches += [("equal_norm", key.replace("/", "-")) for key in COMPONENTS]
        return all((prefix / f"intervention_{repeat:03d}_{mode}_{branch}.json").exists()
                   for repeat in range(spec["replicates"]) for mode, branch in branches)
    return False
