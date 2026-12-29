"""Observers around production actor methods, never a second training algorithm."""
import contextlib
import copy
import hashlib
import math
from pathlib import Path

import torch

from diagnostics.observation_interference.gradients import statistics
from diagnostics.observation_interference.state import Snapshot, clone_cpu, rng_state, restore_rng
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.fsdp_workers import ActorRolloutRefWorker


def training_fingerprint(model, optimizer, scheduler):
    """Hash local shards in small pieces, without collecting full parameters."""
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.dtype)).encode())
            flat = value.detach().reshape(-1)
            for part in flat.split(1024 * 1024):
                digest.update(part.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(repr(key).encode())
                add(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        else:
            digest.update(repr(value).encode())
    add(dict(model.named_parameters()))
    add(dict(model.named_buffers()))
    add(optimizer.state_dict())
    add(scheduler.state_dict())
    return digest.hexdigest()


def first_minibatch(data, actor):
    size = int(data.meta_info.get("actor_ppo_mini_batch_size_per_rank", actor.config.ppo_mini_batch_size))
    selected = copy.deepcopy(data[:min(size, len(data))])
    selected.meta_info["actor_ppo_mini_batch_size_per_rank"] = size
    return selected


def measure_components(actor, data, model, optimizer, scheduler=None):
    """Backward native component losses without an optimizer/scheduler step."""
    snapshot = Snapshot(model, optimizer, scheduler, actor)
    original_step = actor._optimizer_step
    original_hook = getattr(actor, "_diagnostic_loss_hook", None)
    captured, result = {}, {}
    observation = bool(actor.config.get("observation_prediction", {}).get("enabled", False))
    try:
        for component in (["grpo", "obs_ce"] if observation else ["grpo"]):
            snapshot.restore(model, optimizer, scheduler, actor)
            actor._diagnostic_loss_hook = lambda parts, *_a, key=component, **_k: parts[key]

            def capture():
                if component in captured:
                    raise RuntimeError("Gradient sample must contain exactly one native minibatch")
                gradient = {name: p.grad.detach().float().cpu().clone() if p.grad is not None
                            else torch.zeros_like(p, device="cpu", dtype=torch.float32)
                            for name, p in model.named_parameters()}
                captured[component] = gradient
                norm = next(r["norm_left"] for r in statistics(gradient) if r["layer"] == "all")
                return torch.tensor(norm if norm is not None else float("nan"),
                                    device=next(model.parameters()).device)

            actor._optimizer_step = capture
            actor.update_policy(copy.deepcopy(data))
            row = next(r for r in statistics(captured[component]) if r["layer"] == "all")
            result[component + "_grad_norm"] = row["norm_left"]
        if observation:
            row = next(r for r in statistics(captured["grpo"], captured["obs_ce"]) if r["layer"] == "all")
            result["grpo_obs_cosine"] = row["cosine"]
            result["gradient_pair_valid"] = row["valid"]
            result["gradient_pair_reason"] = row["reason"]
            result["obs_to_grpo_norm_ratio"] = (
                float(actor.config.observation_prediction.loss_coefficient) * row["norm_right"] / row["norm_left"]
                if row["norm_left"] is not None and row["norm_left"] > 1e-12
                and row["norm_right"] is not None else None)
    finally:
        actor._optimizer_step = original_step
        actor._diagnostic_loss_hook = original_hook
        check = snapshot.restore(model, optimizer, scheduler, actor)
        if not check["restored"]:
            raise RuntimeError(f"Gradient diagnostic changed training state: {check}")
    # Keep only parameter shards needed for the first real update measurement.
    return result, snapshot.parameters


class ActorObserver:
    def __init__(self, actor, model, optimizer, scheduler=None):
        self.actor, self.model, self.optimizer, self.scheduler = actor, model, optimizer, scheduler
        self.detail = {}

    def run(self, data, sample=False):
        actor = self.actor
        native_update, native_step = actor.update_policy, actor._optimizer_step
        sample_data = first_minibatch(data, actor) if sample else None
        metrics, before = measure_components(actor, sample_data, self.model, self.optimizer, self.scheduler) if sample else ({}, None)
        steps = []

        def observed_step():
            norm = native_step()
            number = float(norm)
            factor = min(1., float(actor.config.grad_clip) / (number + 1e-6)) if math.isfinite(number) else None
            steps.append(dict(index=len(steps), preclip_grad_norm=number, clip_factor=factor,
                              successful=math.isfinite(number)))
            if before is not None and len(steps) == 1:
                difference = {name: p.detach().float().cpu() - before[name].float()
                              for name, p in self.model.named_parameters()}
                metrics["sampled_update_norm"] = next(r["norm_left"] for r in statistics(difference) if r["layer"] == "all")
            return norm

        try:
            actor._optimizer_step = observed_step
            # This is the production update_policy, including its loss and accumulation.
            output = native_update(data)
        finally:
            actor._optimizer_step = native_step
        factors = [s["clip_factor"] for s in steps if s["clip_factor"] is not None]
        metrics.update(clip_factor_mean=sum(factors) / len(factors) if factors else None,
                       clip_factor_min=min(factors) if factors else None)
        mini = int(data.meta_info.get("actor_ppo_mini_batch_size_per_rank", actor.config.ppo_mini_batch_size))
        micro = int(data.meta_info.get("task_runtime", {}).get("actor_ppo_micro_batch_size_per_gpu", actor.config.ppo_micro_batch_size_per_gpu))
        self.detail = dict(metrics=metrics, optimizer_steps=steps, rank_rows=len(data),
                           mini_batch_size=mini, micro_batch_size=micro,
                           row_order=list(map(str, data.non_tensor_batch.get("traj_uid", []))),
                           step_indices=list(map(int, data.non_tensor_batch.get("step_idx", []))),
                           sample_rows=len(sample_data) if sample else 0,
                           sample_episode_ids=list(map(str, sample_data.non_tensor_batch.get("traj_uid", []))) if sample else [])
        self.detail["validity"] = {
            key: dict(valid=value is not None,
                      reason="" if value is not None else (
                          metrics.get("gradient_pair_reason", "undefined_gradient_pair")
                          if key in ("grpo_obs_cosine", "obs_to_grpo_norm_ratio")
                          else "nonfinite_or_empty_measurement"))
            for key, value in metrics.items() if key not in ("gradient_pair_valid", "gradient_pair_reason")}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                output["obs_diag/" + key] = [value]
        return output


@contextlib.contextmanager
def scoring_state(model):
    random = rng_state()
    modes = {name: module.training for name, module in model.named_modules()}
    buffers = {name: clone_cpu(buffer) for name, buffer in model.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, buffer in model.named_buffers():
                buffer.copy_(buffers[name])
        for name, module in model.named_modules():
            module.training = modes[name]
        restore_rng(random)


class TrainingDiagnosticWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data):
        actor = self.actor
        native_update = actor.update_policy
        observer = ActorObserver(actor, self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler)
        directory = data.meta_info.get("obs_diag_replay_directory")
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            torch.save(self._random_state(), Path(directory) / f"rank_{self.rank}.pt")
        sample = bool(data.meta_info.get("obs_diag_sample", False))

        def observed_update(data):
            # Restore the original method while measuring native component losses.
            actor.update_policy = native_update
            return observer.run(data, sample=sample)

        try:
            actor.update_policy = observed_update
            output = super().update_actor(data)
            self._obs_diag_detail = observer.detail
            return output
        finally:
            actor.update_policy = native_update

    def _random_state(self):
        manager = getattr(self, "rollout_sharding_manager", None)
        return dict(rng=rng_state(), generation_rng=clone_cpu(getattr(manager, "gen_random_states", None)),
                    modes={name: m.training for name, m in self.actor_module_fsdp.named_modules()})

    def _load_random_state(self, state):
        restore_rng(state["rng"])
        manager = getattr(self, "rollout_sharding_manager", None)
        if manager is not None and state["generation_rng"] is not None:
            manager.gen_random_states = clone_cpu(state["generation_rng"])
        for name, module in self.actor_module_fsdp.named_modules():
            module.training = state["modes"][name]

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def training_diagnostic_state(self, command, **kwargs):
        if command == "detail":
            return getattr(self, "_obs_diag_detail", {})
        if command == "fingerprint":
            return training_fingerprint(self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler)
        if command == "save":
            self._obs_rng = self._random_state()
            return True
        if command == "restore":
            self._load_random_state(self._obs_rng)
            del self._obs_rng
            return True
        if command == "seed":
            import random
            import numpy as np
            seed = int(kwargs["seed"]) + self.rank
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            manager = getattr(self, "rollout_sharding_manager", None)
            if manager is not None:
                manager.gen_random_states = torch.cuda.get_rng_state().clone()
            return True
        if command == "save_initial":
            path = Path(kwargs["directory"])
            path.mkdir(parents=True, exist_ok=True)
            torch.save(dict(random=self._random_state(), optimizer=clone_cpu(self.actor_optimizer.state_dict()),
                            scheduler=clone_cpu(self.actor_lr_scheduler.state_dict()),
                            fingerprint=training_fingerprint(self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler)),
                       path / f"rank_{self.rank}.pt")
            return True
        if command == "load_replay_rng":
            state = torch.load(Path(kwargs["directory"]) / f"rank_{self.rank}.pt", weights_only=False)
            self._load_random_state(state)
            return True
        if command == "load_initial":
            state = torch.load(Path(kwargs["directory"]) / f"rank_{self.rank}.pt", weights_only=False)
            self.actor_optimizer.load_state_dict(state["optimizer"])
            self.actor_lr_scheduler.load_state_dict(state["scheduler"])
            self._load_random_state(state["random"])
            if training_fingerprint(self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler) != state["fingerprint"]:
                raise RuntimeError("Initial model/Adam/scheduler differs from the recorded initialization")
            return True
        raise ValueError(command)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def training_probe_score(self, data):
        model = self.actor_module_fsdp
        device = next(model.parameters()).device
        data = data.to(device)
        data.meta_info.update(micro_batch_size=int(data.meta_info["probe_micro_batch_size"]),
                              temperature=1., use_dynamic_bsz=False)
        with scoring_state(model), self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            try:
                with torch.no_grad():
                    log_probs, _ = self.actor.compute_log_prob(data, calculate_entropy=False)
                mask = data.batch["diagnostic_action_mask"].to(log_probs.device).float()
                sums = -(log_probs.float() * mask).sum(-1)
                counts = mask.sum(-1)
                output = DataProto.from_dict(dict(nll_sum=sums, action_tokens=counts))
                output = self.ulysses_sharding_manager.postprocess_data(output)
                return output.to("cpu")
            finally:
                handle = getattr(model, "_handle", None)
                if handle is not None and self.world_size > 1:
                    handle.reshard(True)
