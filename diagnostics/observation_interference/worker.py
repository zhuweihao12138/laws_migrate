"""FSDP1 worker with explicit, reversible offline diagnostic RPCs."""
import copy
import math

import numpy as np
import torch
import torch.distributed as dist

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from .gradients import delta_norm, move_equal_norm, reduce_values, statistics
from .progress import emit
from .state import Snapshot


class DiagnosticWorker(ActorRolloutRefWorker):
    def _build_rollout(self, *args, **kwargs):
        if self.config.get("diagnostic_cached_only", False):
            emit("rollout/skipped", reason="analysis_uses_cached_tokens_only", rank=self.rank)
            return None, None
        return super()._build_rollout(*args, **kwargs)

    def _restore(self):
        check = self._diagnostic_snapshot.restore(self.actor_module_fsdp, self.actor_optimizer,
                                                  self.actor_lr_scheduler, self.actor)
        failed = reduce_values([0 if check["restored"] else 1])[0]
        if failed:
            raise RuntimeError(f"Diagnostic state restoration failed: {check}")
        return check

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def diagnostic_control(self, command, **kwargs):
        if command == "seed":
            import random
            seed = int(kwargs["seed"]) + self.rank
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            manager = getattr(self, "rollout_sharding_manager", None)
            if getattr(manager, "gen_random_states", None) is not None:
                manager.gen_random_states = torch.cuda.get_rng_state().clone()
            return dict(seed=seed)
        if command == "begin":
            config = self.config.actor
            if (config.strategy != "fsdp" or self.ulysses_sequence_parallel_size != 1
                    or config.use_dynamic_bsz or config.ppo_epochs != 1
                    or int(config.fsdp_config.fsdp_size) not in {-1, self.world_size}
                    or self._is_offload_param or self._is_offload_optimizer or self._is_lora):
                raise ValueError("Diagnostics require FSDP1 full sharding across both ranks, SP=1, one PPO epoch, static batches, no offload/LoRA.")
            if config.paw.enabled or not config.observation_prediction.enabled:
                raise ValueError("Diagnostics require ordinary observation CE and PAW disabled")
            self._diagnostic_gradients = {}
            self._diagnostic_snapshot = Snapshot(self.actor_module_fsdp, self.actor_optimizer,
                                                  self.actor_lr_scheduler, self.actor)
            dtypes = sorted({str(p.dtype) for p in self.actor_module_fsdp.parameters()})
            return dict(lr=[g["lr"] for g in self.actor_optimizer.param_groups],
                        adam_state_entries=len(self.actor_optimizer.state), parameter_dtypes=dtypes,
                        scheduler=copy.deepcopy(self.actor_lr_scheduler.state_dict()))
        if command == "restore":
            return self._restore()
        if command == "clear_gradients":
            self._diagnostic_gradients.clear()
            return True
        if command == "drop_gradient":
            self._diagnostic_gradients.pop(kwargs["key"], None)
            return True
        if command == "statistics":
            left, right = kwargs["left"], kwargs.get("right", kwargs["left"])
            return statistics(self._diagnostic_gradients[left], self._diagnostic_gradients[right], kwargs.get("threshold", 1e-12))
        if command == "move":
            self._restore()
            result = move_equal_norm(self.actor_module_fsdp,
                                     self._diagnostic_gradients[kwargs["direction"]], kwargs["radius"], kwargs.get("threshold", 1e-12))
            realized = delta_norm(self.actor_module_fsdp, self._diagnostic_snapshot)
            result["realized_norm"] = realized
            result["relative_error"] = abs(realized - kwargs["radius"]) / kwargs["radius"] if kwargs["radius"] > 0 else None
            if result["valid"] and result["relative_error"] > kwargs.get("tolerance", .01):
                result.update(valid=False, reason="realized_norm_mismatch")
            return result
        raise ValueError(command)

    def _native_pass(self, data, component="total", step=False, score=False):
        """Intercept only the choice of loss and step; all math remains in update_policy."""
        actor = self.actor
        learning_rates = [float(group["lr"]) for group in self.actor_optimizer.param_groups]
        old_step = actor._optimizer_step
        old_hook = getattr(actor, "_diagnostic_loss_hook", None)
        old_no_backward = getattr(actor, "_diagnostic_no_backward", False)
        values, steps, examples = {}, [], []
        offset = 0
        action_mask = data.batch.get("diagnostic_action_mask")
        row_weight = data.batch.get("diagnostic_nll_weight")
        global_rows = len(data) * self.world_size
        data.meta_info["actor_ppo_mini_batch_size_per_rank"] = len(data)
        micro = int(data.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"])
        if len(data) % micro:
            raise ValueError("Diagnostic input must consist of full per-rank micro batches")

        def hook(components, micro_data, scale, *, log_prob, response_mask):
            nonlocal offset
            offset += len(micro_data["responses"])
            if self.rank == 0:
                emit("worker/microbatch", label=data.meta_info.get("diagnostic_label", component),
                     rows_per_rank=f"{offset}/{len(data)}", global_rows=global_rows)
            for key, loss in components.items():
                values[key] = values.get(key, 0.) + float(loss.detach()) * scale
            for key, count in (
                ("action_supervised_tokens", response_mask.sum()),
                ("observation_supervised_tokens", micro_data["world_model_mask"][:, 1:].sum()),
                ("nonzero_advantage_action_tokens", ((micro_data["advantages"].abs() > 1e-12) & response_mask.bool()).sum()),
            ):
                values[key] = values.get(key, 0.) + float(count)
            if score:
                logp = log_prob.detach().float()
                full_mask = response_mask.float()
                if row_weight is not None:
                    full_mask = full_mask * row_weight[offset - len(logp):offset].to(logp.device).view(-1, 1)
                values["reply_nll_sum"] = values.get("reply_nll_sum", 0.) - float((logp * full_mask).sum())
                values["reply_tokens"] = values.get("reply_tokens", 0.) + float(full_mask.sum())
                if action_mask is not None:
                    mask = action_mask[offset - len(logp):offset].to(logp.device).float() * full_mask
                    values["action_nll_sum"] = values.get("action_nll_sum", 0.) - float((logp * mask).sum())
                    values["action_tokens"] = values.get("action_tokens", 0.) + float(mask.sum())
                    for j in range(len(logp)):
                        row = offset - len(logp) + j
                        count = float(mask[j].sum())
                        nll = -float((logp[j] * mask[j]).sum()) / count if count else None
                        examples.append(dict(row_per_rank=row, rank=self.rank,
                                             traj_uid=str(data.non_tensor_batch.get("traj_uid", [""] * len(data))[row]),
                                             action_tokens=count,
                                             action_nll=nll if nll is not None and math.isfinite(nll) else None))
            return components[component]

        def optimizer_step():
            if score:
                norm = torch.zeros((), device=next(self.actor_module_fsdp.parameters()).device)
            elif step:
                norm = old_step()
            else:
                self._captured_gradient = {k: p.grad.detach().float().cpu().clone() if p.grad is not None
                                            else torch.zeros_like(p, device="cpu", dtype=torch.float32)
                                            for k, p in self.actor_module_fsdp.named_parameters()}
                norm_value = next(row["norm_left"] for row in statistics(self._captured_gradient) if row["layer"] == "all")
                norm = torch.tensor(norm_value if norm_value is not None else float("nan"), device=next(self.actor_module_fsdp.parameters()).device)
            steps.append(float(norm))
            return norm

        try:
            actor._optimizer_step = optimizer_step
            actor._diagnostic_loss_hook = hook
            actor._diagnostic_no_backward = score
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data)
                with torch.no_grad() if score else torch.enable_grad():
                    metrics = actor.update_policy(data)
            if len(steps) != 1 or metrics["actor/optimizer_step_attempts"] != 1:
                raise RuntimeError("Diagnostic branch attempted more than one optimizer step")
            if step and math.isfinite(steps[0]) and metrics["actor/optimizer_updates"] != 1:
                raise RuntimeError("Finite native diagnostic step did not report one optimizer update")
            if step:
                # The original worker advances the scheduler once per update_actor RPC.
                self.actor_lr_scheduler.step()
            reduced = reduce_values([values[k] for k in sorted(values)])
            values = {k: v if k.endswith(("_sum", "_tokens")) else v / self.world_size
                      for k, v in zip(sorted(values), reduced)}
            for prefix in ("reply", "action"):
                count = values.get(prefix + "_tokens", 0.)
                values[prefix + "_nll"] = values.get(prefix + "_nll_sum", 0.) / count if count > 0 else None
            values.update(optimizer_step_attempts=len(steps), optimizer_updates=int(step and math.isfinite(steps[0])),
                          preclip_grad_norm=steps[0] if math.isfinite(steps[0]) else None)
            values["learning_rates"] = learning_rates
            if step:
                values["clip_factor"] = min(1., float(actor.config.grad_clip) / (steps[0] + 1e-6)) if math.isfinite(steps[0]) else None
                values["delta_norm"] = delta_norm(self.actor_module_fsdp, self._diagnostic_snapshot)
                values["valid"] = values["optimizer_updates"] == 1 and values["delta_norm"] is not None
                values["reason"] = "" if values["valid"] else ("nonfinite_gradient_no_optimizer_update"
                                     if values["optimizer_updates"] == 0 else "nonfinite_parameter_delta")
            if score:
                gathered = [None] * self.world_size
                dist.all_gather_object(gathered, examples)
                values["examples"] = [item for rank_rows in gathered for item in rank_rows]
            nonfinite = [k for k, v in values.items() if isinstance(v, float) and not math.isfinite(v)]
            for key in nonfinite:
                values[key] = None
            values["nonfinite_fields"] = nonfinite
            return values
        finally:
            actor._optimizer_step = old_step
            actor._diagnostic_loss_hook = old_hook
            actor._diagnostic_no_backward = old_no_backward
            self.actor_optimizer.zero_grad(set_to_none=True)
            if score and self.world_size > 1:
                # FSDP1 retains the root full parameter after a forward without backward.
                handle = getattr(self.actor_module_fsdp, "_handle", None)
                if handle is not None:
                    handle.reshard(True)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def diagnostic_measure(self, data):
        self._restore()
        result = None
        try:
            result = self._native_pass(data, component=data.meta_info["diagnostic_component"])
            norm = result["preclip_grad_norm"]
            threshold = data.meta_info.get("diagnostic_zero_threshold", 1e-12)
            result["valid"] = norm is not None and norm > threshold
            result["reason"] = "" if result["valid"] else "zero_gradient"
            if norm is None:
                result["reason"] = "nonfinite_gradient"
            elif not result["valid"] and data.meta_info["diagnostic_component"] == "grpo" and result["nonzero_advantage_action_tokens"] == 0:
                result["reason"] = "all_zero_action_advantages"
            elif not result["valid"] and data.meta_info["diagnostic_component"] == "obs_ce" and result["observation_supervised_tokens"] == 0:
                result["reason"] = "empty_observation_supervision"
            if data.meta_info.get("diagnostic_cache", True):
                self._diagnostic_gradients[data.meta_info["diagnostic_key"]] = self._captured_gradient
            del self._captured_gradient
        finally:
            check = self._restore()
        return DataProto.from_dict(non_tensors={"diagnostic_result": np.array([dict(values=result, restore=check)], dtype=object)})

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def diagnostic_step(self, data):
        self._restore()
        # The driver scores before calling restore, then restore is checked explicitly.
        # If the step itself throws, do not leave a partially updated worker alive.
        try:
            self.actor.config.observation_prediction.loss_coefficient = float(data.meta_info["diagnostic_obs_coef"])
            result = self._native_pass(data, step=True)
            return DataProto.from_dict(non_tensors={"diagnostic_result": np.array([result], dtype=object)})
        except BaseException:
            self._restore()
            raise

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def diagnostic_score(self, data):
        # Preserve the current intervention, its RNG, modes and optimizer state during scoring.
        current = Snapshot(self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler, self.actor)
        try:
            result = self._native_pass(data, score=True)
            return DataProto.from_dict(non_tensors={"diagnostic_result": np.array([result], dtype=object)})
        finally:
            check = current.restore(self.actor_module_fsdp, self.actor_optimizer, self.actor_lr_scheduler, self.actor)
            if reduce_values([0 if check["restored"] else 1])[0]:
                raise RuntimeError(f"Probe scoring changed intervention state: {check}")
