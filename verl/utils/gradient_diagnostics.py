"""Fixed-parameter joint-gradient diagnostics without gathering model gradients."""

import copy
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


CHUNK = 262144
THRESHOLD = 1e-12
TOTAL_COSINE = ("alfworld/total", "webshop/total")
COMPONENT_COSINES = (
    ("alfworld/grpo", "alfworld/obs"),
    ("webshop/grpo", "webshop/obs"),
    ("alfworld/grpo", "webshop/grpo"),
    ("alfworld/obs", "webshop/obs"),
    ("alfworld/grpo", "webshop/obs"),
    ("alfworld/obs", "webshop/grpo"),
)
COSINES = (TOTAL_COSINE, *COMPONENT_COSINES)


def diagnostic_due(config, step):
    start_step = int(config.get("start_step", 1))
    start_step = max(1, start_step)
    return bool(config.get("enabled", False)) and step >= start_step and (
        (step == start_step and config.get("log_first_step", True))
        or step % int(config.get("interval", 10)) == 0
    )


def validate_diagnostics(config, world_size, *, lora=False):
    options = config.get("gradient_diagnostics", {})
    if not options.get("enabled", False):
        return
    fsdp_size = config.get("fsdp_config", {}).get("fsdp_size", -1)
    # Match create_device_mesh: negative sizes and sizes >= world_size use full sharding.
    if (config.get("strategy") != "fsdp" or world_size < 2
            or config.get("ulysses_sequence_parallel_size", 1) != 1
            or config.get("ppo_epochs", 1) != 1 or config.get("use_dynamic_bsz", False)
            or lora
            or (0 <= fsdp_size < world_size)):
        raise ValueError(
            "Gradient diagnostics require multi-rank FSDP1 full sharding (world_size>=2, "
            "fsdp_size<0 or fsdp_size>=world_size), SP=1, PPO epochs=1, static batches "
            f"and no LoRA. Got world_size={world_size}, fsdp_size={fsdp_size}."
        )
    paw = config.get("paw", {})
    use_weight = paw.get("use_weight") or {}
    standard_paw = paw.get("loss_type", "cmae") == "cmae" and not use_weight.get("enabled", False)
    token_level_use = (
        use_weight.get("enabled", False) and use_weight.get("method") in {"v3", "v4"}
        and paw.get("loss_type") == f"use_{use_weight['method']}"
    )
    if paw.get("enabled", False) and not (standard_paw or token_level_use):
        raise ValueError("Gradient diagnostics support standard PAW CMAE and matching PAW use_v3/use_v4 methods.")
    interval = options.get("interval", 10)
    if type(interval) is not int or interval < 1:
        raise ValueError("Gradient diagnostics interval must be a positive integer.")
    start_step = options.get("start_step", 1)
    if type(start_step) is not int or start_step < 1:
        raise ValueError("Gradient diagnostics start_step must be a positive integer.")
    if (not options.get("log_first_step", True)
            or list(options.get("groups", ["all"])) != ["all"]
            or options.get("batch_source", "training_minibatches") != "training_minibatches"
            or options.get("gradient_source", "fixed_parameters") != "fixed_parameters"):
        raise ValueError("Gradient diagnostics require step 1 logging, all parameters and fixed-parameter training minibatches.")


def reduce_scalars(values):
    if not dist.is_available() or not dist.is_initialized():
        return list(values)
    device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return tensor.cpu().tolist()


def rng_state():
    return (random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3]:
        torch.cuda.set_rng_state_all(state[3])


@contextmanager
def preserve_actor(actor):
    """Protect mutable forward state; never copy parameters or optimizer state."""
    model = actor.actor_module
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Diagnostics must start with no pending actor gradients.")
    state = rng_state()
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buffer, buffer.detach().cpu().clone()) for buffer in model.buffers()]
    names = ("_diagnostic_loss_hook", "_diagnostic_no_backward", "_diagnostic_component_only",
             "gradient_accumulation", "_gradient_update_records")
    attributes = {name: getattr(actor, name) for name in names if hasattr(actor, name)}

    def reset_forward():
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        for module, training in modes:
            module.training = training
        restore_rng(state)

    try:
        actor._diagnostic_no_backward = False
        yield reset_forward
    finally:
        actor.actor_optimizer.zero_grad(set_to_none=True)
        reset_forward()
        for name in names:
            if name in attributes:
                setattr(actor, name, attributes[name])
            elif hasattr(actor, name):
                delattr(actor, name)


def gradient_shards(model):
    """Copy each unique trainable shard, excluding FSDP1 trailing shard padding."""
    result, seen = {}, set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        padding = int(getattr(param, "_shard_numel_padded", 0))
        size = param.numel() - padding
        if size < 0:
            raise RuntimeError("Invalid FSDP gradient shard padding")
        if param.grad is None:
            result[name] = torch.zeros(size, dtype=torch.float32)
        else:
            if param.grad.numel() != param.numel():
                raise RuntimeError("Expected local FSDP gradient shards after backward")
            result[name] = param.grad.detach().reshape(-1)[:size].to(device="cpu", dtype=torch.float32, copy=True)
    return result


def local_dot(left, right):
    if left.keys() != right.keys():
        raise RuntimeError("Gradient shard layouts differ")
    total = 0.0
    for name, a in left.items():
        b = right[name]
        if a.shape != b.shape:
            raise RuntimeError("Gradient shard shapes differ")
        for start in range(0, a.numel(), CHUNK):
            total += torch.dot(a[start:start + CHUNK].double(), b[start:start + CHUNK].double()).item()
    return total


def cosine(left, right):
    a2, b2, dot = reduce_scalars([local_dot(left, left), local_dot(right, right), local_dot(left, right)])
    if not all(math.isfinite(x) for x in (a2, b2, dot)):
        return dict(value=None, valid=False, reason="nonfinite_gradient")
    if min(a2, b2) <= THRESHOLD ** 2:
        return dict(value=None, valid=False, reason="zero_gradient")
    return dict(value=max(-1.0, min(1.0, dot / math.sqrt(a2 * b2))), valid=True, reason="")


class Moments:
    """CPU shard means with FP64 scalar Welford updates."""

    def __init__(self):
        self.mean = None
        self.count = 0
        self.m2 = 0.0
        self.norms = []
        self.losses = []
        self.valid = True

    def record(self, square, delta_square, loss):
        self.count += 1
        finite = math.isfinite(square) and math.isfinite(loss)
        self.valid &= finite
        self.norms.append(math.sqrt(square) if finite else None)
        self.losses.append(loss if math.isfinite(loss) else None)
        if self.valid:
            self.m2 += delta_square * (self.count - 1) / self.count

    def summary(self, mean_square=None):
        if not self.valid:
            return dict(valid=False, reason="nonfinite_gradient_or_loss", count=self.count,
                        mean_gradient_norm=None, norm_mean=None, norm_max=None,
                        variance_trace=None, relative_variance=None, loss_mean=None,
                        variance_valid=False, relative_variance_valid=False)
        if mean_square is None:
            mean_square = reduce_scalars([local_dot(self.mean, self.mean)])[0]
        result = dict(valid=True, reason="", count=self.count,
                      mean_gradient_norm=math.sqrt(max(0.0, mean_square)),
                      norm_mean=sum(self.norms) / self.count, norm_max=max(self.norms),
                      loss_mean=sum(self.losses) / self.count,
                      variance_trace=None, relative_variance=None,
                      variance_valid=self.count > 1, relative_variance_valid=False)
        if self.count < 2:
            result["variance_reason"] = "insufficient_minibatches"
            result["relative_variance_reason"] = "insufficient_minibatches"
        else:
            result["variance_trace"] = max(0.0, self.m2 / (self.count - 1))
            if mean_square > THRESHOLD ** 2:
                result["relative_variance"] = result["variance_trace"] / mean_square
                result["relative_variance_valid"] = True
            else:
                result["relative_variance_reason"] = "zero_mean_gradient"
        return result


def projection_retention(x, y, z, scale):
    """Project independently unit-clipped gradients onto the original policy direction."""
    combined_square = x + 2 * scale * z + scale ** 2 * y
    clip_ratio = max(1.0, math.sqrt(x)) / math.sqrt(max(1.0, combined_square))
    return (x + scale * z) / x * clip_ratio


def summarize_geometry(samples, prefix="grad_diag"):
    metrics = {}
    for name, records in samples.items():
        values = [value for value in records if value is not None]
        key = f"{prefix}/{name}"
        metrics[f"{key}/total_count"] = len(records)
        metrics[f"{key}/valid_count"] = len(values)
        if values:
            metrics[f"{key}/median"] = float(np.median(values))
        if name.startswith("joint_obs_over_policy/"):
            above = sum(value > 1 for value in values)
            metrics[f"{key}/gt1_count"] = above
            if values:
                metrics[f"{key}/gt1_fraction"] = above / len(values)
    return metrics


def accumulate_geometry(history, step, summary):
    """Replace retried rounds and pool individual values, including invalid counts."""
    samples = summary.pop("geometry_samples", None)
    if not samples:
        return
    history[step] = samples
    pooled = {}
    for previous in history.values():
        for name, values in previous.items():
            pooled.setdefault(name, []).extend(values)
    metrics = summary["metrics"]
    metrics.update(summarize_geometry(pooled, "grad_diag/cumulative"))
    metrics["grad_diag/cumulative/first_step"] = min(history)
    metrics["grad_diag/cumulative/round_count"] = len(history)


class GradientSession:
    """Accumulate task component statistics over native training minibatches."""

    def __init__(self, obs_by_task, policy_component="grpo", grad_clip=1.0):
        self.obs_by_task = dict(obs_by_task)
        self.policy_component = policy_component
        self.parts_by_task = {task: (policy_component, "obs", "total") if self.obs_by_task[task] else (policy_component, "total")
                              for task in obs_by_task}
        self.moments = {f"{task}/{part}": Moments() for task, parts in self.parts_by_task.items() for part in parts}
        self.ratios = {}
        self.samples = {}
        self.tasks = tuple(obs_by_task)
        self.joint_moments = {}
        self.grad_clip = float(grad_clip)
        self.clipped_mean = {part: {} for part in ("total", policy_component)}
        self.clipped_m2 = dict.fromkeys(self.clipped_mean, 0.0)

    def update_totals(self, gradients, losses):
        detail = {"components": {}, "cosines": {}, "ratios": {}}
        self._record_gradients(gradients, losses, detail, "total")
        return detail

    def _update_clipped(self, gradients, detail, part, keys):
        # Use the global norm before releasing the current CPU shards.
        key = f"joint/{part}" if self.joint_moments else keys[0]
        moment = self.joint_moments[part] if self.joint_moments else self.moments[key]
        if not moment.valid:
            return
        norm = moment.norms[-1]
        scale = self.grad_clip / norm if norm > self.grad_clip else 1.0
        detail["components"][key].update(clip_coef=scale, clipped_norm=norm * scale)
        count = moment.count
        # Accumulate local Welford increments and reduce only at summary time.
        for name, shard in gradients[keys[0]].items():
            if count == 1:
                self.clipped_mean[part][name] = torch.empty_like(shard)
            mean = self.clipped_mean[part][name]
            for start in range(0, shard.numel(), CHUNK):
                sl = slice(start, start + CHUNK)
                block = shard[sl].to(dtype=torch.float64, copy=True)
                for key in keys[1:]:
                    block.add_(gradients[key][name][sl])
                block.mul_(scale / len(keys))
                if count == 1:
                    mean[sl].copy_(block)
                else:
                    block.sub_(mean[sl])
                    self.clipped_m2[part] += torch.dot(block, block).item() * (count - 1) / count
                    mean[sl].add_(block, alpha=1.0 / count)

    def update_components(self, gradients, losses, detail):
        self._record_gradients(gradients, losses, detail, self.policy_component)
        for task, enabled in self.obs_by_task.items():
            if enabled or self.joint_moments:
                self._record_ratio(task, detail)
        return detail

    def summary(self):
        squares = {key: local_dot(moment.mean, moment.mean) for key, moment in self.moments.items()}
        for part in self.joint_moments:
            means = [self.moments[f"{task}/{part}"].mean for task in self.tasks]
            square = 0.0
            for name, value in means[0].items():
                for start in range(0, value.numel(), CHUNK):
                    sl = slice(start, start + CHUNK)
                    combined = sum(mean[name][sl].double() for mean in means) / len(means)
                    square += torch.dot(combined, combined).item()
            squares[f"joint/{part}"] = square
        moments = dict(self.moments)
        moments.update({f"joint/{part}": moment for part, moment in self.joint_moments.items()})
        packed = list(squares.values())
        for part, mean in self.clipped_mean.items():
            packed.extend((local_dot(mean, mean), self.clipped_m2[part]))
        reduced = iter(reduce_scalars(packed))
        result = {key: moments[key].summary(next(reduced)) for key in squares}
        scope = "joint" if self.joint_moments else self.tasks[0]
        for part in self.clipped_mean:
            square, m2 = next(reduced), next(reduced)
            stats = result[f"{scope}/{part}"]
            trace = m2 / (stats["count"] - 1) if stats["variance_valid"] else None
            relative_valid = trace is not None and square > THRESHOLD ** 2
            stats.update(clip_threshold=self.grad_clip,
                         clipped_mean_gradient_norm=math.sqrt(square) if stats["valid"] else None,
                         clipped_variance_trace=trace,
                         clipped_relative_variance=trace / square if relative_valid else None,
                         clipped_relative_variance_valid=relative_valid)
        for task, enabled in self.obs_by_task.items():
            if self.joint_moments and not enabled:
                result[f"{task}/obs"] = dict(valid=False, reason="not_applicable", count=0,
                    mean_gradient_norm=None, norm_mean=None, norm_max=None, variance_trace=None,
                    relative_variance=None, loss_mean=None, variance_valid=False, relative_variance_valid=False)
        return self._summary_metrics(result, next(iter(self.moments.values())).count)

    def _record_ratio(self, task, detail):
        name = f"{task}/obs_over_{self.policy_component}"
        if self.obs_by_task[task]:
            numerator = detail["components"][f"{task}/obs"]["norm"]
            denominator = detail["components"][f"{task}/{self.policy_component}"]["norm"]
            valid = numerator is not None and denominator is not None and denominator > THRESHOLD
            result = dict(value=numerator / denominator if valid else None, valid=valid,
                          reason="" if valid else "zero_or_nonfinite_gradient")
        else:
            result = dict(value=None, valid=False, reason="not_applicable")
        detail["ratios"][name] = result
        self.ratios.setdefault(name, []).append(result)

    def _record_gradients(self, gradients, losses, detail, part):
        # Read all old means before updating any shard for this chunk.
        keys = [f"{task}/{part}" for task in self.tasks]
        obs_keys = []
        if part == self.policy_component:
            obs_keys = [f"{task}/obs" for task in self.tasks if self.obs_by_task[task]]
        moments = {key: self.moments[key] for key in keys + obs_keys}
        for key, moment in moments.items():
            if moment.mean is None:
                moment.mean = {name: torch.zeros_like(value) for name, value in gradients[key].items()}
        joint_key = f"joint/{part}"
        stats = {key: [0.0, 0.0] for key in moments}
        if self.joint_moments:
            stats[joint_key] = [0.0, 0.0]
        wm_square = cross = 0.0
        for name, shard in gradients[keys[0]].items():
            for start in range(0, shard.numel(), CHUNK):
                sl = slice(start, start + CHUNK)
                blocks = {key: gradients[key][name][sl].double() for key in moments}
                combined = blocks[keys[0]]
                if self.joint_moments:
                    combined = sum(blocks[key] for key in keys) / len(keys)
                    old = sum(moments[key].mean[name][sl].double() for key in keys) / len(keys)
                    delta = combined - old
                    stats[joint_key][0] += torch.dot(combined, combined).item()
                    stats[joint_key][1] += torch.dot(delta, delta).item()
                if obs_keys:
                    wm = blocks[obs_keys[0]]
                    if self.joint_moments:
                        wm = sum(blocks[key] for key in obs_keys) / len(keys)
                        wm_square += torch.dot(wm, wm).item()
                    cross += torch.dot(combined, wm).item()
                for key, moment in moments.items():
                    block = blocks[key]
                    target = moment.mean[name][sl]
                    delta = block - target
                    stats[key][0] += torch.dot(block, block).item()
                    stats[key][1] += torch.dot(delta, delta).item()
                    target.add_((delta / (moment.count + 1)).float())

        # A single collective per stage covers moments and projection geometry.
        packed = [value for pair in stats.values() for value in pair]
        reduced = iter(reduce_scalars(packed + ([wm_square, cross] if obs_keys else [])))
        squares = {}
        for key in stats:
            square, delta_square = next(reduced), next(reduced)
            squares[key] = square
            if key == joint_key:
                moment = self.joint_moments[part]
                loss = sum(losses[key] for key in keys) / len(keys)
            else:
                moment = moments[key]
                loss = losses[key]
            moment.record(square, delta_square, loss)
            valid = moment.norms[-1] is not None
            detail["components"][key] = dict(norm=moment.norms[-1], loss=moment.losses[-1],
                                             valid=valid, reason="" if valid else "nonfinite_gradient_or_loss")
        self._update_clipped(gradients, detail, part, keys)
        if obs_keys:
            y, z = next(reduced), next(reduced)
            x = squares[joint_key] if self.joint_moments else squares[keys[0]]
            if not self.joint_moments:
                y = squares[obs_keys[0]]
            self._record_geometry(detail, x, y, z, obs_keys)

    def _record_geometry(self, detail, x, y, z, obs_keys):
        components = detail["components"]
        detail["geometry"] = dict(policy_square=x, obs_square=y, policy_obs_dot=z)
        wm_valid = math.isfinite(y) and all(components[key]["valid"] for key in obs_keys)
        policy_valid = all(components[f"{task}/{self.policy_component}"]["valid"] for task in self.tasks)
        joint_valid = policy_valid and math.isfinite(x) and x > THRESHOLD ** 2

        def record(section, name, value, reason):
            self.samples.setdefault(name, []).append(value)
            detail.setdefault(section, {})[name] = dict(value=value, valid=value is not None,
                                                        reason="" if value is not None else reason)

        if self.joint_moments:
            denominators = {}
            for task in self.tasks:
                norm = components[f"{task}/{self.policy_component}"]["norm"]
                denominators[task] = norm / len(self.tasks) if norm is not None and norm > THRESHOLD else None
            denominators["joint"] = math.sqrt(x) if joint_valid else None
            for scope, denominator in denominators.items():
                value = math.sqrt(y) / denominator if wm_valid and denominator else None
                record("ratios", f"joint_obs_over_policy/{scope}", value,
                       "invalid_policy_gradient" if wm_valid else "invalid_obs_gradient")
        for variant, scale in (("actual", 1.0), ("rescaled_0_2", 0.2)):
            value = pre_clip = None
            if joint_valid and wm_valid and math.isfinite(z):
                pre_clip = (x + scale * z) / x
                value = projection_retention(x, y, z, scale)
            record("projections", f"projection_retention/pre_clip_{variant}", pre_clip,
                   "zero_policy_or_nonfinite_gradient")
            record("projections", f"projection_retention/{variant}", value, "zero_policy_or_nonfinite_gradient")

    def _summary_metrics(self, result, count):
        metrics = {"grad_diag/K": count}
        for key, values in result.items():
            for name, value in values.items():
                if isinstance(value, (float, int, bool)) and math.isfinite(value):
                    metrics[f"grad_diag/{key}/{name}"] = value
        aggregates = {}
        for key, records in self.ratios.items():
            values = [record["value"] for record in records if record["valid"]]
            aggregate = dict(value=sum(values) / len(values) if values else None,
                             valid=bool(values), valid_count=len(values), count=len(records))
            if not values and all(record["reason"] == "not_applicable" for record in records):
                aggregate["reason"] = "not_applicable"
            aggregates[f"norm_ratio/{key}"] = aggregate
            prefix = f"grad_diag/norm_ratio/{key}"
            metrics[prefix + "/valid_count"] = len(values)
            metrics[prefix + "/valid"] = bool(values)
            if values:
                metrics[prefix] = aggregate["value"]
        metrics.update(summarize_geometry(self.samples))
        return dict(components=result, comparisons=aggregates, metrics=metrics, geometry_samples=self.samples)


class JointGradientSession(GradientSession):
    """One fixed-parameter round; current-pair gradients are owned by the caller."""

    def __init__(self, observation, policy_component="grpo", grad_clip=1.0):
        tasks = ("alfworld", "webshop") if isinstance(observation, bool) else tuple(observation)
        super().__init__(dict.fromkeys(tasks, observation) if isinstance(observation, bool) else observation,
                         policy_component, grad_clip)
        if len(tasks) < 2:
            raise ValueError("Joint gradient diagnostics require at least two tasks.")
        self.joint_moments = {part: Moments() for part in (policy_component, "total")}

    def update(self, gradients, losses):
        """Update from an already materialized group."""
        totals = {f"{task}/total": gradients[f"{task}/total"] for task in self.tasks}
        detail = self.update_totals(totals, losses)
        return self.update_components({key: grad for key, grad in gradients.items() if key not in totals}, losses, detail)


def measure_pair(actor, alfworld, webshop, session, *additional):
    """Replay native loss/backward paths and restore all mutable forward state."""
    return _measure_minibatch(actor, tuple(zip(session.tasks, (alfworld, webshop, *additional), strict=True)), session)


def measure_single_batch(actor, data, task, observation):
    session = GradientSession({task: observation}, grad_clip=actor.config.get("grad_clip", 1.0))
    size = int(data.meta_info.get("actor_ppo_mini_batch_size_per_rank", actor.config.ppo_mini_batch_size))
    details = []
    for start in range(0, len(data), size):
        minibatch = data.slice(start, start + size)
        minibatch.meta_info = dict(data.meta_info)
        details.append(_measure_minibatch(actor, ((task, minibatch),), session))
    return details, session.summary()


def _measure_minibatch(actor, batches, session):
    losses, metadata = {}, {}
    paw = actor.config.get("paw", {})
    paw_enabled = bool(paw.get("enabled", False))
    coefficient_metric = "actor/paw_loss_coefficient" if paw_enabled else "actor/observation_loss_coefficient"
    for task, batch in batches:
        metadata[task] = dict(rows_per_rank=len(batch),
                              loss_agg_mode=actor.config.loss_agg_mode,
                              entropy_coefficient=float(batch.meta_info.get("task_runtime", {}).get("entropy_coeff", actor.config.entropy_coeff)),
                              kl_coefficient=float(actor.config.kl_loss_coef) if actor.config.use_kl_loss else 0.0,
                              micro_batch_size=batch.meta_info.get("task_runtime", {}).get(
                                  "actor_ppo_micro_batch_size_per_gpu", actor.config.ppo_micro_batch_size_per_gpu),
                              observation_prediction_enabled=session.obs_by_task[task])
        batch.meta_info["actor_ppo_mini_batch_size_per_rank"] = len(batch)

    def replay(*, totals):
        gradients = {}
        for task, batch in batches:
            observation = session.obs_by_task[task]
            for component in session.parts_by_task[task]:
                if (component == "total") != totals:
                    continue
                reset_forward()
                loss_sum, action_tokens, obs_tokens = 0.0, 0.0, 0.0

                def hook(components, micro_data, scale, *, log_prob, response_mask):
                    nonlocal loss_sum, action_tokens, obs_tokens
                    # The actor hook exposes the policy loss under its historical "grpo" key.
                    loss_key = {session.policy_component: "grpo", "obs": "obs_scaled"}.get(component, component)
                    loss = components[loss_key]
                    loss_sum += float(loss.detach()) * scale
                    action_tokens += float(response_mask.sum())
                    if "world_model_mask" in micro_data:
                        obs_tokens += float(micro_data["world_model_mask"][:, 1:].sum())
                    return loss

                actor._diagnostic_loss_hook = hook
                actor._diagnostic_component_only = not totals
                metrics = actor.update_policy(batch, optimizer_step=False, zero_grad=True, loss_scale=1.0)
                gradients[f"{task}/{component}"] = gradient_shards(actor.actor_module)
                world = dist.get_world_size() if dist.is_initialized() else 1
                loss_sum, action_tokens, obs_tokens = reduce_scalars([loss_sum, action_tokens, obs_tokens])
                losses[f"{task}/{component}"] = loss_sum / world
                metadata[task].update(rows_global=len(batch) * world, action_tokens=action_tokens)
                if observation or len(batches) > 1:
                    metadata[task].update(
                        obs_tokens=obs_tokens, obs_supervision_valid=obs_tokens > 0,
                        obs_loss_type=(paw.get("loss_type", "cmae") if paw_enabled else "ce") if observation else None,
                        obs_loss_coefficient=metrics[coefficient_metric][0] if observation else 0.0,
                    )
                actor.actor_optimizer.zero_grad(set_to_none=True)
        return gradients

    with preserve_actor(actor) as reset_forward:
        # Only scalar results from the totals survive into the component replays.
        detail = session.update_totals(replay(totals=True), losses)
        session.update_components(replay(totals=False), losses, detail)
    detail["tasks"] = metadata
    return detail


def append_jsonl(path, record):
    """Write strict JSON; undefined or nonfinite scalar values become null."""
    def clean(value):
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(item) for item in value]
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(clean(record), ensure_ascii=False, allow_nan=False) + "\n")


def summarize_updates(records, task="joint"):
    finite = [row for row in records if row.get("successful", False)]
    result = {
        f"grad_update/{task}/successful_updates": len(finite),
        f"grad_update/{task}/skipped_updates": sum(bool(row.get("skipped", False)) for row in records),
        f"grad_update/{task}/clip_stats_valid": bool(finite),
    }
    if finite:
        result.update({
            f"grad_update/{task}/clip_rate": sum(row["clipped"] for row in finite) / len(finite),
            f"grad_update/{task}/clip_coef_mean": sum(row["clip_coef"] for row in finite) / len(finite),
            f"grad_update/{task}/clip_coef_min": min(row["clip_coef"] for row in finite),
        })
    return result
