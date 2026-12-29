"""Sample complete PaW rollouts without consuming any training RNG state."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np


def trajectory_log_due(config, task_step):
    if not config.get("enabled", False) or int(config.get("num_trajectories", 4)) <= 0:
        return False
    frequency = int(config.get("every_n_task_updates", 10))
    return (task_step == 1 and config.get("log_first_update", True)) or (
        frequency > 0 and task_step % frequency == 0
    )


def logging_rng(seed, task, step):
    digest = hashlib.sha256(f"{seed}:{task}:{step}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def json_value(value):
    """Convert numpy scalars and unavailable/nonfinite values to strict JSON."""
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sample_trajectories(non_tensor, config, task, task_step):
    """Pick whole trajectories, deduplicating driver padding by (uid, step)."""
    groups = {}
    dedup = non_tensor.get("paw_log_trainer_dedup")
    for row, (uid, step) in enumerate(zip(non_tensor["traj_uid"], non_tensor["step_idx"])):
        steps = groups.setdefault(str(uid), {})
        existing = steps.get(int(step))
        if existing is None or (dedup is not None and dedup[existing] and not dedup[row]):
            steps[int(step)] = row
    rng = logging_rng(config.get("seed", 0), task, task_step)
    remaining = sorted(groups)
    selected = []
    limit = min(max(0, int(config.get("num_trajectories", 4))), len(remaining))

    def pick(candidates, count, category):
        if count <= 0 or not candidates:
            return
        for index in rng.choice(len(candidates), min(count, len(candidates)), replace=False):
            uid = candidates[int(index)]
            remaining.remove(uid)
            selected.append({"uid": uid, "rows": list(groups[uid].values()), "category": category})

    success = non_tensor.get("paw_log_success", [None] * len(non_tensor["traj_uid"]))
    pick(remaining.copy(), min(limit, max(0, int(config.get("num_random", 2)))), "random")
    for wanted, category in ((True, "success"), (False, "unsuccessful")):
        candidates = [uid for uid in remaining if success[next(iter(groups[uid].values()))] is not None
                      and bool(success[next(iter(groups[uid].values()))]) == wanted]
        pick(candidates, min(1, limit - len(selected)), category)
    pick(remaining.copy(), limit - len(selected), "random_fill")
    extra = max(0, int(config.get("extra_anomaly_trajectories", 0)))
    anomaly_flags = ("paw_use_locate_fail", "paw_tgt_align_fail", "paw_seg_truncated")
    anomalies = [uid for uid in remaining if any(
        bool(non_tensor[key][row]) for row in groups[uid].values()
        for key in anomaly_flags if key in non_tensor
    )]
    pick(anomalies, extra, "anomaly")
    for item in selected:
        item["rows"].sort(key=lambda row: int(non_tensor["step_idx"][row]))
    return selected, len(groups)


def prepare_trajectory_samples(batch, config, task, global_step, task_step):
    selected, pool_size = sample_trajectories(batch.non_tensor_batch, config, task, task_step)
    nt = batch.non_tensor_batch

    def value(key, row):
        return nt[key][row] if key in nt else None

    trajectories = []
    for selected_traj in selected:
        rows = selected_traj["rows"]
        first, last = rows[0], rows[-1]
        indices = [int(value("step_idx", row)) for row in rows]
        length = value("episode_lengths", first)
        complete = indices == list(range(int(length))) if length is not None else False
        steps = []
        for row in rows:
            selection = {name: value(key, row) for name, key in (
                ("eligible", "wm_selector_eligible"), ("selector_score", "wm_selector_score"),
                ("selector_threshold", "wm_selector_threshold"), ("selector_kept", "wm_selector_kept"),
                ("rollout_dedup_filtered", "wm_dedup_filter_filtered"),
                ("trainer_dedup_filtered", "paw_log_trainer_dedup"), ("append_keep", "wm_append_keep"),
            )}
            step = {
                "step_idx": int(value("step_idx", row)),
                "observation": value("paw_log_observation", row),
                "next_observation": value("paw_log_next_observation", row),
                "policy_response": value("paw_log_response", row),
                "action": value("paw_action_text", row),
                "done": value("paw_log_done", row),
                "action_valid": value("is_action_valid", row),
                "wm": {"target_source": "environment_next_observation", "selection": selection},
            }
            for name in ("prompt", "input_ids", "output_ids"):
                if f"paw_log_{name}" in nt:
                    step[name] = value(f"paw_log_{name}", row)
            steps.append((row, step))
        trajectories.append({
            "instruction": value("paw_log_instruction", first),
            "episode_reward": value("episode_rewards", first),
            "success": value("paw_log_success", first),
            "length": int(length) if length is not None else len(rows),
            "termination_reason": value("paw_log_termination_reason", last),
            "complete": complete,
            "missing_steps": [i for i in range(int(length or 0)) if i not in indices],
            "sampling_category": selected_traj["category"],
            "steps": steps,
        })
    return {"schema_version": 1, "task": task, "global_step": global_step,
            "sampling": {"candidate_trajectories": pool_size, "seed": config.get("seed", 0),
                         "selected_trajectories": len(trajectories)},
            "trajectories": trajectories}


def finalize_trajectory_samples(pending, batch, diagnostics, reward_max, loss_coefficient):
    mask = batch.batch["world_model_mask"].detach().cpu()
    group_mean = batch.batch.get("wm_ep_group_mean")
    coefficients = ((reward_max - group_mean.detach().float()) / reward_max).clamp(min=0.).cpu().tolist() if (
        reward_max is not None and group_mean is not None
    ) else None
    for trajectory in pending["trajectories"]:
        steps = []
        for row, step in trajectory["steps"]:
            coef = coefficients[row] if coefficients is not None else 1.0
            step["wm"]["training"] = {
                "mask_token_count": int(mask[row].sum().item()),
                "reward_adaptive_coefficient": coef, "loss_coefficient": loss_coefficient,
            }
            step["paw_use"] = diagnostics.get(row, {"status": "unavailable", "segments": []})
            steps.append(step)
        trajectory["steps"] = steps
    return json_value(pending)


def write_json_atomic(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = handle.name
            json.dump(json_value(document), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return path.stat().st_size
