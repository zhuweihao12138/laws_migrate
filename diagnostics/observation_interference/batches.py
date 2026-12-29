"""Immutable on-policy caches and the actual per-rank optimizer minibatch layout."""
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from verl import DataProto

from .storage import atomic_json


def save_batch(path, batch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    os.close(fd)
    try:
        batch.to("cpu").save_to_disk(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def native_indices(rows, global_mini, world_size=2, mini_index=0):
    if rows % world_size or global_mini % world_size:
        raise ValueError("Unequal DP partition")
    rank_rows, rank_mini = rows // world_size, global_mini // world_size
    if rank_rows < rank_mini:
        raise ValueError(f"Only {rows} step rows; need a full native mini of {global_mini}. Collect more goals.")
    if mini_index >= rank_rows // rank_mini:
        raise ValueError("Selected mini is outside the full per-rank minibatches")
    return [rank * rank_rows + mini_index * rank_mini + i
            for rank in range(world_size) for i in range(rank_mini)]


def selected_batch(batch, global_mini, micro, *, mini_index=0):
    indices = native_indices(len(batch), global_mini, mini_index=mini_index)
    selected = batch.select_idxs(indices)
    selected.meta_info = dict(batch.meta_info)
    selected.meta_info["task_runtime"] = dict(batch.meta_info["task_runtime"],
                                              actor_ppo_mini_batch_size=global_mini,
                                              actor_ppo_micro_batch_size_per_gpu=micro)
    selected.meta_info["selected_indices"] = indices
    return selected


def action_content_masks(batch, tokenizer):
    """Map ORIGINAL generated tokens, including noncanonical BPE tokenizations."""
    responses = batch.batch["responses"].cpu()
    valid = batch.batch["attention_mask"][:, -responses.shape[1]:].bool().cpu()
    if "wm_obs_mask_resp" in batch.batch:
        valid &= ~batch.batch["wm_obs_mask_resp"].bool().cpu()
    masks = torch.zeros_like(responses, dtype=torch.float32)
    reasons = []
    for row in range(len(batch)):
        positions = torch.where(valid[row])[0].tolist()
        ids = responses[row, positions].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        matches = list(re.finditer(r"<action>(.*?)</action>", text, flags=re.DOTALL))
        if len(matches) != 1 or not matches[0].group(1).strip():
            reasons.append("missing_or_ambiguous_action_tag")
            continue
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        start, end = matches[0].span(1)
        if list(encoded["input_ids"]) == ids:
            offsets = encoded["offset_mapping"]
        else:
            # Sampling can produce a valid token sequence whose decode/re-encode
            # changes BPE merges. Prefix decoding maps its actual token boundaries.
            # Unresolved byte fragments are excluded rather than guessed.
            prefixes = [""] + [tokenizer.decode(ids[:i], skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False) for i in range(1, len(ids) + 1)]
            offsets = [(len(a), len(b)) if text.startswith(a) and text.startswith(b) else (-1, -1)
                       for a, b in zip(prefixes, prefixes[1:])]
        for pos, (left, right) in zip(positions, offsets):
            # Exclude tokens straddling an action tag boundary.
            if right > left and left >= start and right <= end:
                masks[row, pos] = 1
        reasons.append("" if masks[row].sum() else "no_whole_action_content_token")
    batch.batch["diagnostic_action_mask"] = masks
    batch.non_tensor_batch["diagnostic_action_parse_reason"] = np.array(reasons, dtype=object)
    batch.meta_info["action_mask_version"] = 2
    return batch


def write_trajectories(path, batch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(batch)):
        fields = {key: values[i] for key, values in batch.non_tensor_batch.items()
                  if key.startswith("diagnostic_") or key in {"uid", "traj_uid", "step_idx", "episode_rewards", "episode_lengths", "is_action_valid"}}
        fields["row"] = i
        fields["action_tokens"] = int(batch.batch["diagnostic_action_mask"][i].sum())
        rows.append(fields)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")
    os.replace(tmp, path)


def check_disjoint(compute_batches, probe):
    def ids(batches):
        return {str(x) for b in batches for x in b.non_tensor_batch["diagnostic_task_id"]}
    train = ids(compute_batches)
    if probe is None:
        if not train or ({"", "None", "null"} & train):
            raise ValueError("Environment did not supply actual compute task IDs")
        return dict(compute_task_ids=sorted(train), probe_task_ids=[], overlap=[])
    heldout = ids([probe])
    if not train or not heldout or ({"", "None", "null"} & (train | heldout)):
        raise ValueError("Environment did not supply actual task IDs")
    overlap = train & heldout
    if overlap:
        raise ValueError(f"Compute/probe tasks overlap: {sorted(overlap)[:5]}")
    return dict(compute_task_ids=sorted(train), probe_task_ids=sorted(heldout), overlap=[])


def check_groups(batch, goals, group_size):
    groups = {}
    for uid, traj, task_id in zip(batch.non_tensor_batch["uid"], batch.non_tensor_batch["traj_uid"],
                                  batch.non_tensor_batch["diagnostic_task_id"]):
        entry = groups.setdefault(str(uid), dict(trajectories=set(), tasks=set()))
        entry["trajectories"].add(str(traj))
        entry["tasks"].add(str(task_id))
    if len(groups) != goals or any(len(g["trajectories"]) != group_size or len(g["tasks"]) != 1 for g in groups.values()):
        raise ValueError("Rollout does not contain the requested complete, single-task GRPO groups")
    if any(g["tasks"] & {"", "None", "null"} for g in groups.values()):
        raise ValueError("Actual environment task ID is missing")
    return dict(groups=len(groups), trajectories=sum(len(g["trajectories"]) for g in groups.values()))


def make_common_probe(out):
    """Only healthy GRPO280 successful trajectories; never relabel failures as success."""
    out = Path(out)
    manifest = {}
    for task in ("alfworld", "webshop"):
        source = out / "batches/grpo280" / task / "probe.pkl"
        if not source.exists():
            manifest[task] = dict(available=False, reason="grpo280_probe_missing")
            continue
        batch = DataProto.load_from_disk(source)
        if batch.meta_info.get("action_mask_version") != 2:
            from transformers import AutoTokenizer
            reference = json.loads((out / "manifest.json").read_text())["config"]["reference_model"]
            action_content_masks(batch, AutoTokenizer.from_pretrained(reference))
        success = batch.non_tensor_batch["diagnostic_success"]
        keep = [i for i in range(len(batch)) if success[i] is True or success[i] == np.bool_(True)]
        if not keep:
            manifest[task] = dict(available=False, reason="no_successful_grpo280_trajectory")
            continue
        # Align to 2 ranks and the real actor micro batch by deterministic duplication.
        selected = batch.select_idxs(keep)
        divisor = 2 * int(batch.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"])
        padded = keep + [keep[i % len(keep)] for i in range((-len(keep)) % divisor)]
        selected = batch.select_idxs(padded)
        selected.batch["diagnostic_nll_weight"] = torch.tensor([1.] * len(keep) + [0.] * (len(padded) - len(keep)))
        save_batch(out / "common_probe" / f"{task}.pkl", selected)
        write_trajectories(out / "common_probe" / f"{task}.jsonl", selected)
        manifest[task] = dict(available=True, original_rows=len(keep), padded_rows=len(padded),
                              source=str(source), note="Alignment copies have zero NLL weight",
                              action_parse_failures=int(sum(bool(x) for x in selected.non_tensor_batch["diagnostic_action_parse_reason"])))
    atomic_json(out / "common_probe/manifest.json", manifest)
    return manifest
