"""Teacher-forced token and segment analysis for saved transitions."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .metrics import summarize_groups, summarize_probabilities, token_values
from .segments import key_segment_mask, split_observation, token_segment_ids


def _chat_text(tokenizer, prompt: str, add_generation_prompt: bool = False) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return prompt


def _target_probabilities(model, tokenizer, prompt: str, target: str, device: str, max_length: int = 4096, messages=None):
    """Return target token ids and teacher-forced probabilities."""
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) if messages is not None else _chat_text(tokenizer, prompt, add_generation_prompt=True)
    prefix_ids = tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False, return_tensors="pt")["input_ids"]
    input_ids = torch.cat([prefix_ids, target_ids], dim=1)[:, -max_length:].to(device)
    prefix_len = min(prefix_ids.shape[1], max_length)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, :-1]
    # Target token j is predicted at prefix_len+j-1.  Truncation is avoided in
    # normal ALFWorld prompts, but this keeps the function safe for long text.
    start = max(0, prefix_len - 1)
    target_logits = logits[:, start : start + target_ids.shape[1], :]
    probs = torch.softmax(target_logits.float(), dim=-1)
    target_ids = target_ids[:, : target_logits.shape[1]].to(device)
    values = probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)[0].detach().cpu().tolist()
    return target_ids[0].detach().cpu().tolist(), values


def sequence_probability(model, tokenizer, prompt: str, response: str, device: str) -> float:
    """Probability of a generated response under a chat-templated prompt."""
    prefix = _chat_text(tokenizer, prompt, add_generation_prompt=True)
    prefix_ids = tokenizer(prefix, add_special_tokens=False, return_tensors="pt")["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False, return_tensors="pt")["input_ids"]
    input_ids = torch.cat([prefix_ids, response_ids], dim=1).to(device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, :-1]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    selected = log_probs[:, prefix_ids.shape[1] - 1 :].gather(-1, response_ids.to(device).unsqueeze(-1)).squeeze(-1)
    return float(selected.sum().exp().item())


def analyze_transition(model, tokenizer, row: dict[str, Any], device: str, threshold: float = 0.2):
    target = str(row.get("next_observation", ""))
    prompt = str(row.get("wm_prompt", row.get("prompt", "")))
    if not target or not prompt:
        return None
    messages = [
        {"role": "user", "content": str(row.get("prompt", ""))},
        {"role": "assistant", "content": str(row.get("action", ""))},
        {"role": "user", "content": "Do not think. Directly output the observation."},
    ]
    token_ids, probabilities = _target_probabilities(model, tokenizer, prompt, target, device, messages=messages)
    segments = split_observation(target)
    seg_ids = token_segment_ids(tokenizer, target, segments)
    seg_ids = seg_ids[: len(probabilities)]
    key_mask = key_segment_mask(segments, [row.get("next_action", "")])
    groups = {"ordinary": [], "key": []}
    for index, p in enumerate(probabilities):
        seg_index = seg_ids[index] - 1 if index < len(seg_ids) else -1
        is_key = 0 <= seg_index < len(key_mask) and key_mask[seg_index]
        groups["key" if is_key else "ordinary"].append(p)
    return {
        "model": row.get("model"), "task_index": row.get("task_index"), "step": row.get("step"),
        "task_type": row.get("task_type"), "action": row.get("action"),
        "next_action": row.get("next_action"), "target": target, "segments": segments,
        "segment_key_mask": key_mask, "token_ids": token_ids, "probabilities": probabilities,
        "token_stats": summarize_probabilities(probabilities, threshold),
        "group_stats": summarize_groups(groups, threshold),
        "key_token_count": len(groups["key"]), "ordinary_token_count": len(groups["ordinary"]),
    }


def analyze_file(model, tokenizer, input_path: Path, output_path: Path, device: str, threshold: float = 0.2):
    source_rows = []
    with input_path.open() as handle:
        for line in handle:
            if line.strip():
                source_rows.append(json.loads(line))
    next_actions = {
        (row.get("task_index"), int(row.get("step", 0))): row.get("action", "")
        for row in source_rows
    }
    rows = []
    for item in source_rows:
        item = dict(item)
        item["next_action"] = next_actions.get((item.get("task_index"), int(item.get("step", 0)) + 1), "")
        result = analyze_transition(model, tokenizer, item, device, threshold)
        if result is not None:
            rows.append(result)
    with output_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def analyze_occlusion(model, tokenizer, input_path: Path, output_path: Path, device: str, limit: int = 400):
    """Measure how deleting observation segments changes the chosen action probability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with input_path.open() as source, output_path.open("w") as target:
        for line in source:
            if written >= limit: break
            if not line.strip(): continue
            row = json.loads(line)
            observation = str(row.get("observation", "")); prompt = str(row.get("prompt", "")); action = str(row.get("action", ""))
            segments = split_observation(observation)
            if not prompt or not action or len(segments) < 2: continue
            full = sequence_probability(model, tokenizer, prompt, action, device)
            for index, segment in enumerate(segments):
                shortened = " ".join(s for j, s in enumerate(segments) if j != index)
                occluded_prompt = prompt.replace(observation, shortened, 1)
                if occluded_prompt == prompt: continue
                occluded = sequence_probability(model, tokenizer, occluded_prompt, action, device)
                target.write(json.dumps({"model": row.get("model"), "task_index": row.get("task_index"),
                    "step": row.get("step"), "task_type": row.get("task_type"), "segment_index": index,
                    "segment": segment, "full_probability": full, "occluded_probability": occluded,
                    "probability_delta": full-occluded,
                    "log_probability_delta": float(__import__("math").log(max(full, 1e-12)) - __import__("math").log(max(occluded, 1e-12)))}, ensure_ascii=False) + "\n")
            written += 1
