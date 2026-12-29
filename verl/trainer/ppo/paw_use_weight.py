# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PaW use-weighted world-model loss (V1): "learn more persistently what the next step reads".

Row t predicts o_{t+1}. The policy reads o_{t+1} as the current observation of
row t+1 and as the latest history observation of row t+2. The attention mass
that those rows' responses put on each segment of o_{t+1} is ranked within the
observation (r in [0, 1]) and turned into a per-token value on the WM target:

- ``loss_form="mult"``: CMAE weight ``w = 1 + beta * w_amp * (2 r - 1)``, later
  normalised in the loss so the PaW gradient budget is unchanged (w = 1 is PaW);
- ``loss_form="gce"`` (V1): GCE exponent ``q = 1 - (1 - q_min) * beta * r``; q = 1 is PaW.
"""

from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from agent_system.multi_turn_rollout.paw_obs_segments import SEG_TEXT_SEP, extract_entities
from verl.trainer.ppo.core_algos import normalize_wm_token_weight

WEIGHT_MODES = ("attention", "uniform", "shuffle", "reverse")
LOSS_FORMS = ("mult", "gce")
MASS_NORMS = ("token", "sum")
V4_ABLATION_MODES = ("full", "observation", "token", "global_token", "random")


@torch.no_grad()
def compute_paw_token_use(
    source_mass: torch.Tensor,
    source_slot: torch.Tensor,
    source_token_idx: torch.Tensor,
    target_token_idx: torch.Tensor,
    target_mask: torch.Tensor,
    query_valid: torch.Tensor,
    traj_uid,
    step_idx,
    future_action_count: int = 3,
    source_token_maps=None,
    method="v3",
    ablation_mode="full",
):
    """Average valid future reads before filtering; unavailable reads never dilute the mean."""
    if future_action_count not in (1, 2, 3):
        raise ValueError("future_action_count must be 1, 2, or 3.")
    if method == "v4" and ablation_mode not in V4_ABLATION_MODES:
        raise ValueError(f"v4 ablation_mode must be one of {V4_ABLATION_MODES}.")
    mass = source_mass.detach().float().cpu()
    slots, indices = source_slot.long().cpu(), source_token_idx.long().cpu()
    target = target_token_idx.long().cpu()
    mask = target_mask.bool().cpu()
    query_valid = query_valid.bool().cpu()
    bs, prompt_len = slots.shape
    if indices.shape != slots.shape or mass.ndim != 2 or mass.size(0) != bs or mass.size(1) < prompt_len:
        raise ValueError("v3 source attention, slots, and token indices have incompatible shapes.")
    if target.shape != mask.shape or target.size(0) != bs or query_valid.shape != (bs,):
        raise ValueError("v3 target mask, token indices, and query validity have incompatible shapes.")
    if len(traj_uid) != bs or len(step_idx) != bs:
        raise ValueError("v3 trajectory metadata must have one entry per row.")
    rows = {}
    for i in range(bs):
        # Batch padding may copy rows. A copied reader is not another future action.
        rows.setdefault((traj_uid[i], int(step_idx[i])), i)
    token_use = torch.zeros_like(target, dtype=torch.float32)
    # Negative marks a missing read. A valid read with zero mass counts in the mean.
    row_mass = torch.full((bs,), -1.0)
    masses, sizes, read_counts = [], [], []
    all_use = []
    row_attentions = [None] * bs
    global_mean = torch.tensor(0.0)
    invalid_targets = invalid_reads = no_query_reads = 0
    for i in range(bs):
        positions = ((target[i] >= 0) & mask[i]).nonzero(as_tuple=True)[0]
        if not positions.numel():
            continue
        ids = target[i, positions]
        n = ids.numel()
        if not torch.equal(ids, torch.arange(n)):
            invalid_targets += 1
            continue
        reads = []
        for distance in range(1, future_action_count + 1):
            reader = rows.get((traj_uid[i], int(step_idx[i]) + distance))
            if reader is None:
                continue
            if not query_valid[reader]:
                no_query_reads += 1
                continue
            values = torch.zeros(n)
            if source_token_maps is not None:
                mapping = source_token_maps[reader].get(distance)
                if mapping is None or mapping['token_count'] != n:
                    invalid_reads += 1
                    continue
                source_positions = torch.tensor(mapping['positions'], dtype=torch.long)
                source_ids = torch.tensor(mapping['token_indices'], dtype=torch.long)
                weights = torch.tensor(mapping['weights'], dtype=torch.float32)
                values.index_add_(0, source_ids, mass[reader, source_positions] * weights)
            else:
                source_positions = (slots[reader] == distance).nonzero(as_tuple=True)[0]
                source_ids = indices[reader, source_positions]
                if source_ids.numel() != n or not torch.equal(source_ids.sort().values, torch.arange(n)):
                    invalid_reads += 1
                    continue
                values[source_ids] = mass[reader, source_positions]
            if not torch.isfinite(values).all() or (values < 0).any():
                raise ValueError("v3 attention contains non-finite or negative values.")
            reads.append(values)
        if reads:
            attention = torch.stack(reads).mean(dim=0)
            row_attentions[i] = (i, positions, attention)
            total_mass = attention.sum()
            row_mass[i] = total_mass
            if method == "v4":
                use = torch.zeros_like(attention)
                above_mean = attention > total_mass / n
                use[above_mean] = total_mass * (1 - (total_mass / n) / attention[above_mean])
            else:
                use = total_mass * n * (attention - total_mass / n).clamp_min(0.0)
        else:
            total_mass = torch.tensor(0.0)
            use = torch.zeros(n)
        token_use[i, positions] = use
        masses.append(float(total_mass))
        sizes.append(n)
        read_counts.append(len(reads))
        all_use.append(use)
    # Random uses full LAWS until the task minibatches have been formed.
    if method == "v4" and ablation_mode in ("observation", "token", "global_token"):
        valid_masses = row_mass[row_mass >= 0]
        mean_mass = valid_masses.mean() if valid_masses.numel() else torch.tensor(0.0)
        attention_values = [item[2].mean() for item in row_attentions if item is not None]
        global_mean = torch.stack(attention_values).mean() if attention_values else torch.tensor(0.0)
        token_use.zero_()
        for row_index, positions, attention in (item for item in row_attentions if item is not None):
            if ablation_mode == "observation":
                row_factor = attention.sum() / mean_mass - 1.0 if mean_mass > 0 else attention.new_tensor(0.0)
                use = torch.full_like(attention, torch.clamp(row_factor, min=0.0) * mean_mass)
            elif ablation_mode == "token":
                local_mean = attention.mean()
                factor = torch.clamp(1.0 - local_mean / attention, min=0.0) if attention.numel() else attention
                use = mean_mass * factor
            else:
                factor = torch.clamp(1.0 - global_mean / attention, min=0.0) if global_mean > 0 else torch.zeros_like(attention)
                use = mean_mass * factor
            token_use[row_index, positions] = use
        all_use = [token_use[row_index, positions] for row_index, positions, _ in
                   (item for item in row_attentions if item is not None)]
        values = token_use[mask] if mask.any() else torch.zeros(0)
    else:
        values = torch.cat(all_use) if all_use else torch.zeros(0)
    metrics = {
        "paw_use_v3/token_positive_ratio": float((values > 0).float().mean()) if values.numel() else 0.0,
        "paw_use_v3/observation_count": len(sizes),
        "paw_use_v3/observation_positive_ratio": float(np.mean([bool((u > 0).any()) for u in all_use])) if all_use else 0.0,
        "paw_use_v3/obs_attention_mass_mean": float(np.mean(masses)) if masses else 0.0,
        "paw_use_v3/obs_token_count_mean": float(np.mean(sizes)) if sizes else 0.0,
        "paw_use_v3/future_reads_mean": float(np.mean(read_counts)) if read_counts else 0.0,
        "paw_use_v3/no_future_read_observations": sum(n == 0 for n in read_counts),
        "paw_use_v3/invalid_target_rows": invalid_targets,
        "paw_use_v3/unaligned_or_invisible_reads": invalid_reads,
        "paw_use_v3/no_query_reads": no_query_reads,
        "paw_use_v3/use_mean": float(values.mean()) if values.numel() else 0.0,
        "paw_use_v3/use_max": float(values.max()) if values.numel() else 0.0,
    }
    for q in (0.5, 0.9, 0.99):
        metrics[f"paw_use_v3/use_p{round(q * 100)}"] = float(values.quantile(q)) if values.numel() else 0.0
    if method == "v4":
        metrics["paw_use_v3/ablation_mode_id"] = V4_ABLATION_MODES.index(ablation_mode)
        metrics["paw_use_v3/global_attention_mean"] = float(global_mean)
        metrics = {key.replace("paw_use_v3/", "paw_use_v4/"): value for key, value in metrics.items()
                   if not key.startswith("paw_use_v3/use_")}
    return token_use.detach(), row_mass, metrics


def compute_paw_use_v3(*args, **kwargs):
    use, _, metrics = compute_paw_token_use(*args, **kwargs)
    return use, metrics


def finalize_paw_v4_chunks(chunks, original_size, *, shuffle_rng=None):
    """Normalize each global task minibatch before DP dispatch and microbatching."""
    real_sizes = []
    remaining = original_size
    for chunk in chunks:
        real_size = min(remaining, len(chunk))
        real_sizes.append(real_size)
        remaining -= real_size
    mass_parts = [
        chunk.batch["wm_v4_read_mass"][:real_size]
        for chunk, real_size in zip(chunks, real_sizes)
        if real_size > 0
    ]
    all_masses = torch.cat(mass_parts) if mass_parts else torch.zeros(0)
    valid_masses = all_masses[all_masses >= 0]
    global_mean_mass = valid_masses.mean().item() if valid_masses.numel() else 0.0
    token_count = positive = 0
    weight_sum = weight_max = 0.0
    for chunk, real_rows in zip(chunks, real_sizes):
        batch = chunk.batch
        masses = batch.pop("wm_v4_read_mass")[:real_rows]
        weights = batch["wm_use_token_resp"]
        weights = weights / global_mean_mass if global_mean_mass > 0 else torch.zeros_like(weights)
        # Joint DP padding repeats the last row. Exclude its WM targets from N.
        if real_rows < len(chunk):
            weights[real_rows:] = 0
            mask = batch["world_model_mask"].clone()
            mask[real_rows:] = 0
            batch["world_model_mask"] = mask
        if shuffle_rng is not None:
            # Include zero weights, even for observations without future reads.
            valid = batch["world_model_mask"][:, -weights.size(1):].bool()
            values = weights[valid]
            order = torch.as_tensor(shuffle_rng.permutation(values.numel()), device=weights.device)
            weights[valid] = values[order]
        batch["wm_use_token_resp"] = weights
        count = int(batch["world_model_mask"][:, 1:].sum())
        # Row-weighted microbatch accumulation and DP averaging cancel this factor.
        chunk.meta_info = dict(chunk.meta_info, wm_v4_rows_per_token=len(chunk) / max(count, 1))
        token_count += count
        weight_sum += weights.sum().item()
        positive += int((weights > 0).sum())
        weight_max = max(weight_max, weights.max().item())
    return {"paw_use_v4/weight_mean": weight_sum / max(token_count, 1),
            "paw_use_v4/weight_max": weight_max,
            "paw_use_v4/weight_positive_ratio": positive / max(token_count, 1)}


def paw_use_beta(global_step: int, total_steps: int, beta_max: float, warmup_ratio: float) -> float:
    """Linear warmup of beta from 0 (first training step) to ``beta_max``."""
    warmup_steps = int(round(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup_steps <= 0:
        return float(beta_max)
    return float(beta_max) * min(1.0, max(0, global_step - 1) / warmup_steps)


def _rank01(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks scaled to [0, 1]; a single value gets 0.5."""
    n = len(values)
    if n == 1:
        return np.full(1, 0.5)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = np.bincount(inverse, weights=ranks)[inverse] / counts[inverse]
    return ranks / (n - 1)


def _mean(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def _spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 3 or np.ptp(a) <= 0 or np.ptp(b) <= 0:
        return None
    return float(np.corrcoef(_rank01(a), _rank01(b))[0, 1])


def compute_paw_use_token_q(
    wm_tgt_seg_resp: torch.Tensor,
    wm_use_mass: torch.Tensor,
    traj_uid: np.ndarray,
    step_idx: np.ndarray,
    num_segments: int,
    beta: float,
    gamma: float,
    q_min: float,
    weight_mode: str = "attention",
    action_texts: Optional[np.ndarray] = None,
    seg_texts: Optional[np.ndarray] = None,
    locate_fail: Optional[np.ndarray] = None,
    align_fail: Optional[np.ndarray] = None,
    seg_truncated: Optional[np.ndarray] = None,
    wm_append_keep: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    num_examples: int = 0,
    loss_form: str = "gce",
    w_amp: float = 0.5,
    mass_norm: str = "sum",
    min_segments: int = 1,
    seg_token_counts: Optional[torch.Tensor] = None,
    action_entities_fn: Callable[[str], Set[str]] = extract_entities,
    seg_entities_fn: Callable[[str], Set[str]] = extract_entities,
    diagnostic_rows: Optional[Set[int]] = None,
    diagnostics: Optional[Dict[int, dict]] = None,
    examples_rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], List[dict]]:
    """Map next-step attention "use" of o_{t+1} onto the WM target tokens of row t.

    Args:
        wm_tgt_seg_resp: (bs, resp_len) segment id + 1 of each o_{t+1} answer token of row t; 0 elsewhere.
        wm_use_mass: (bs, 2K) attention mass of row s's response on segments of its current
            observation o_s (``[:K]``) and of its latest history observation o_{s-1} (``[K:]``).
        traj_uid, step_idx: per-row trajectory id and step, used to find rows t+1 and t+2.
        action_texts: per-row ``<action>`` text, used only for the "key segment" diagnostics.
        seg_texts: per-row ``SEG_TEXT_SEP``-joined segment texts of o_{t+1}.
        mass_norm: "token" divides each segment's attention mass by its token count in
            the reading row's prompt (``seg_token_counts``, same layout as ``wm_use_mass``).
        min_segments: observations with fewer segments keep the neutral value 1.
        action_entities_fn, seg_entities_fn: entities of an action text / a segment text
            (``ObsSegProfile`` of the env; default ALFWorld names such as ``apple 1``).
        diagnostic_rows, diagnostics: selected driver row indices and an output dict
            populated with structured per-segment diagnostics, without further sampling.
        examples_rng: independent display RNG; never consumes the shuffle control RNG.

    Returns:
        wm_value_resp: (bs, resp_len) float32 per response token: the GCE exponent q
            (``loss_form="gce"``) or the CMAE weight w (``"mult"``); 1.0 = PaW CMAE.
        wm_key_resp: (bs, resp_len) float32, 1 on tokens of segments referenced by a_{t+1}/a_{t+2}.
        metrics: ``paw_use/*`` diagnostics.
        examples: up to ``num_examples`` rows for the examples table (logged to wandb/swanlab).
    """
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(f"paw.use_weight.weight_mode must be one of {WEIGHT_MODES}, got {weight_mode!r}.")
    if loss_form not in LOSS_FORMS:
        raise ValueError(f"paw.use_weight.loss_form must be one of {LOSS_FORMS}, got {loss_form!r}.")
    if mass_norm not in MASS_NORMS:
        raise ValueError(f"paw.use_weight.mass_norm must be one of {MASS_NORMS}, got {mass_norm!r}.")
    if mass_norm == "token" and seg_token_counts is None:
        raise ValueError("mass_norm='token' requires seg_token_counts.")
    rng = rng if rng is not None else np.random.default_rng()
    K = num_segments
    bs = wm_tgt_seg_resp.size(0)
    tgt = wm_tgt_seg_resp.long().cpu().clamp(0, K)
    mass = wm_use_mass.float().cpu().numpy()
    read_mass = mass / np.maximum(seg_token_counts.float().cpu().numpy(), 1.0) if mass_norm == "token" else mass
    n_segs = tgt.max(dim=1).values.numpy()
    tgt_ntok = F.one_hot(tgt, K + 1).sum(dim=1).numpy()  # (bs, K + 1) target tokens per segment

    row_of = {}
    for i in range(bs):
        row_of.setdefault((traj_uid[i], int(step_idx[i])), i)

    q_seg = np.ones((bs, K + 1), dtype=np.float32)
    key_seg = np.zeros((bs, K + 1), dtype=np.float32)
    entities_cache = {}

    def row_entities(row):
        if row is None or action_texts is None:
            return set()
        if row not in entities_cache:
            entities_cache[row] = action_entities_fn(action_texts[row])
        return entities_cache[row]

    wm_rows = np.nonzero(n_segs > 0)[0]
    signal_rows = t2_rows = neutral_rows = 0
    top1_share, spearman, key_ranks, key_top1 = [], [], [], []
    rank_ntok, rank_pos = [], []
    key_count = seg_count = 0
    signal_candidates = []
    diagnostic_rows = diagnostic_rows or set()
    if diagnostics is not None:
        for i in diagnostic_rows:
            step = int(step_idx[i])
            r1 = row_of.get((traj_uid[i], step + 1))
            r2 = row_of.get((traj_uid[i], step + 2))
            texts = seg_texts[i].split(SEG_TEXT_SEP) if seg_texts is not None and seg_texts[i] else []
            diagnostics[i] = {
                "status": "no_mapped_target",
                "read_t1": {"exists": r1 is not None, "action": str(action_texts[r1])
                            if action_texts is not None and r1 is not None else None},
                "read_t2": {"exists": r2 is not None, "action": str(action_texts[r2])
                            if action_texts is not None and r2 is not None else None},
                "locate_fail": bool(locate_fail[i]) if locate_fail is not None else None,
                "align_fail": bool(align_fail[i]) if align_fail is not None else None,
                "seg_truncated": bool(seg_truncated[i]) if seg_truncated is not None else None,
                "segments": [],
            }
            if locate_fail is not None:
                for name, row in (("read_t1", r1), ("read_t2", r2)):
                    diagnostics[i][name]["locate_fail"] = bool(locate_fail[row]) if row is not None else None
            for k, text in enumerate(texts):
                entry = {
                    "segment_id": k + 1, "text": text,
                    "target_token_count": int(tgt_ntok[i, k + 1]) if k < K else 0,
                    "mass_t1": float(mass[r1, k]) if r1 is not None and k < K else None,
                    "mass_t2": float(mass[r2, K + k]) if r2 is not None and k < K else None,
                    "read_token_count_t1": int(seg_token_counts[r1, k])
                    if seg_token_counts is not None and r1 is not None and k < K else None,
                    "read_token_count_t2": int(seg_token_counts[r2, K + k])
                    if seg_token_counts is not None and r2 is not None and k < K else None,
                    "use_t1": float(read_mass[r1, k]) if r1 is not None and k < K else None,
                    "use_t2": float(read_mass[r2, K + k]) if r2 is not None and k < K else None,
                    "rank_attention": None, "rank_applied": None,
                    "mapping_status": "mapped" if k < K and tgt_ntok[i, k + 1] > 0 else "unmapped",
                    "key_t1": bool(seg_entities_fn(text) & row_entities(r1)),
                    "key_t2": bool(seg_entities_fn(text) & row_entities(r2)),
                }
                entry["is_key"] = entry["key_t1"] or entry["key_t2"]
                if loss_form == "gce":
                    entry["q"] = 1.0
                diagnostics[i]["segments"].append(entry)
    for i in wm_rows:
        n = int(n_segs[i])
        step = int(step_idx[i])
        r1 = row_of.get((traj_uid[i], step + 1))
        r2 = row_of.get((traj_uid[i], step + 2))
        u1 = read_mass[r1, :n] if r1 is not None else None
        u2 = read_mass[r2, K:K + n] if r2 is not None else None
        if u2 is not None and u2.sum() > 0:
            t2_rows += 1

        is_key = np.zeros(n, dtype=bool)
        if r1 is not None and seg_texts is not None and action_texts is not None:
            ents = row_entities(r1) | row_entities(r2)
            segs = seg_texts[i].split(SEG_TEXT_SEP) if seg_texts[i] else []
            if ents and len(segs) >= n:
                is_key = np.array([bool(seg_entities_fn(seg) & ents) for seg in segs[:n]])
            key_seg[i, 1:n + 1] = is_key
            key_count += int(is_key.sum())
            seg_count += n

        use = np.zeros(n)
        if u1 is not None:
            use += u1
        if u2 is not None:
            use += gamma * u2
        if u1 is None or use.sum() <= 0:
            if diagnostics is not None and i in diagnostic_rows:
                diagnostics[i]["status"] = "neutral"
            continue
        signal_rows += 1
        if n < min_segments:
            neutral_rows += 1
            if diagnostics is not None and i in diagnostic_rows:
                diagnostics[i]["status"] = "neutral"
            continue
        ranks = _rank01(use)
        if weight_mode == "attention":
            r = ranks
        elif weight_mode == "reverse":
            r = 1.0 - ranks
        elif weight_mode == "shuffle":
            r = rng.permutation(ranks)
        else:
            r = np.full(n, 0.5)
        if loss_form == "mult":
            q_seg[i, 1:n + 1] = 1.0 + beta * w_amp * (2.0 * r - 1.0)
        else:
            q_seg[i, 1:n + 1] = 1.0 - (1.0 - q_min) * beta * r
        if diagnostics is not None and i in diagnostic_rows:
            diagnostics[i]["status"] = "valid"
            for k, entry in enumerate(diagnostics[i]["segments"][:n]):
                entry["rank_attention"] = float(ranks[k])
                entry["rank_applied"] = float(r[k])
                if loss_form == "gce":
                    entry["q"] = float(q_seg[i, k + 1])
        for values, out in ((tgt_ntok[i, 1:n + 1], rank_ntok), (np.arange(n), rank_pos)):
            rho = _spearman(ranks, values)
            if rho is not None:
                out.append(rho)

        top1_share.append(float(use.max() / use.sum()))
        if u2 is not None and n >= 3 and np.ptp(u1) > 0 and np.ptp(u2) > 0:
            spearman.append(float(np.corrcoef(_rank01(u1), _rank01(u2))[0, 1]))
        if is_key.any():
            key_ranks.extend(ranks[is_key].tolist())
            if n >= 2:
                key_top1.append(float(is_key[int(np.argmax(use))]))
        signal_candidates.append((i, r1, r2, ranks, is_key))

    wm_value_resp = torch.from_numpy(q_seg).gather(1, tgt)
    wm_key_resp = torch.from_numpy(key_seg).gather(1, tgt)
    tgt_values = wm_value_resp[tgt > 0]

    n_wm = len(wm_rows)
    cur_mass = mass[:, :K].sum(axis=1)
    hist_mass = mass[:, K:].sum(axis=1)
    candidates = {
        "paw_use/beta": float(beta),
        "paw_use/signal_row_ratio": signal_rows / n_wm if n_wm else None,
        "paw_use/neutral_row_ratio": neutral_rows / n_wm if n_wm else None,
        "paw_use/t2_row_ratio": t2_rows / n_wm if n_wm else None,
        "paw_use/segments_per_obs": float(n_segs[wm_rows].mean()) if n_wm else None,
        "paw_use/obs_attn_mass_cur": _mean(cur_mass[cur_mass > 0].tolist()),
        "paw_use/obs_attn_mass_hist": _mean(hist_mass[hist_mass > 0].tolist()),
        "paw_use/usage_top1_share": _mean(top1_share),
        "paw_use/t1_t2_spearman": _mean(spearman),
        "paw_use/rank_ntok_spearman": _mean(rank_ntok),
        "paw_use/rank_pos_spearman": _mean(rank_pos),
        "paw_use/key_seg_ratio": key_count / seg_count if seg_count else None,
        "paw_use/key_seg_rank": _mean(key_ranks),
        "paw_use/key_top1_hit": _mean(key_top1),
    }
    if locate_fail is not None:
        candidates["paw_use/locate_fail_ratio"] = float(np.asarray(locate_fail, dtype=bool).mean()) if bs else None
    attempted = np.asarray(wm_append_keep, dtype=bool) if wm_append_keep is not None else np.ones(bs, dtype=bool)
    if align_fail is not None and attempted.any():
        candidates["paw_use/tgt_align_fail_ratio"] = float(np.asarray(align_fail, dtype=bool)[attempted].mean())
    if seg_truncated is not None and attempted.any():
        candidates["paw_use/seg_truncated_ratio"] = float(np.asarray(seg_truncated, dtype=bool)[attempted].mean())
    if tgt_values.numel() > 0:
        if loss_form == "mult":
            candidates["paw_use/w_token_mean"] = float(tgt_values.mean())
            candidates["paw_use/w_token_std"] = float(tgt_values.std(unbiased=False))
        else:
            candidates["paw_use/q_token_mean"] = float(tgt_values.mean())
            candidates["paw_use/lowq_token_ratio"] = float((tgt_values < 0.99).float().mean())
    metrics = {k: v for k, v in candidates.items() if v is not None}

    examples = []
    value_name = "w" if loss_form == "mult" else "q"
    if num_examples > 0 and signal_candidates:
        # Display sampling must not advance the RNG used by the shuffle control.
        display_rng = examples_rng if examples_rng is not None else np.random.default_rng(0)
        picks = display_rng.choice(len(signal_candidates), size=min(num_examples, len(signal_candidates)), replace=False)
        for pick in sorted(picks):
            i, r1, r2, ranks, is_key = signal_candidates[pick]
            segs = seg_texts[i].split(SEG_TEXT_SEP) if seg_texts is not None and seg_texts[i] else []
            lines = []
            for k in range(len(ranks)):
                text = segs[k] if k < len(segs) else ""
                star = " *" if is_key[k] else ""
                lines.append(f"[r={ranks[k]:.2f} {value_name}={q_seg[i, k + 1]:.2f}{star}] {text.strip()}")
            examples.append({
                "step": int(step_idx[i]),
                "action_t1": str(action_texts[r1]) if action_texts is not None and r1 is not None else "",
                "action_t2": str(action_texts[r2]) if action_texts is not None and r2 is not None else "",
                "key_seg_rank": float(ranks[is_key].mean()) if is_key.any() else float("nan"),
                "segments": "\n".join(lines),
            })
    return wm_value_resp.float(), wm_key_resp.float(), metrics, examples


@torch.no_grad()
def compute_paw_use_actor_metrics(
    full_log_prob: torch.Tensor,
    world_model_mask: torch.Tensor,
    token_q: Optional[torch.Tensor],
    key_mask: torch.Tensor,
    cmae_threshold: float,
    per_row_coef: Optional[torch.Tensor] = None,
    token_weight: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Gradient-share diagnostics of the use-weighted loss vs. PaW's CMAE (analytic, no extra backward).

    Per-token gradient magnitude on the target logit: CMAE ``m p (1 - p)``, GCE
    ``m p^q (1 - p)``, weighted CMAE ``m p (1 - p) w_eff`` with ``m = 1[p <= threshold]``
    (times the per-row coefficient). Pass exactly one of ``token_q`` / ``token_weight``.
    """
    if (token_q is None) == (token_weight is None):
        raise ValueError("Pass exactly one of token_q and token_weight.")
    log_p = full_log_prob[:, :-1].float()
    mask = world_model_mask[:, 1:].float()
    if mask.sum() <= 0:
        return {}
    key = key_mask[:, 1:].float() * mask
    nonkey = mask - key
    p = log_p.exp()
    active = (p <= cmae_threshold).float() * mask
    coef = per_row_coef.float().unsqueeze(-1) if per_row_coef is not None else 1.0
    grad_cmae = coef * active * p * (1.0 - p)

    metrics = {"actor/paw_use_key_token_share": key.sum() / mask.sum()}
    if token_q is not None:
        q = token_q[:, 1:].float().clamp(1e-3, 1.0)
        grad_use = coef * active * torch.exp(q * log_p) * (1.0 - p)
        if active.sum() > 0:
            metrics["actor/paw_use_q_active_mean"] = (q * active).sum() / active.sum()
    else:
        w = token_weight[:, 1:].float()
        w_eff, factor = normalize_wm_token_weight(w, p, active, per_row_coef)
        grad_use = grad_cmae * w_eff
        metrics["actor/paw_use_w_norm"] = factor
        if active.sum() > 0:
            metrics["actor/paw_use_w_active_mean"] = (w * active).sum() / active.sum()
    if grad_cmae.sum() > 0:
        metrics["actor/paw_use_grad_ratio_vs_cmae"] = grad_use.sum() / grad_cmae.sum()
        metrics["actor/paw_use_key_grad_share_cmae"] = (grad_cmae * key).sum() / grad_cmae.sum()
    if grad_use.sum() > 0:
        metrics["actor/paw_use_key_grad_share"] = (grad_use * key).sum() / grad_use.sum()
    if key.sum() > 0:
        metrics["actor/paw_use_key_active_ratio"] = (active * key).sum() / key.sum()
        metrics["actor/paw_use_key_logprob"] = (log_p * key).sum() / key.sum()
    if nonkey.sum() > 0:
        metrics["actor/paw_use_nonkey_logprob"] = (log_p * nonkey).sum() / nonkey.sum()
    return {k: float(v) for k, v in metrics.items()}
