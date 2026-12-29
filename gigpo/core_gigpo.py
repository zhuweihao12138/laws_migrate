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

import numpy as np
import torch
from collections import Counter
from verl import DataProto
import uuid

from difflib import SequenceMatcher
from typing import Sequence, List, Dict, Any


"""
Core functions to implement the GiGPO algorithm (https://arxiv.org/abs/2505.10978).
The function implemented in this file should be used by trainer with different distributed strategies to implement GiGPO.
"""

# ---------------------------------------------------------- #
# --------------- General Functions of GiGPO --------------- #
# ---------------------------------------------------------- #
def to_hashable(x):
    """Convert an object into a hashable type (used for clustering/grouping)."""
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def summarize_group_size(group_size: list):
    """
    Summarize the dynamics of step-level group.
    Args:
        group_size : List[int]
    """
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)

    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)

    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")

def are_similar(a: str, b: str, threshold: float = 0.95) -> bool:
    """
    Check whether two text observations are similar enough.

    Args:
        a, b (str): Input strings to compare.
        threshold (float): Minimum similarity ratio.

    Returns:
        bool: True if similarity >= threshold.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Only text-based observations are supported for similarity-based GiGPO in this version.")
    return SequenceMatcher(None, a, b).ratio() >= threshold

def compute_step_discounted_returns(batch: DataProto, gamma: float):
    """
    Compute discounted returns for each trajectory. (Eq. 5 in the paper)

    Vectorized implementation: trajectory uids are integer-encoded once and
    rows are grouped via a stable sort, so the cost is O(N log N) instead of
    the O(N^2) row-by-row ``np.where`` scans over the object-dtype uid array
    used previously (those scans dominated the GiGPO driver-side overhead).

    Args:
        batch (DataProto): Input batch.
        gamma (float): Discount factor.

    Returns:
        torch.Tensor: Discounted returns.
    """
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    n = rewards.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=torch.float32, device=batch.batch['input_ids'].device)

    # Integer-encode trajectory uids once (fast C-level sort instead of
    # per-row Python-level object comparisons).
    _, traj_codes = np.unique(traj_uids, return_inverse=True)
    # Stable sort keeps each trajectory's rows contiguous *and* in the original
    # row order, which matches the step order used by the reference loop.
    order = np.argsort(traj_codes, kind='stable')
    sorted_codes = traj_codes[order]
    sorted_rewards = rewards[order]
    sorted_active_masks = active_masks[order]
    assert sorted_active_masks.all(), "active_masks should be all 1s for the same trajectory"

    # One contiguous segment per trajectory.
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], boundaries)).tolist()
    ends = np.concatenate((boundaries, [n])).tolist()

    sorted_returns = np.zeros_like(sorted_rewards)
    # Backward discounted accumulation within each segment; total work is O(N)
    # and the arithmetic is identical to the reference implementation
    # (bit-exact results on the same inputs).
    for s, e in zip(starts, ends):
        running_return = 0
        for t in range(e - 1, s - 1, -1):
            running_return = sorted_rewards[t] + gamma * running_return
            sorted_returns[t] = running_return

    # Scatter back to the original batch order.
    all_returns = np.zeros_like(rewards)
    all_returns[order] = sorted_returns

    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns

# ---------------------------------------------------------- #
# ---------------- Core Functions of GiGPO ----------------- #
# ---------------------------------------------------------- #

def compute_gigpo_outcome_advantage(token_level_rewards: torch.Tensor,
                                   step_rewards: torch.Tensor,
                                   response_mask: torch.Tensor,
                                   anchor_obs: np.array,
                                   index: np.array,
                                   traj_index: np.array,
                                   episode_rewards: np.array = None,
                                   epsilon: float = 1e-6,
                                   step_advantage_w: float = 1.0,
                                   mode: str = "mean_norm",
                                   enable_similarity: bool = False,
                                   similarity_thresh: float = 0.95,
                                   ):
    """
    Compute the advantages for GiGPO (https://arxiv.org/abs/2505.10978).
    """
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if episode_rewards is None:
        raise ValueError(
            "GiGPO PaW reward coefficient requires true rollout episode_rewards. "
            "Do not infer episode reward by summing per-step token_level_rewards."
        )

    # Compute episode relative advantages (Eq. 3 in the paper).
    # Also returns per-row traj-level episode group mean (for PaW reward coefficient).
    episode_advantages, ep_mean_vec = episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index, epsilon, remove_std,
        episode_rewards=episode_rewards,
    )

    # Anchor state grouping (Eq. 6 in the paper).
    step_group_uids = build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)

    # Compute step relative advantages (Eq. 7 in the paper).
    step_advantages = step_norm_reward(
        step_rewards, response_mask, step_group_uids, epsilon, remove_std
    )

    # Compute joint advantages (Eq. 8 in the paper).
    scores = episode_advantages + step_advantage_w * step_advantages
    return scores, scores, ep_mean_vec


# ---------------------------------------------------------- #
# ------------- Vectorized grouping helpers ---------------- #
# ---------------------------------------------------------- #
def _segments(codes: np.ndarray):
    """Group integer codes into contiguous segments.

    Returns ``(order, starts, ends, seg_codes)`` where
    ``order[starts[k]:ends[k]]`` are the row indices of group ``seg_codes[k]``
    in ascending row order (stable sort preserves the original row order
    inside each group, matching the append order of the previous
    dict-of-lists implementation).
    """
    n = codes.shape[0]
    order = np.argsort(codes, kind='stable')
    sorted_codes = codes[order]
    if n == 0:
        return order, [], [], []
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))
    seg_codes = sorted_codes[starts]
    return order, starts.tolist(), ends.tolist(), seg_codes.tolist()


def _group_mean_std(scores: torch.Tensor,
                    codes: np.ndarray,
                    num_groups: int,
                    singleton_mean_zero: bool,
                    need_std: bool):
    """Per-group mean/std of a 1-D tensor.

    Reproduces the previous per-group ``torch.mean(torch.tensor([...]))`` /
    ``torch.std(torch.tensor([...]))`` results bit-exactly (same values, same
    order, same dtypes) while avoiding per-row Python dict operations.

    Single-element groups follow the reference special cases:
      * episode groups (``singleton_mean_zero=True``): mean 0, std 1;
      * step groups: mean = the value itself, std 1.
    """
    means = torch.zeros(num_groups, dtype=scores.dtype)
    stds = torch.ones(num_groups, dtype=scores.dtype)
    order, starts, ends, seg_codes = _segments(codes)
    for s, e, g in zip(starts, ends, seg_codes):
        seg_vals = scores[torch.from_numpy(order[s:e])]
        if e - s == 1:
            if not singleton_mean_zero:
                means[g] = seg_vals[0]
            continue
        means[g] = torch.mean(seg_vals)
        if need_std:
            # (1, k) shape mirrors the reference `torch.std(torch.tensor([...]))`
            stds[g] = torch.std(seg_vals.unsqueeze(0))
    return means, stds


def episode_norm_reward(token_level_rewards: torch.Tensor,
                        response_mask: torch.Tensor,
                        index: np.array,
                        traj_index: np.array,
                        epsilon: float = 1e-6,
                        remove_std: bool = True,
                        compute_mean_std_cross_steps: bool = True,
                        episode_rewards: np.array = None,
                        ):
    """
    Compute episode-level advantage using mean-std normalization for GiGPO.
    (with only one scalar reward for each episode).

    Vectorized implementation: group keys are integer-encoded once and group
    statistics are computed per segment, replacing the previous row-by-row
    Python loops and per-group ``torch.tensor`` constructions.

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(np.array)`
            shape: (bs,)
        traj_index: `(np.array)`
            shape: (bs,)
        epsilon: float
            A small value to avoid division by zero.
        remove_std: bool
            If True, the standard deviation is removed from the normalization.
        compute_mean_std_cross_steps: bool
            If True (more stable), the mean and std are computed across steps within one group. 
            If False (i.e., standard episode-level adv), the mean and std are computed across trajectories within one group.
        episode_rewards: `(np.array)`
            True per-trajectory episode rewards from rollout. When provided, this
            is used only for the PaW reward coefficient mean, because multi-turn
            rows may already carry dense per-step scores and summing them across
            a trajectory can exceed the environment R_max.

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        ep_mean_vec: `(torch.Tensor)`
            shape: (bs,)  per-row traj-level episode group mean.
            Always computed with dedup over (uid, traj_uid) so that each
            trajectory contributes once. Used for PaW reward coefficient.
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    if episode_rewards is None:
        raise ValueError(
            "episode_rewards is required for GiGPO PaW reward coefficient mean; "
            "summing per-row token_level_rewards is incorrect."
        )
    episode_rewards = np.asarray(episode_rewards)
    with torch.no_grad():
        bsz = scores.shape[0]
        assert len(episode_rewards) == bsz, (
            f"episode_rewards length {len(episode_rewards)} != batch size {bsz}"
        )

        # Integer-encode group keys once; object-dtype keys are only touched
        # inside np.unique, never row-by-row.
        uid_values, uid_codes = np.unique(index, return_inverse=True)
        num_groups = len(uid_values)
        traj_values, traj_codes = np.unique(traj_index, return_inverse=True)
        # Combined (uid, traj) integer code for pair-level deduplication.
        pair_codes = uid_codes.astype(np.int64) * (len(traj_values) + 1) + traj_codes

        # ---- Traj-level aggregation for PaW reward coefficient (ep_mean_vec) ----
        # One entry per (uid, traj) pair: its first-occurrence episode reward,
        # ordered by row index (the insertion order of the reference dict).
        _, pair_first = np.unique(pair_codes, return_index=True)
        pair_first = np.sort(pair_first)
        pair_ep_rewards = [float(np.asarray(episode_rewards[i]).squeeze()) for i in pair_first]
        pair_uid = uid_codes[pair_first]

        ep_mean_per_group = torch.zeros(num_groups, dtype=scores.dtype)
        p_order, p_starts, p_ends, p_seg = _segments(pair_uid)
        for s, e, g in zip(p_starts, p_ends, p_seg):
            vals = [pair_ep_rewards[j] for j in p_order[s:e]]
            t = torch.tensor(vals, dtype=scores.dtype)
            ep_mean_per_group[g] = torch.mean(t) if t.numel() > 0 else torch.tensor(0.0)
        uid_codes_t = torch.from_numpy(uid_codes.astype(np.int64))
        ep_mean_vec = ep_mean_per_group[uid_codes_t]

        # ---- Episode-group mean/std for the advantage ----
        if compute_mean_std_cross_steps:
            # All rows contribute to the group statistics.
            stat_rows = np.arange(bsz)
        else:
            # Standard episode-level adv: only the first row of each
            # (uid, traj) pair contributes.
            stat_rows = pair_first
        stat_scores = scores[torch.from_numpy(stat_rows.astype(np.int64))]
        stat_codes = uid_codes[stat_rows]
        mean_per_group, std_per_group = _group_mean_std(
            stat_scores, stat_codes, num_groups,
            singleton_mean_zero=True, need_std=not remove_std,
        )
        mean_per_row = mean_per_group[uid_codes_t]
        if remove_std:
            scores = scores - mean_per_row
        else:
            std_per_row = std_per_group[uid_codes_t]
            scores = (scores - mean_per_row) / (std_per_row + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages, ep_mean_vec


def build_step_group(anchor_obs: np.array, index: np.array, enable_similarity: bool = False, similarity_thresh: float = 0.95, summarize: bool = False):
    """
    Group observations by index and then cluster identical observations within each index group.
    Assigns a unique step_group_uid (UUID) to each cluster.

    The exact-match branch is a single pass over the rows: rows sharing the
    same episode uid and the same hashable anchor observation form one
    step-level group. This replaces the previous per-unique-index
    ``np.where`` scans over the object-dtype uid array (O(U x N)) while
    producing the identical partition.

    Parameters:
    -----------
    anchor_obs : np.array
        Array of observation strings
    index : np.array
        Array of episode_group_uid
    summarize : bool
        Whether to summarize the group sizes (default: True)
    enable_similarity : bool
        Whether to enable similarity-based step-level grouping (default: False)
    similarity_thresh : float
        Threshold for similarity to consider two observations as identical (default: 1.0, meaning exact match)

    Returns:
    --------
    np.array
        Array of step_group_uid values corresponding to the original anchor_obs array
    """
    if enable_similarity:
        assert similarity_thresh > 0.0 and similarity_thresh < 1.0, "When enabling similarity-based step-level group, similarity_thresh should be in (0, 1)"

    # Initialize the result array with placeholder values
    step_group_uids = np.empty(len(anchor_obs), dtype=object)

    group_size: List[int] = []
    if enable_similarity:
        unique_indices = np.unique(index)
        for idx in unique_indices:
            locs = np.where(index == idx)[0]
            obs_group = anchor_obs[locs]

            # Dynamically maintain clusters: [{rep: str, locs: List[int]} ...]
            clusters: List[Dict[str, Any]] = []

            for obs, loc in zip(obs_group, locs):
                 # Try to place into an existing cluster
                placed = False
                for cluster in clusters:
                    if are_similar(obs, cluster["rep"], similarity_thresh):
                        cluster["locs"].append(loc)
                        placed = True
                        break
                # If no matching cluster, create a new one
                if not placed:
                    clusters.append({"rep": obs, "locs": [loc]})

            # Assign a UUID to each cluster
            for cluster in clusters:
                uid = str(uuid.uuid4())
                group_size.append(len(cluster["locs"]))
                for loc in cluster["locs"]:
                    step_group_uids[loc] = uid
    else:
        n = len(anchor_obs)
        if n > 0:
            # Single pass over rows: (episode uid, hashable observation) is the
            # cluster key, identical to the reference dict-key clustering.
            code_of_key: Dict[Any, int] = {}
            codes = np.empty(n, dtype=np.int64)
            for i in range(n):
                key = (index[i], to_hashable(anchor_obs[i]))
                c = code_of_key.get(key)
                if c is None:
                    c = len(code_of_key)
                    code_of_key[key] = c
                codes[i] = c
            num_clusters = len(code_of_key)
            cluster_uids = np.asarray([str(uuid.uuid4()) for _ in range(num_clusters)], dtype=object)
            step_group_uids = cluster_uids[codes]
            group_size = np.bincount(codes, minlength=num_clusters).tolist()

        # Validate that all elements have been assigned a uid
    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}")

    if summarize:
        summarize_group_size(group_size)
    if len(group_size):
        print(f"Avg size of step-level group: {np.mean(group_size)}")
    else:
        print("Avg size of step-level group: nan")
    return step_group_uids


def step_norm_reward(step_rewards: torch.Tensor,
                     response_mask: torch.Tensor,
                     index: np.array,
                     epsilon: float = 1e-6,
                     remove_std: bool = True,
                     ):
    """
    Compute step-level advantage using mean-std normalization for GiGPO.

    Vectorized implementation: group statistics via integer-coded segments
    instead of row-by-row Python loops.

    Args:
        step_rewards: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    with torch.no_grad():
        bsz = scores.shape[0]
        uid_values, uid_codes = np.unique(index, return_inverse=True)
        num_groups = len(uid_values)
        mean_per_group, std_per_group = _group_mean_std(
            scores, uid_codes, num_groups,
            singleton_mean_zero=False, need_std=not remove_std,
        )
        codes_t = torch.from_numpy(uid_codes.astype(np.int64))
        mean_per_row = mean_per_group[codes_t]
        if remove_std:
            scores = scores - mean_per_row
        else:
            std_per_row = std_per_group[codes_t]
            scores = (scores - mean_per_row) / (std_per_row + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages
