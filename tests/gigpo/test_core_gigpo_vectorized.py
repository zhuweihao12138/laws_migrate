"""Equivalence tests for the vectorized GiGPO driver-side computations.

The ``_ref_*`` functions below are verbatim copies of the original
row-by-row (pre-vectorization) implementations of
``gigpo/core_gigpo.py``. The vectorized versions must reproduce them
bit-exactly on the same inputs (identical advantages / returns /
``wm_ep_group_mean`` / step-group partitions), because downstream PaW
logic (e.g. zeroing rows whose ``wm_ep_group_mean`` reaches R_max)
depends on row alignment.

A performance test additionally checks that the O(N^2) reference
``compute_step_discounted_returns`` is now decisively slower than the
vectorized one on a realistic batch (16 prompts x 8 rollouts x <=50
steps), which was the main reason GiGPO training steps took much longer
than GRPO.
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gigpo.core_gigpo import (  # noqa: E402
    build_step_group,
    compute_gigpo_outcome_advantage,
    compute_step_discounted_returns,
    episode_norm_reward,
    step_norm_reward,
    to_hashable,
)
from verl import DataProto  # noqa: E402


# ---------------------------------------------------------- #
# ---- Reference implementations (verbatim pre-vectorize) --- #
# ---------------------------------------------------------- #
def _ref_compute_step_discounted_returns(batch: DataProto, gamma: float):
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
        traj_indices = np.where(traj_uids == uid)[0]
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"
        traj_returns = np.zeros_like(traj_rewards)
        running_return = 0
        for t in reversed(range(len(traj_rewards))):
            running_return = traj_rewards[t] + gamma * running_return
            traj_returns[t] = running_return
        returns_by_traj[uid] = traj_returns
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]
        all_returns[i] = returns_by_traj[uid][idx_in_traj]
    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns


def _ref_episode_norm_reward(token_level_rewards: torch.Tensor,
                             response_mask: torch.Tensor,
                             index: np.array,
                             traj_index: np.array,
                             epsilon: float = 1e-6,
                             remove_std: bool = True,
                             compute_mean_std_cross_steps: bool = True,
                             episode_rewards: np.array = None,
                             ):
    from collections import defaultdict

    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        assert episode_rewards is not None
        episode_rewards = np.asarray(episode_rewards)
        assert len(episode_rewards) == bsz
        trajkey2score = {}
        for i in range(bsz):
            key = (index[i], traj_index[i])
            if key not in trajkey2score:
                trajkey2score[key] = float(np.asarray(episode_rewards[i]).squeeze())
        id2score_traj = defaultdict(list)
        for (uid, _tuid), tscore in trajkey2score.items():
            id2score_traj[uid].append(tscore)

        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        id2mean_traj = {}
        for idx, tscores in id2score_traj.items():
            t = torch.tensor(tscores, dtype=scores.dtype)
            id2mean_traj[idx] = torch.mean(t) if t.numel() > 0 else torch.tensor(0.0)
        ep_mean_vec = torch.zeros(bsz, dtype=scores.dtype)
        for i in range(bsz):
            ep_mean_vec[i] = id2mean_traj[index[i]]
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages, ep_mean_vec


def _ref_build_step_group(anchor_obs: np.array, index: np.array, enable_similarity: bool = False,
                          similarity_thresh: float = 0.95, summarize: bool = False):
    from collections import defaultdict

    step_group_uids = np.empty(len(anchor_obs), dtype=object)
    unique_indices = np.unique(index)
    group_size = []
    for idx in unique_indices:
        indices = np.where(index == idx)[0]
        obs_group = anchor_obs[indices]
        clusters = defaultdict(list)
        for i, obs in enumerate(obs_group):
            clusters[to_hashable(obs)].append(indices[i])
        for obs, original_indices in clusters.items():
            import uuid as _uuid
            uid = str(_uuid.uuid4())
            group_size.append(len(original_indices))
            for original_idx in original_indices:
                step_group_uids[original_idx] = uid
    if None in step_group_uids or np.any(step_group_uids == None):
        raise ValueError("Failed to assign UIDs to all observations.")
    return step_group_uids


def _ref_step_norm_reward(step_rewards: torch.Tensor,
                          response_mask: torch.Tensor,
                          index: np.array,
                          epsilon: float = 1e-6,
                          remove_std: bool = True,
                          ):
    from collections import defaultdict

    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages


def _ref_compute_gigpo_outcome_advantage(token_level_rewards: torch.Tensor,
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
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")
    assert episode_rewards is not None

    episode_advantages, ep_mean_vec = _ref_episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index, epsilon, remove_std,
        episode_rewards=episode_rewards,
    )
    step_group_uids = _ref_build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)
    step_advantages = _ref_step_norm_reward(
        step_rewards, response_mask, step_group_uids, epsilon, remove_std
    )
    scores = episode_advantages + step_advantage_w * step_advantages
    return scores, scores, ep_mean_vec


# ---------------------------------------------------------- #
# ---------------------- Test data ------------------------- #
# ---------------------------------------------------------- #
def _build_rows(seed=0):
    """Synthetic multi-turn rows: several prompts (uid), 1-3 trajectories each,
    1-6 steps per trajectory, anchor observations drawn from a per-uid pool so
    that step-level groups mix singleton and multi-member clusters."""
    rng = np.random.default_rng(seed)
    rows = []
    # uid 0: a single-step trajectory -> singleton episode group.
    rows.append(dict(uid="u0", traj="u0-t0", reward=0.3, ep=0.7, anchor="u0-obs-0"))
    for uid in range(1, 7):
        n_traj = int(rng.integers(1, 4))
        pool = [f"u{uid}-obs-{k}" for k in range(int(rng.integers(2, 5)))]
        for t in range(n_traj):
            n_steps = int(rng.integers(1, 7))
            ep_reward = float(rng.normal())
            for _s in range(n_steps):
                rows.append(dict(
                    uid=f"u{uid}",
                    traj=f"u{uid}-t{t}",
                    reward=float(rng.normal()),
                    ep=ep_reward,
                    anchor=str(rng.choice(pool)),
                ))
    return rows


def _rows_to_arrays(rows):
    index = np.array([r["uid"] for r in rows], dtype=object)
    traj_index = np.array([r["traj"] for r in rows], dtype=object)
    anchor_obs = np.array([r["anchor"] for r in rows], dtype=object)
    rewards = np.array([r["reward"] for r in rows], dtype=np.float32)
    episode_rewards = np.array([r["ep"] for r in rows], dtype=np.float64)
    return index, traj_index, anchor_obs, rewards, episode_rewards


def _make_dataproto(rewards, traj_index, active_masks=None):
    n = len(rewards)
    if active_masks is None:
        active_masks = np.ones(n, dtype=np.float32)
    return DataProto.from_single_dict({
        "input_ids": torch.zeros((n, 2), dtype=torch.long),
        "rewards": rewards,
        "traj_uid": traj_index,
        "active_masks": active_masks,
    })


def _make_token_tensors(bsz, seed):
    rng = np.random.default_rng(seed)
    token_level_rewards = torch.tensor(rng.normal(size=(bsz, 8)).astype(np.float32))
    response_mask = torch.tensor((rng.random((bsz, 8)) > 0.3).astype(np.float32))
    return token_level_rewards, response_mask


# ---------------------------------------------------------- #
# ----------------------- Tests ---------------------------- #
# ---------------------------------------------------------- #
def test_step_discounted_returns_exact():
    for seed in range(3):
        rows = _build_rows(seed)
        _, traj_index, _, rewards, _ = _rows_to_arrays(rows)
        batch = _make_dataproto(rewards, traj_index)
        for gamma in (0.95, 1.0, 0.5):
            ref = _ref_compute_step_discounted_returns(batch, gamma)
            new = compute_step_discounted_returns(batch, gamma)
            assert new.shape == ref.shape and new.dtype == ref.dtype
            assert torch.equal(new, ref), f"mismatch for seed={seed} gamma={gamma}"


def _check_advantage(mode):
    for seed in range(3):
        rows = _build_rows(seed)
        index, traj_index, anchor_obs, rewards, episode_rewards = _rows_to_arrays(rows)
        batch = _make_dataproto(rewards, traj_index)
        step_rewards = compute_step_discounted_returns(batch, 0.95)
        token_level_rewards, response_mask = _make_token_tensors(len(rows), 100 + seed)
        for w in (1.0, 0.5):
            out_new = compute_gigpo_outcome_advantage(
                token_level_rewards, step_rewards, response_mask, anchor_obs,
                index, traj_index, episode_rewards=episode_rewards,
                step_advantage_w=w, mode=mode)
            out_ref = _ref_compute_gigpo_outcome_advantage(
                token_level_rewards, step_rewards, response_mask, anchor_obs,
                index, traj_index, episode_rewards=episode_rewards,
                step_advantage_w=w, mode=mode)
            adv_new, ret_new, epmean_new = out_new
            adv_ref, ret_ref, epmean_ref = out_ref
            assert torch.equal(adv_new, adv_ref), f"advantage mismatch seed={seed} mode={mode} w={w}"
            assert torch.equal(ret_new, ret_ref)
            assert torch.equal(epmean_new, epmean_ref), f"wm_ep_group_mean mismatch seed={seed} mode={mode} w={w}"


def test_gigpo_advantage_exact_mean_norm():
    _check_advantage("mean_norm")


def test_gigpo_advantage_exact_mean_std_norm():
    _check_advantage("mean_std_norm")


def test_episode_norm_reward_cross_steps_false():
    for seed in range(3):
        rows = _build_rows(seed)
        index, traj_index, _, _, episode_rewards = _rows_to_arrays(rows)
        token_level_rewards, response_mask = _make_token_tensors(len(rows), 200 + seed)
        for remove_std in (True, False):
            adv_new, mean_new = episode_norm_reward(
                token_level_rewards, response_mask, index, traj_index,
                remove_std=remove_std, compute_mean_std_cross_steps=False,
                episode_rewards=episode_rewards)
            adv_ref, mean_ref = _ref_episode_norm_reward(
                token_level_rewards, response_mask, index, traj_index,
                remove_std=remove_std, compute_mean_std_cross_steps=False,
                episode_rewards=episode_rewards)
            assert torch.equal(adv_new, adv_ref)
            assert torch.equal(mean_new, mean_ref)


def test_build_step_group_partition():
    for seed in range(3):
        rows = _build_rows(seed)
        index, _, anchor_obs, _, _ = _rows_to_arrays(rows)
        new_uids = build_step_group(anchor_obs, index)
        ref_uids = _ref_build_step_group(anchor_obs, index)
        assert len(new_uids) == len(ref_uids)
        n = len(rows)
        # Same partition: two rows share a group iff they shared one before.
        same_new = np.equal.outer(new_uids, new_uids)
        same_ref = np.equal.outer(ref_uids, ref_uids)
        assert np.array_equal(same_new, same_ref)
        assert n > 0


def _build_realistic_batch(n_prompts=16, group_size=8, max_steps=50, seed=0):
    """Mimic the alfworld GiGPO training batch: ~N rows over many trajectories."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_prompts):
        pool = [f"p{p}-obs-{k}" for k in range(30)]
        for g in range(group_size):
            n_steps = int(rng.integers(20, max_steps + 1))
            ep_reward = float(rng.normal())
            traj = f"p{p}-t{g}"
            for s in range(n_steps):
                rows.append(dict(
                    uid=f"p{p}", traj=traj, reward=float(rng.normal()),
                    ep=ep_reward, anchor=str(rng.choice(pool)),
                ))
    return rows


def test_gigpo_advantage_realistic_batch_exact():
    """End-to-end equivalence on a realistic-size batch (~4.5k rows)."""
    rows = _build_realistic_batch()
    index, traj_index, anchor_obs, rewards, episode_rewards = _rows_to_arrays(rows)
    batch = _make_dataproto(rewards, traj_index)
    gamma = 0.95
    step_rewards = compute_step_discounted_returns(batch, gamma)
    assert torch.equal(step_rewards, _ref_compute_step_discounted_returns(batch, gamma))

    token_level_rewards, response_mask = _make_token_tensors(len(rows), 300)
    for mode in ("mean_norm", "mean_std_norm"):
        out_new = compute_gigpo_outcome_advantage(
            token_level_rewards, step_rewards, response_mask, anchor_obs,
            index, traj_index, episode_rewards=episode_rewards, mode=mode)
        out_ref = _ref_compute_gigpo_outcome_advantage(
            token_level_rewards, step_rewards, response_mask, anchor_obs,
            index, traj_index, episode_rewards=episode_rewards, mode=mode)
        assert torch.equal(out_new[0], out_ref[0])
        assert torch.equal(out_new[2], out_ref[2])


def test_step_returns_performance():
    """The vectorized version must be decisively faster on a training-sized batch."""
    rng = np.random.default_rng(0)
    n_traj, max_steps = 128, 50
    traj_ids, rewards = [], []
    for t in range(n_traj):
        n_steps = int(rng.integers(20, max_steps + 1))
        traj_ids.extend([f"traj-{t}"] * n_steps)
        rewards.extend(rng.normal(size=n_steps).astype(np.float32))
    traj_uids = np.array(traj_ids, dtype=object)
    rewards = np.array(rewards, dtype=np.float32)
    batch = _make_dataproto(rewards, traj_uids)
    gamma = 0.95

    t0 = time.perf_counter()
    ref = _ref_compute_step_discounted_returns(batch, gamma)
    t_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    new = compute_step_discounted_returns(batch, gamma)
    t_new = time.perf_counter() - t0

    assert torch.equal(new, ref)
    print(
        f"\ncompute_step_discounted_returns on {len(rewards)} rows: "
        f"ref={t_ref:.3f}s new={t_new:.4f}s (speedup x{t_ref / max(t_new, 1e-9):.0f})"
    )
    assert t_new < t_ref, f"vectorized version is not faster: {t_new}s vs {t_ref}s"
