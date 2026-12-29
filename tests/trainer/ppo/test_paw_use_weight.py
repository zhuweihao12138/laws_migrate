import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agent_system.environments.prompts.alfworld import ALFWORLD_TEMPLATE
from agent_system.environments.prompts.webshop import WEBSHOP_TEMPLATE, WEBSHOP_TEMPLATE_NO_HIS
from agent_system.multi_turn_rollout.paw_obs_segments import (
    SEG_TEXT_SEP,
    WEBSHOP_SEP,
    extract_webshop_action_entities,
    extract_webshop_seg_entities,
    get_obs_profile,
    locate_marked_obs,
    split_obs_segments,
    split_webshop_obs_segments,
    token_seg_ids_from_offsets,
)
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl.trainer.ppo.core_algos import compute_world_model_loss
from verl.trainer.ppo.paw_use_weight import (
    compute_paw_use_actor_metrics,
    compute_paw_use_token_q,
    paw_use_beta,
)
from verl.workers.actor.paw_obs_use_probe import ObsUseAttentionProbe

MODEL_PATH = Path(os.environ.get("MODEL_HUB", "/mnt/Datasets/Opensource_pretrained_models")) / "Qwen2.5-1.5B-Instruct"
OBS = "You arrive at countertop 2. On the countertop 2, you see a apple 1, a bowl 2, and a spoon 1."
PREV_OBS = "You open the fridge 1. The fridge 1 is open. In it, you see a egg 1."
# WebShop observations as formatted by WebshopEnvironmentManager.format_obs (quoted [SEP] items).
WEBSHOP_RESULTS = (
    "'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] "
    "'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99' [SEP] "
    "'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0 to $12.5'"
)
WEBSHOP_ITEM = (
    "'Back to Search' [SEP] '< Prev' [SEP] 'size' [SEP] 'small' [SEP] 'medium' [SEP] "
    "'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] 'Price: $15.99' [SEP] 'Rating: N.A.' [SEP] "
    "'Description' [SEP] 'Features' [SEP] 'Reviews' [SEP] 'Buy Now'"
)


class _Batch:
    def __init__(self, batch):
        self.batch = batch
        self.non_tensor_batch = {}


def _collector(tokenizer, use_weight=True, max_segments=64, env_name="alfworld/AlfredTWEnv"):
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            actor={"paw": {"enabled": True, "use_weight": {"enabled": use_weight, "max_segments": max_segments}}}
        ),
        data={"apply_chat_template_kwargs": {}},
        env=SimpleNamespace(env_name=env_name),
    )
    return TrajectoryCollector(config=config, tokenizer=tokenizer)


@pytest.fixture(scope="module")
def qwen_tokenizer():
    if not MODEL_PATH.exists():
        pytest.skip(f"tokenizer not found at {MODEL_PATH}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(MODEL_PATH))


# ----------------------------------------------------------------------------- GCE loss


def _wm_inputs():
    log_prob = torch.log(torch.tensor([[0.9, 0.01, 0.15, 0.3, 0.05]]))
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]])
    return log_prob, mask


def test_gce_with_unit_q_equals_cmae():
    log_prob, mask = _wm_inputs()
    cmae = compute_world_model_loss(log_prob, mask, loss_type="cmae", cmae_threshold=0.2)
    gce = compute_world_model_loss(log_prob, mask, loss_type="cmae", cmae_threshold=0.2, token_q=torch.ones_like(mask))
    assert torch.equal(cmae, gce)


def test_gce_small_q_approaches_masked_ce():
    log_prob, mask = _wm_inputs()
    q = torch.full_like(mask, 1e-3)
    gce = compute_world_model_loss(log_prob, mask, loss_type="cmae", cmae_threshold=0.2, token_q=q)
    shift_lp = log_prob[:, :-1]
    active = (shift_lp.exp() <= 0.2).float()
    expected = (-shift_lp * active).sum() / mask[:, 1:].sum()
    assert torch.allclose(gce, expected, rtol=1e-2)


def test_gce_logit_gradient_is_p_pow_q_times_one_minus_p():
    torch.manual_seed(0)
    logits = torch.randn(4, requires_grad=True)
    target = 2
    q = 0.3
    log_p = torch.log_softmax(logits, dim=-1)[target]
    full_log_prob = torch.stack([log_p, torch.tensor(0.0)]).unsqueeze(0)
    mask = torch.tensor([[0.0, 1.0]])
    loss = compute_world_model_loss(full_log_prob, mask, cmae_threshold=1.0, token_q=torch.full_like(mask, q))
    loss.backward()
    p = log_p.exp().detach()
    assert torch.allclose(logits.grad[target], -(p**q) * (1 - p), atol=1e-6)


def test_token_q_rejected_for_ce():
    log_prob, mask = _wm_inputs()
    with pytest.raises(ValueError):
        compute_world_model_loss(log_prob, mask, loss_type="ce", token_q=torch.ones_like(mask))


def test_v3_zero_use_has_zero_loss():
    log_prob = torch.log(torch.tensor([[0.9, 0.8, 0.7]]))
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    use = torch.zeros_like(mask)
    loss = compute_world_model_loss(log_prob, mask, loss_type="use_v3", use_v3=use)
    assert loss.item() == pytest.approx(0.0)


def test_v3_trains_high_probability_token_when_used():
    log_prob = torch.log(torch.tensor([[0.5, 0.8]]))
    mask = torch.tensor([[0.0, 1.0]])
    use = torch.tensor([[0.0, 0.5]])
    loss = compute_world_model_loss(log_prob, mask, loss_type="use_v3", use_v3=use)
    assert torch.isfinite(loss) and loss.item() > 0


# ----------------------------------------------------------------------------- weighted CMAE (mult)


def test_mult_unit_weight_equals_cmae():
    log_prob, mask = _wm_inputs()
    cmae = compute_world_model_loss(log_prob, mask, loss_type="cmae", cmae_threshold=0.2)
    mult = compute_world_model_loss(log_prob, mask, loss_type="cmae", cmae_threshold=0.2, token_weight=torch.ones_like(mask))
    assert torch.allclose(cmae, mult)


def test_mult_rejects_ce_and_token_q():
    log_prob, mask = _wm_inputs()
    with pytest.raises(ValueError):
        compute_world_model_loss(log_prob, mask, loss_type="ce", token_weight=torch.ones_like(mask))
    with pytest.raises(ValueError):
        compute_world_model_loss(log_prob, mask, token_q=torch.ones_like(mask), token_weight=torch.ones_like(mask))


def _target_logit_grads(token_weight=None, per_row_coef=None):
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 5).mul_(3.0).requires_grad_(True)
    targets = torch.randint(0, 5, (2, 6))
    full_log_prob = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.tensor([[0.0, 1, 1, 1, 1, 1], [0.0, 0, 1, 1, 1, 0]])
    loss = compute_world_model_loss(full_log_prob, mask, cmae_threshold=0.5, per_row_coef=per_row_coef, token_weight=token_weight)
    loss.backward()
    return logits.grad.gather(-1, targets.unsqueeze(-1)).squeeze(-1).abs()


def test_mult_redistributes_but_keeps_cmae_gradient_budget():
    coef = torch.tensor([0.7, 0.3])
    weight = torch.tensor([[1.0, 0.5, 1.5, 1.5, 0.5, 1.0], [1.0, 1.0, 1.5, 0.5, 0.5, 1.0]])
    grad_cmae = _target_logit_grads(per_row_coef=coef)
    grad_mult = _target_logit_grads(token_weight=weight, per_row_coef=coef)
    assert grad_cmae.sum() > 0
    assert torch.allclose(grad_mult.sum(), grad_cmae.sum(), rtol=1e-5)
    assert not torch.allclose(grad_mult, grad_cmae)


# ----------------------------------------------------------------------------- segments


def test_split_obs_segments_items_and_truncation():
    spans, truncated = split_obs_segments(OBS, 64)
    assert [OBS[a:b] for a, b in spans] == [
        "You arrive at countertop 2.",
        " On the countertop 2,",
        " you see a apple 1,",
        " a bowl 2,",
        " and a spoon 1.",
    ]
    assert not truncated
    spans, truncated = split_obs_segments(OBS, 3)
    assert truncated and len(spans) == 3 and spans[-1][1] == len(OBS)


def test_token_seg_ids_from_offsets_by_overlap():
    spans = [(0, 5), (5, 10)]
    offsets = [(0, 0), (0, 3), (3, 6), (6, 10), (10, 12)]
    assert token_seg_ids_from_offsets(offsets, spans, char_base=0, id_offset=4) == [0, 5, 5, 6, 0]
    # a token whose leading space / quote sits just before the observation still belongs to it
    assert token_seg_ids_from_offsets([(0, 2), (1, 5), (5, 8)], spans, char_base=2) == [0, 1, 1]


def test_split_webshop_obs_segments_rows_and_items():
    spans, truncated = split_webshop_obs_segments(WEBSHOP_RESULTS, 64)
    assert [WEBSHOP_RESULTS[a:b] for a, b in spans] == [
        "'Back to Search'",
        "'Page 1 (Total results: 50)'",
        "'Next >'",
        "'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99'",
        "'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0 to $12.5'",
    ]
    assert not truncated
    # the separator between two segments belongs to neither
    assert all(WEBSHOP_RESULTS[b:a] == WEBSHOP_SEP for (_, b), (a, _) in zip(spans, spans[1:]))
    spans, _ = split_webshop_obs_segments(WEBSHOP_ITEM, 64)
    assert [WEBSHOP_ITEM[a:b] for a, b in spans] == WEBSHOP_ITEM.split(WEBSHOP_SEP)
    assert split_webshop_obs_segments("'Search'", 64) == ([(0, 8)], False)
    assert split_webshop_obs_segments("", 64) == ([], False)
    # a row stops early at the next ASIN
    text = "'B09KP78G37' [SEP] 'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0'"
    spans, _ = split_webshop_obs_segments(text, 64)
    assert [text[a:b] for a, b in spans] == ["'B09KP78G37'", "'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0'"]
    spans, truncated = split_webshop_obs_segments(WEBSHOP_RESULTS, 4)
    assert truncated and len(spans) == 4 and spans[-1] == (WEBSHOP_RESULTS.index("'B09"), len(WEBSHOP_RESULTS))


def test_get_obs_profile():
    assert get_obs_profile("alfworld/AlfredTWEnv").split is split_obs_segments
    assert get_obs_profile("Webshop").split is split_webshop_obs_segments
    with pytest.raises(NotImplementedError):
        get_obs_profile("sokoban")


def test_webshop_entities():
    assert extract_webshop_action_entities("click[B09KP78G37]") == {"b09kp78g37"}
    assert extract_webshop_action_entities(" click[Next >] ") == {"next >"}
    assert extract_webshop_action_entities("search[blue long sleeve shirt]") == set()
    row = "'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99'"
    assert extract_webshop_seg_entities(row) == {"b09kp78g37", "women's long sleeve shirt, blue, x-large", "$15.99"}
    assert extract_webshop_seg_entities("'Buy Now'") == {"buy now"}


def test_locate_marked_obs_finds_latest_history_entry():
    prompt = ALFWORLD_TEMPLATE.format(
        task_description="put a apple in fridge.",
        step_count=2,
        history_length=2,
        action_history=f"[Observation 1: '{PREV_OBS}', Action 1: 'x']\n[Observation 2: '{PREV_OBS}', Action 2: 'y']",
        current_step=3,
        current_observation=OBS,
        admissible_actions="'look'",
    )
    cur, prev = locate_marked_obs(prompt, OBS, PREV_OBS)
    assert prompt[cur:cur + len(OBS)] == OBS
    assert prompt.rfind(PREV_OBS, 0, cur) == prev and prompt.find("Observation 2") < prev


def _alfworld_prompt(obs, prev_obs):
    return ALFWORLD_TEMPLATE.format(
        task_description="put a apple in fridge.",
        step_count=1,
        history_length=1,
        action_history=f"[Observation 1: '{prev_obs}', Action 1: 'go to countertop 2']",
        current_step=2,
        current_observation=obs,
        admissible_actions="'take apple 1 from countertop 2'",
    )


def _webshop_prompt(obs, prev_obs):
    return WEBSHOP_TEMPLATE.format(
        task_description="i need a blue long sleeve shirt for women, and price lower than 30.00 dollars",
        step_count=2,
        history_length=1,
        action_history=f"[Observation 2: '{prev_obs}', Action 2: 'click[< prev]']",
        current_step=3,
        current_observation=obs,
        available_actions="'click[back to search]',\n'click[next >]',\n'click[b09kp78g37]',\n'click[b07xyz1234]',",
    )


# env name, current observation o_s, latest history observation o_{s-1}, prompt builder
ENV_CASES = {
    "alfworld": ("alfworld/AlfredTWEnv", OBS, PREV_OBS, _alfworld_prompt),
    "webshop": ("Webshop", WEBSHOP_RESULTS, WEBSHOP_ITEM, _webshop_prompt),
}


def test_locate_marked_obs_webshop():
    prompt = _webshop_prompt(WEBSHOP_RESULTS, WEBSHOP_ITEM)
    cur, prev = locate_marked_obs(prompt, WEBSHOP_RESULTS, WEBSHOP_ITEM)
    assert prompt[cur:cur + len(WEBSHOP_RESULTS)] == WEBSHOP_RESULTS
    assert prompt[prev:prev + len(WEBSHOP_ITEM)] == WEBSHOP_ITEM and prev < cur
    # prompts over 13000 characters fall back to the history-free template: no t+2 reading
    prompt = WEBSHOP_TEMPLATE_NO_HIS.format(
        task_description="i need a blue shirt", current_observation=WEBSHOP_RESULTS, available_actions="'click[next >]',"
    )
    cur, prev = locate_marked_obs(prompt, WEBSHOP_RESULTS, WEBSHOP_ITEM)
    assert prompt[cur:cur + len(WEBSHOP_RESULTS)] == WEBSHOP_RESULTS and prev is None


def _assert_segment_tokens(tokenizer, ids, seg_row, seg_id, segment):
    """Tokens of a segment decode to it, up to punctuation merged into a boundary token (e.g. ``.',``)."""
    decoded = tokenizer.decode([t for t, s in zip(ids, seg_row) if s == seg_id]).strip()
    assert segment.strip() in decoded and len(decoded) <= len(segment.strip()) + 3, (decoded, segment)


@pytest.mark.parametrize("env", sorted(ENV_CASES))
def test_prompt_seg_ids_with_qwen_tokenizer(qwen_tokenizer, env):
    import verl.utils.torch_functional as verl_F

    env_name, obs, prev_obs, build_prompt = ENV_CASES[env]
    split = get_obs_profile(env_name).split
    K = 8
    collector = _collector(qwen_tokenizer, max_segments=K, env_name=env_name)
    prompt_obs = build_prompt(obs, prev_obs)
    _, prompt_text = collector._render_user_prompt(prompt_obs)
    input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
        prompt=prompt_text, tokenizer=qwen_tokenizer, max_length=1024, pad_token_id=qwen_tokenizer.pad_token_id
    )
    batch = _Batch({"input_ids": input_ids, "attention_mask": attention_mask})
    collector._add_use_source_seg_ids(batch, {"text": [prompt_obs], "anchor": [obs]}, [prev_obs], K)

    seg_row = batch.batch["wm_use_seg_ids"][0].tolist()
    ids = input_ids[0].tolist()
    assert not batch.non_tensor_batch["paw_use_locate_fail"][0]
    for k, (a, b) in enumerate(split(obs, K)[0]):
        _assert_segment_tokens(qwen_tokenizer, ids, seg_row, k + 1, obs[a:b])
    for k, (a, b) in enumerate(split(prev_obs, K)[0]):
        _assert_segment_tokens(qwen_tokenizer, ids, seg_row, K + k + 1, prev_obs[a:b])


@pytest.mark.parametrize("env", sorted(ENV_CASES))
def test_answer_seg_ids_with_qwen_tokenizer(qwen_tokenizer, env):
    env_name, obs, _, _ = ENV_CASES[env]
    collector = _collector(qwen_tokenizer, env_name=env_name)
    eos = qwen_tokenizer.eos_token_id
    pad = qwen_tokenizer.pad_token_id
    responses = torch.tensor([[11, 12, eos, pad]])
    prompts = torch.tensor([[pad, 5, 6]])
    batch = _Batch(
        {
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 0]]),
            "position_ids": torch.tensor([[0, 0, 1, 2, 3, 4, 4]]),
        }
    )
    batch = collector._append_observation_prediction(batch, {"anchor": [obs]})
    seg_resp = batch.batch["wm_tgt_seg_resp"][0].tolist()
    ids = batch.batch["responses"][0].tolist()
    spans, _ = get_obs_profile(env_name).split(obs, 64)
    for k, (a, b) in enumerate(spans):
        _assert_segment_tokens(qwen_tokenizer, ids, seg_resp, k + 1, obs[a:b])
    # every segment token lies inside the world-model loss mask
    loss_mask = batch.batch["wm_loss_mask_resp"][0]
    assert all(loss_mask[j] == 1 for j, s in enumerate(seg_resp) if s)
    assert batch.non_tensor_batch["paw_seg_texts"][0].split(SEG_TEXT_SEP) == [obs[a:b] for a, b in spans]
    assert not batch.non_tensor_batch["paw_tgt_align_fail"][0]
    if env == "webshop":
        # " [SEP] " between two segments is unlabelled; inside a search-result row (segments 4, 5) it is the row's
        assert [s for t, s in zip(ids, seg_resp) if qwen_tokenizer.decode([t]) == "SEP"] == [0, 0, 0, 4, 4, 0, 5, 5]


def test_use_weight_disabled_adds_nothing(qwen_tokenizer):
    collector = _collector(qwen_tokenizer, use_weight=False)
    assert collector._use_weight_config() is None
    eos = qwen_tokenizer.eos_token_id
    responses = torch.tensor([[11, eos]])
    batch = _Batch(
        {
            "responses": responses,
            "input_ids": torch.cat([torch.tensor([[5]]), responses], dim=1),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "position_ids": torch.arange(3).unsqueeze(0),
        }
    )
    batch = collector._append_observation_prediction(batch, {"anchor": [OBS]})
    assert "wm_tgt_seg_resp" not in batch.batch
    assert not any(key.startswith("paw_") for key in batch.non_tensor_batch)


# ----------------------------------------------------------------------------- driver mapping

K = 4
SEG_TEXTS = SEG_TEXT_SEP.join(["You arrive at countertop 2.", " On the countertop 2, you see a apple 1,", " a bowl 2."])


def _mapping_batch():
    """Rows (shuffled): A1, B0, A0, A2. A0 predicts a 3-segment o_1; B0 is terminal."""
    traj = np.array(["A", "B", "A", "A"], dtype=object)
    steps = np.array([1, 0, 0, 2], dtype=object)
    tgt = torch.zeros(4, 6, dtype=torch.int16)
    tgt[2, 1:5] = torch.tensor([1, 2, 2, 3], dtype=torch.int16)  # A0 target tokens
    tgt[1, 0:2] = torch.tensor([1, 2], dtype=torch.int16)  # B0 target tokens (no next row)
    mass = torch.zeros(4, 2 * K)
    mass[0, :3] = torch.tensor([0.1, 0.5, 0.2])  # A1 reads o_1 as current observation
    mass[3, K:K + 3] = torch.tensor([0.3, 0.0, 0.0])  # A2 reads o_1 in its history
    actions = np.array(["take apple 1 from countertop 2", "", "go to countertop 2", "go to fridge 1"], dtype=object)
    seg_texts = np.array(["", "", SEG_TEXTS, ""], dtype=object)
    return tgt, mass, traj, steps, actions, seg_texts


def _map(weight_mode="attention", beta=1.0, **kwargs):
    tgt, mass, traj, steps, actions, seg_texts = _mapping_batch()
    return compute_paw_use_token_q(
        tgt, mass, traj, steps, num_segments=K, beta=beta, gamma=0.5, q_min=0.3,
        weight_mode=weight_mode, action_texts=actions, seg_texts=seg_texts,
        rng=np.random.default_rng(0), **kwargs,
    )


def test_mapping_uses_t1_plus_gamma_t2_ranks():
    q, key, metrics, _ = _map()
    # use = [0.1 + 0.5 * 0.3, 0.5, 0.2] -> ranks [0.5, 1, 0] -> q = 1 - 0.7 * r
    assert torch.allclose(q[2], torch.tensor([1.0, 0.65, 0.3, 0.3, 1.0, 1.0]))
    assert torch.equal(q[1], torch.ones(6))  # terminal transition falls back to CMAE
    assert torch.equal(q[0], torch.ones(6)) and torch.equal(q[3], torch.ones(6))
    # "countertop 2" and "apple 1" are referenced by a_1 -> segments 1 and 2 are key
    assert torch.equal(key[2], torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0]))
    assert metrics["paw_use/key_seg_rank"] == pytest.approx(0.75)
    assert metrics["paw_use/key_top1_hit"] == pytest.approx(1.0)
    assert metrics["paw_use/signal_row_ratio"] == pytest.approx(0.5)
    assert metrics["paw_use/t2_row_ratio"] == pytest.approx(0.5)
    assert metrics["paw_use/usage_top1_share"] == pytest.approx(0.5 / 0.95)


def test_mapping_beta_zero_is_paw():
    q, _, metrics, _ = _map(beta=0.0)
    assert torch.equal(q, torch.ones_like(q))
    assert metrics["paw_use/beta"] == 0.0


def test_mapping_control_modes():
    q_rev, _, _, _ = _map("reverse")
    assert torch.allclose(q_rev[2, 1:4], torch.tensor([0.65, 1.0, 1.0]))
    q_uni, _, _, _ = _map("uniform")
    assert torch.allclose(q_uni[2, 1:5], torch.full((4,), 0.65))
    q_shuf, _, _, _ = _map("shuffle")
    assert sorted(q_shuf[2, [1, 2, 4]].tolist()) == pytest.approx([0.3, 0.65, 1.0])
    with pytest.raises(ValueError):
        _map("bogus")


def test_mapping_examples_and_flags():
    _, _, metrics, examples = _map(
        num_examples=3,
        locate_fail=np.array([False, False, True, False]),
        align_fail=np.array([False, True, False, False]),
        wm_append_keep=np.array([False, True, True, False]),
    )
    assert metrics["paw_use/locate_fail_ratio"] == pytest.approx(0.25)
    assert metrics["paw_use/tgt_align_fail_ratio"] == pytest.approx(0.5)
    assert len(examples) == 1 and examples[0]["action_t1"] == "take apple 1 from countertop 2"
    assert "apple 1" in examples[0]["segments"]


def test_mapping_mult_weights():
    w, _, metrics, _ = _map(loss_form="mult", w_amp=0.5)
    # ranks [0.5, 1, 0] -> w = 1 + 0.5 * (2r - 1)
    assert torch.allclose(w[2], torch.tensor([1.0, 1.0, 1.5, 1.5, 0.5, 1.0]))
    assert torch.equal(w[1], torch.ones(6))
    assert metrics["paw_use/w_token_mean"] == pytest.approx(6.5 / 6)
    assert "paw_use/q_token_mean" not in metrics
    w_uni, _, _, _ = _map("uniform", loss_form="mult")
    assert torch.equal(w_uni, torch.ones_like(w_uni))
    w_zero, _, _, _ = _map(beta=0.0, loss_form="mult")
    assert torch.equal(w_zero, torch.ones_like(w_zero))


def test_mapping_token_norm_uses_mean_attention_per_token():
    counts = torch.ones(4, 2 * K)
    counts[0, :3] = torch.tensor([1.0, 10.0, 1.0])  # A1 reads a 10-token middle segment
    w, _, _, _ = _map(loss_form="mult", mass_norm="token", seg_token_counts=counts)
    # per-token use = [0.1 + 0.5 * 0.3, 0.05, 0.2] -> ranks [1, 0, 0.5]
    assert torch.allclose(w[2, 1:5], torch.tensor([1.5, 0.5, 0.5, 1.0]))
    with pytest.raises(ValueError):
        _map(mass_norm="token")


def test_mapping_min_segments_keeps_neutral_weight():
    w, _, metrics, _ = _map(loss_form="mult", min_segments=4)
    assert torch.equal(w, torch.ones_like(w))
    assert metrics["paw_use/neutral_row_ratio"] == pytest.approx(0.5)
    assert "paw_use/key_seg_rank" not in metrics


def test_mapping_bias_diagnostics():
    _, _, metrics, _ = _map(loss_form="mult")
    # ranks [0.5, 1, 0] vs target tokens per segment [1, 2, 1] and positions [0, 1, 2]
    assert metrics["paw_use/rank_ntok_spearman"] == pytest.approx(np.sqrt(0.75))
    assert metrics["paw_use/rank_pos_spearman"] == pytest.approx(-0.5)


def test_mapping_webshop_key_segments():
    profile = get_obs_profile("Webshop")
    num_segments = 16
    # A0 predicts the results page and A1 clicks a product on it; B0 predicts the item page and B1 picks a size.
    traj = np.array(["A", "A", "B", "B"], dtype=object)
    steps = np.array([0, 1, 0, 1], dtype=object)
    tgt = torch.zeros(4, 12, dtype=torch.int16)
    seg_texts = np.full(4, "", dtype=object)
    for row, text in ((0, WEBSHOP_RESULTS), (2, WEBSHOP_ITEM)):
        spans, _ = profile.split(text, num_segments)
        tgt[row, :len(spans)] = torch.arange(1, len(spans) + 1, dtype=torch.int16)
        seg_texts[row] = SEG_TEXT_SEP.join(text[a:b] for a, b in spans)
    mass = torch.full((4, 2 * num_segments), 0.01)
    actions = np.array(["search[blue shirt]", "click[B09KP78G37]", "click[b09kp78g37]", "click[medium]"], dtype=object)
    kwargs = dict(num_segments=num_segments, beta=1.0, gamma=0.5, q_min=0.3, action_texts=actions, seg_texts=seg_texts)
    _, key, metrics, _ = compute_paw_use_token_q(
        tgt, mass, traj, steps, action_entities_fn=profile.action_entities, seg_entities_fn=profile.seg_entities, **kwargs
    )
    assert key[0, :5].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]  # the clicked product's whole row
    assert key[2].tolist() == [0.0] * 4 + [1.0] + [0.0] * 7  # the 'medium' option
    assert metrics["paw_use/key_seg_ratio"] == pytest.approx(2 / 17)
    # the default (ALFWorld) entities never match WebShop text
    _, key, _, _ = compute_paw_use_token_q(tgt, mass, traj, steps, **kwargs)
    assert key.sum() == 0


def test_beta_warmup():
    assert paw_use_beta(1, 100, 1.0, 0.1) == 0.0
    assert paw_use_beta(6, 100, 1.0, 0.1) == pytest.approx(0.5)
    assert paw_use_beta(50, 100, 0.8, 0.1) == pytest.approx(0.8)
    assert paw_use_beta(1, 100, 1.0, 0.0) == 1.0


def test_actor_metrics_unit_q_matches_cmae():
    log_prob, mask = _wm_inputs()
    key = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]])
    metrics = compute_paw_use_actor_metrics(log_prob, mask, torch.ones_like(mask), key, cmae_threshold=0.2)
    assert metrics["actor/paw_use_grad_ratio_vs_cmae"] == pytest.approx(1.0)
    assert metrics["actor/paw_use_key_grad_share"] == pytest.approx(metrics["actor/paw_use_key_grad_share_cmae"])
    q = torch.full_like(mask, 0.3)
    assert compute_paw_use_actor_metrics(log_prob, mask, q, key, 0.2)["actor/paw_use_grad_ratio_vs_cmae"] > 1.0


def test_actor_metrics_mult_keeps_budget_and_shifts_key_share():
    log_prob, mask = _wm_inputs()
    key = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])  # the active p=0.01 token
    weight = torch.tensor([[1.0, 1.0, 3.0, 1.0, 1.0]])
    metrics = compute_paw_use_actor_metrics(log_prob, mask, None, key, cmae_threshold=0.2, token_weight=weight)
    assert metrics["actor/paw_use_grad_ratio_vs_cmae"] == pytest.approx(1.0)
    assert metrics["actor/paw_use_key_grad_share"] > metrics["actor/paw_use_key_grad_share_cmae"]
    assert metrics["actor/paw_use_w_active_mean"] == pytest.approx(2.0)
    assert metrics["actor/paw_use_w_norm"] < 1.0
    with pytest.raises(ValueError):
        compute_paw_use_actor_metrics(log_prob, mask, None, key, cmae_threshold=0.2)


# ----------------------------------------------------------------------------- attention probe


def _tiny_qwen2(num_layers, attn_implementation, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        attn_implementation=attn_implementation,
    )
    torch.manual_seed(0)
    return Qwen2ForCausalLM(config).to(dtype).eval()


def _probe_case(seed=0, bs=3, seqlen=24, num_bins=6):
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 128, (bs, seqlen), generator=g)
    attention_mask = torch.ones(bs, seqlen, dtype=torch.long)
    for b, pad in enumerate([0, 5, 9][:bs]):
        attention_mask[b, :pad] = 0  # left padding
    seg_ids = torch.randint(0, num_bins + 1, (bs, seqlen), generator=g)
    query_mask = torch.zeros(bs, seqlen, dtype=torch.bool)
    query_mask[:, -6:] = True
    return input_ids, attention_mask, seg_ids, query_mask


def _reference_use(model, layers, input_ids, attention_mask, seg_ids, query_mask, num_bins):
    out = torch.zeros(input_ids.size(0), num_bins + 1, device=input_ids.device)
    for b in range(input_ids.size(0)):
        valid = attention_mask[b].bool()
        ids = input_ids[b][valid].unsqueeze(0)
        with torch.no_grad():
            attns = model(input_ids=ids, output_attentions=True).attentions
        q_local = torch.nonzero(query_mask[b][valid]).flatten()
        for layer in layers:
            mass = attns[layer][0].float()[:, q_local, :].mean(dim=(0, 1))
            out[b].index_add_(0, seg_ids[b][valid], mass)
    return out[:, 1:] / len(layers)


def _probe_use(model, layer_frac, input_ids, attention_mask, seg_ids, query_mask, num_bins):
    indices = torch.nonzero(attention_mask.flatten()).flatten()
    packed = input_ids.flatten()[indices].unsqueeze(0)
    position_ids = torch.cat([torch.arange(int(n)) for n in attention_mask.sum(-1)]).unsqueeze(0)
    device = next(model.parameters()).device
    with ObsUseAttentionProbe(model, layer_frac, num_bins) as probe:
        probe.set_micro_batch(attention_mask.to(device), seg_ids.to(device), query_mask.to(device))
        with torch.no_grad():
            model(input_ids=packed.to(device), position_ids=position_ids.to(device), use_cache=False)
        return probe.pop_result().cpu()


def test_probe_matches_eager_attentions_packed_single_layer():
    # With one layer the attention input only depends on its own tokens, so eager on a packed
    # sequence is a valid host for the probe even though eager itself would mix sequences.
    model = _tiny_qwen2(1, "eager")
    case = _probe_case()
    ref = _reference_use(model, [0], *case, num_bins=6)
    got = _probe_use(model, 1.0, *case, num_bins=6)
    assert torch.allclose(got, ref, atol=1e-5)


def test_probe_selects_last_layers():
    model = _tiny_qwen2(4, "eager")
    input_ids, attention_mask, seg_ids, query_mask = _probe_case(bs=1)
    case = (input_ids, attention_mask, seg_ids, query_mask)
    ref = _reference_use(model, [2, 3], *case, num_bins=6)
    got = _probe_use(model, 0.5, *case, num_bins=6)
    assert torch.allclose(got, ref, atol=1e-5)


def test_probe_token_level_restores_padded_positions():
    model = _tiny_qwen2(2, "eager")
    input_ids, attention_mask, _, query_mask = _probe_case(bs=2)
    indices = torch.nonzero(attention_mask.flatten()).flatten()
    packed = input_ids.flatten()[indices].unsqueeze(0)
    position_ids = torch.cat([torch.arange(int(n)) for n in attention_mask.sum(-1)]).unsqueeze(0)
    with ObsUseAttentionProbe(model, attention_layers=[0, 1], num_bins=3, token_level=True) as probe:
        probe.set_micro_batch(attention_mask, torch.zeros_like(input_ids), query_mask)
        with torch.no_grad():
            model(input_ids=packed, position_ids=position_ids, use_cache=False)
        got = probe.pop_result()
    assert got.shape == attention_mask.shape
    assert torch.allclose(got[~attention_mask.bool()], torch.zeros_like(got[~attention_mask.bool()]))
    assert torch.allclose(got.sum(dim=-1), torch.ones(2), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flash-attn varlen needs a GPU")
def test_probe_with_flash_attention_varlen_packing():
    pytest.importorskip("flash_attn")
    model = _tiny_qwen2(2, "flash_attention_2", torch.bfloat16).cuda()
    reference_model = _tiny_qwen2(2, "eager", torch.bfloat16).cuda()
    reference_model.load_state_dict(model.state_dict())
    case = _probe_case()
    ref = _reference_use(reference_model, [0, 1], *[t.cuda() for t in case], num_bins=6).cpu()
    got = _probe_use(model, 1.0, *case, num_bins=6)
    assert torch.allclose(got, ref, atol=1e-3)
