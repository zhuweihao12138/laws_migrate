"""CPU regressions for the v3 rollout -> attention -> token use -> WM loss path."""

import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from agent_system.multi_turn_rollout.utils import to_list_of_dict
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_world_model_loss
from verl.trainer.ppo.paw_use_weight import compute_paw_use_v3
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.actor.paw_obs_use_probe import ObsUseAttentionProbe


@pytest.fixture(scope="module")
def tokenizer():
    path = Path(os.environ.get("MODEL_HUB", "/mnt/Datasets/Opensource_pretrained_models")) / "Qwen2.5-1.5B-Instruct"
    if not path.exists():
        pytest.skip(f"Local Qwen tokenizer unavailable: {path}")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def collector(tokenizer):
    config = OmegaConf.create({
        "actor_rollout_ref": {"actor": {"paw": {
            "enabled": True, "loss_type": "use_v3", "reward_adaptive": True,
            "selection_ratio": "unused", "cmae_threshold": "unused",
            "use_weight": {"enabled": True, "method": "v3", "max_segments": "unused"},
        }}},
        "data": {}, "env": {"env_name": "webshop"},
    })
    return TrajectoryCollector(config, tokenizer)


def tiny_model(layers=1):
    torch.manual_seed(5)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=1, attn_implementation="eager",
    )).eval()


def test_probe_packed_to_padded_matches_individual_attention():
    model = tiny_model()
    ids = torch.randint(1, 128, (3, 12))
    # Left padding, right padding, and an internal hole (stripped WM turn).
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                         [0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
                         [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    query = torch.zeros_like(mask, dtype=torch.bool)
    query[:, 8:11] = True
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with ObsUseAttentionProbe(model, attention_layers=[0], token_level=True) as probe:
        probe.set_micro_batch(mask, torch.zeros_like(mask), query)
        with torch.no_grad():
            model(input_ids=ids[mask.bool()][None], position_ids=positions[mask.bool()][None], use_cache=False)
        got = probe.pop_result()
    expected = torch.zeros_like(got)
    for row in range(3):
        valid = mask[row].bool()
        with torch.no_grad():
            attention = model(ids[row, valid][None], output_attentions=True).attentions[0][0]
        expected[row, valid] = attention[:, query[row, valid], :].mean(dim=(0, 1))
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
    assert not got.requires_grad


def test_probe_layer_selection_and_missing_layer():
    model = tiny_model(layers=19)
    layers = [9, 11, 14, 16, 18]
    with ObsUseAttentionProbe(model, attention_layers=layers, token_level=True) as probe:
        assert [m.layer_idx for m in probe.attn_modules] == layers
        assert len(probe._handles) == 5
    assert not probe._handles
    with pytest.raises(ValueError, match="unavailable"):
        ObsUseAttentionProbe(model, attention_layers=[19], token_level=True)


@pytest.mark.parametrize("action", ["<action> look </action>", "<ACTION>\nlook\n</ACTION>"])
def test_action_query_handles_whitespace_and_selects_last_block(tokenizer, action):
    text = '<action>wrong</action><think>consider the room</think>\n' + action
    ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]])
    action_mask, think_mask = collector(tokenizer)._build_action_query_masks(ids, torch.ones_like(ids))
    selected = tokenizer.decode(ids[0, action_mask[0]])
    assert "look" in selected and "consider" not in selected and "wrong" not in selected
    selected_think = tokenizer.decode(ids[0, think_mask[0]])
    assert "consider" in selected_think and "wrong" not in selected_think
    assert not action_mask[0, -1] and not think_mask[0, -1]
    micro = {
        "responses": ids, "attention_mask": torch.ones(1, 4 + ids.size(1)),
        "wm_use_source_slot": torch.ones(1, 4), "wm_obs_mask_resp": torch.zeros_like(ids),
        "wm_action_query_mask": action_mask, "wm_think_action_query_mask": think_mask,
    }
    for include_think, expected in [(False, action_mask), (True, think_mask)]:
        inputs = DataParallelPPOActor._obs_use_probe_inputs(micro, include_think)
        assert torch.equal(inputs["query_mask"][:, 4:], expected)
        assert not inputs["query_mask"][:, :4].any()
        micro["wm_obs_mask_resp"][:, -2:] = 1
        inputs = DataParallelPPOActor._obs_use_probe_inputs(micro, include_think)
        assert not inputs["query_mask"][:, -2:].any()
        micro["wm_obs_mask_resp"].zero_()


@pytest.mark.parametrize("text", ["<think>think only</think>", "<action> </action>", "look"])
def test_missing_action_has_no_query(tokenizer, text):
    ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False)])
    action, think = collector(tokenizer)._build_action_query_masks(ids, torch.ones_like(ids))
    assert not action.any() and not think.any()


@pytest.mark.parametrize("tag,text", [("search", "Nobel Prize"), ("answer", "Paris")])
def test_search_action_query_masks(tokenizer, tag, text):
    c = collector(tokenizer)
    c.config.env.env_name = "search"
    reply = f"<think>Read the information</think>\n<{tag}>{text}</{tag}>"
    ids = torch.tensor([tokenizer.encode(reply, add_special_tokens=False) + [tokenizer.eos_token_id]])
    action_mask, think_mask = c._build_action_query_masks(ids, torch.ones_like(ids))
    action = tokenizer.decode(ids[0, action_mask[0]])
    assert f"<{tag}>" in action and text in action and "Read the information" not in action
    assert "Read the information" in tokenizer.decode(ids[0, think_mask[0]])
    assert not action_mask[0, -1] and not think_mask[0, -1]


@pytest.mark.parametrize("left_truncate", [False, True])
def test_search_source_slots_follow_prompt_history(tokenizer, left_truncate):
    from agent_system.environments.env_manager import SearchEnvironmentManager

    c = collector(tokenizer)
    c.config.env.env_name = "search"
    c.config.data.truncation = "left"
    manager = SearchEnvironmentManager(None, None, OmegaConf.create({"env": {"history_length": 4}}))
    manager.tasks = ["What is the answer?"]
    manager.memory.reset(1)
    observations = ["<information>" + "Older passage. " * 24 + "</information>",
                    "<information>Second passage.</information>",
                    "<information>Latest passage.</information>"]
    for observation in observations:
        manager.memory.store({"search": ["<search>Latest passage.</search>"], "information": [observation]})
    text, starts = manager.build_text_obs([observations[-1]], return_source_starts=True)
    _, prompt = c._render_user_prompt(text[0])
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if left_truncate:
        cut = prompt.rfind(text[0]) + starts[0][2] + len(observations[0]) // 2
        first = next(i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a >= cut and b > a)
        ids = ids[first:]
    ids = torch.tensor([ids])
    batch = DataProto.from_dict({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    c._add_use_source_token_ids(batch, {
        "text": text, "anchor": [observations[-1]], "source_observation_starts": starts,
    }, [observations[-2]], [observations[-3]])
    maps = batch.non_tensor_batch["wm_use_source_token_map"][0]
    assert set(maps) == ({1, 2} if left_truncate else {1, 2, 3})
    for slot, mapping in maps.items():
        text = observations[-slot]
        assert mapping["token_count"] == len(tokenizer.encode(text, add_special_tokens=False))
        assert text in tokenizer.decode(ids[0, batch.batch["wm_use_source_slot"][0] == slot])
        assert set(mapping["token_indices"]) == set(range(mapping["token_count"]))


@pytest.mark.parametrize("text", [
    '<think>check the room</think>\n<action>go to drawer 1</action>',
    '<think>check café</think>\n<action>search[café mug]</action>',
])
def test_generated_bpe_splits_keep_original_query_coordinates(tokenizer, text):
    # Sampling can emit byte tokens instead of the tokenizer's preferred merges.
    byte_ids = {tokenizer.convert_ids_to_tokens(i): i for i in range(256)}
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    alphabet = bytes_to_unicode()
    original = [byte_ids[alphabet[b]] for b in text.encode('utf-8')]
    assert tokenizer.decode(original, clean_up_tokenization_spaces=False) == text
    assert tokenizer.encode(text, add_special_tokens=False) != original
    ids = torch.tensor([original + [tokenizer.eos_token_id]])
    action, think = collector(tokenizer)._build_action_query_masks(ids, torch.ones_like(ids))
    assert tokenizer.decode(ids[0, action[0]]) == text[text.index('<action>'):]
    assert tokenizer.decode(ids[0, think[0]]) == text.replace('\n', '')
    assert not action[0, -1] and not think[0, -1]


def mapping_inputs():
    slots = torch.zeros(4, 9, dtype=torch.int16)
    indices = torch.full((4, 9), -1)
    mass = torch.zeros(4, 12)
    for row, values in enumerate([[.375, .125, .25], [.125, .375, .25], [.5, .125, .125]], start=1):
        slots[row, 2:5] = row
        indices[row, 2:5] = torch.arange(3)
        mass[row, 2:5] = torch.tensor(values)
    target = torch.full((4, 6), -1)
    target[0, 1:4] = torch.arange(3)
    return dict(source_mass=mass, source_slot=slots, source_token_idx=indices,
                target_token_idx=target, target_mask=target >= 0,
                query_valid=torch.ones(4, dtype=torch.bool), traj_uid=['traj'] * 4, step_idx=np.arange(4))


def test_v4_random_preserves_each_minibatch():
    from verl.trainer.ppo.paw_use_weight import compute_paw_token_use, finalize_paw_v4_chunks

    inputs = mapping_inputs()
    full = compute_paw_token_use(**inputs, method="v4")
    random = compute_paw_token_use(**inputs, method="v4", ablation_mode="random")
    for actual, expected in zip(random[:2], full[:2]):
        torch.testing.assert_close(actual, expected)

    def run():
        chunks = [DataProto.from_dict({
            "wm_v4_read_mass": torch.tensor([.5, -1., .5]),
            "wm_use_token_resp": torch.tensor([[v, 0., 0.], [0., 0., 0.], [v, 0., 0.]]),
            "world_model_mask": torch.tensor([[0, 0, 1, 0, 1]] * 3),
        }) for v in (.25, .5)]
        finalize_paw_v4_chunks(chunks, 5, shuffle_rng=np.random.default_rng(42))
        return torch.stack([chunk.batch["wm_use_token_resp"] for chunk in chunks])

    result = run()
    assert torch.equal(result, run())
    assert result[:, :, 1].count_nonzero() == 0
    assert result[1, 2].count_nonzero() == 0
    assert result[0].sum() == 1 and result[1].sum() == 1
    assert result[0].count_nonzero() == 2 and result[1].count_nonzero() == 1
    assert result[:, 1].count_nonzero() > 0


def test_v4_global_weights_and_split_loss():
    from verl.trainer.ppo.paw_use_weight import compute_paw_token_use, finalize_paw_v4_chunks

    inputs = mapping_inputs()
    weights, masses, _ = compute_paw_token_use(**inputs, future_action_count=1, method="v4")
    # Mass .75, mean .25, the first token gets .75 * (1 - .25/.375).
    assert weights[0, 1].item() == pytest.approx(.25)
    assert masses.tolist() == [.75, -1, -1, -1]
    mask = torch.tensor([[0, 1, 1, 1], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0]])
    chunk = DataProto.from_dict({
        "wm_v4_read_mass": torch.tensor([.75, .25, -1, -1]),
        "wm_use_token_resp": torch.tensor([[0., .25, 0, 0], [0., .125, 0, 0],
                                           [0., 0, 0, 0], [0., 0, 0, 0]]),
        "world_model_mask": mask,
    })
    metrics = finalize_paw_v4_chunks([chunk], 3)
    weights = chunk.batch["wm_use_token_resp"]
    mask = chunk.batch["world_model_mask"]
    assert weights[:, 1].tolist() == [.5, .25, 0, 0]
    assert mask[-1].count_nonzero() == 0
    assert metrics["paw_use_v4/weight_mean"] == pytest.approx(.75 / 6)
    log_p = torch.full((4, 4), -2., requires_grad=True)
    loss = 0.
    for start, end in [(0, 1), (1, 3), (3, 4)]:
        loss += (end - start) / 4 * compute_world_model_loss(
            log_p[start:end], mask[start:end], loss_type="use_v4", token_weight=weights[start:end],
            v4_rows_per_token=chunk.meta_info["wm_v4_rows_per_token"])
    loss.backward()
    assert loss.item() == pytest.approx(.25)
    torch.testing.assert_close(log_p.grad[:, :-1], -weights[:, 1:] / 6)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_future_reads_average_before_filter(count):
    inputs = mapping_inputs()
    use, metrics = compute_paw_use_v3(**inputs, future_action_count=count)
    maps = inputs['source_mass'][1:count + 1, 2:5]
    mean = maps.mean(0)
    expected = mean.sum() * 3 * (mean - mean.mean()).clamp_min(0)
    torch.testing.assert_close(use[0, 1:4], expected)
    assert metrics['paw_use_v3/future_reads_mean'] == count
    if count == 2:
        assert use.sum() == 0
        assert (maps - maps.mean(-1, keepdim=True)).clamp_min(0).mean(0).sum() > 0


@pytest.mark.parametrize("missing", ["terminal", "no_query", "invisible", "unaligned"])
def test_invalid_future_reads_are_excluded_not_zero_filled(missing):
    inputs = mapping_inputs()
    if missing == 'terminal':
        inputs['step_idx'][2:] += 10
    elif missing == 'no_query':
        inputs['query_valid'][2:] = False
    elif missing == 'invisible':
        inputs['source_slot'][2:] = 0
    else:
        inputs['source_token_idx'][2:, 4] = -1
    use, metrics = compute_paw_use_v3(**inputs)
    torch.testing.assert_close(use[0, 1:4], torch.tensor([.28125, 0, 0]))
    assert metrics['paw_use_v3/future_reads_mean'] == 1
    inputs['query_valid'][:] = False
    use, _ = compute_paw_use_v3(**inputs)
    assert use.count_nonzero() == 0


def test_mapping_ignores_deduplicated_targets_and_survives_reordering():
    inputs = mapping_inputs()
    original, _ = compute_paw_use_v3(**inputs)
    order = torch.tensor([2, 0, 3, 1])
    permuted = {k: v[order] if isinstance(v, torch.Tensor) else np.asarray(v)[order]
                for k, v in inputs.items()}
    result, _ = compute_paw_use_v3(**permuted)
    torch.testing.assert_close(result, original[order])
    inputs['target_mask'].zero_()
    result, metrics = compute_paw_use_v3(**inputs)
    assert result.count_nonzero() == metrics['paw_use_v3/observation_count'] == 0


@pytest.mark.parametrize("u", [0., .001, .5, 3.])
@pytest.mark.parametrize("p", [.00001, .15, .8, .999])
def test_v3_gradient_matches_formula_and_detaches_use(p, u):
    log_p = torch.tensor([[math.log(p), 0.]], dtype=torch.float64, requires_grad=True)
    strength = torch.tensor([[0., u]], dtype=torch.float64, requires_grad=True)
    loss = compute_world_model_loss(log_p, torch.tensor([[0., 1.]]), loss_type='use_v3',
                                    use_v3=strength, cmae_threshold='must not read')
    loss.backward()
    expected = -p * math.log1p(u / p) / (2 * math.log(2))
    assert log_p.grad[0, 0].item() == pytest.approx(expected, abs=1e-12, rel=1e-7)
    assert strength.grad is None and torch.isfinite(loss)
    if u == 0:
        assert loss == 0 and log_p.grad.count_nonzero() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("empty", [False, True])
def test_v3_extreme_log_probs_have_finite_gradients(dtype, empty):
    log_p = torch.tensor([[-1000., -20., -.1, 0.]], dtype=dtype, requires_grad=True)
    mask = torch.zeros_like(log_p) if empty else torch.tensor([[0., 1., 1., 1.]])
    loss = compute_world_model_loss(log_p, mask, loss_type='use_v3',
                                    use_v3=torch.tensor([[0., 0., .001, .01]]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(log_p.grad).all()
    if empty:
        assert loss == 0 and log_p.grad.count_nonzero() == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('log_probability', [-50., -80.])
@pytest.mark.parametrize('strength', [0., 1e-30, 1e-8])
def test_v3_low_probability_tail_matches_finite_analytic_gradient(dtype, log_probability, strength):
    x = torch.tensor([[log_probability, 0.]], dtype=dtype, requires_grad=True)
    use = torch.tensor([[0., strength]])
    loss = compute_world_model_loss(x, torch.tensor([[0., 1.]]), loss_type='use_v3', use_v3=use)
    loss.backward()
    p = math.exp(x[0, 0].item())
    expected = -p * math.log1p(use[0, 1].item() / p) / (2 * math.log(2))
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert x.grad[0, 0].item() == pytest.approx(expected, rel=.01, abs=1e-38)
    if strength == 0:
        assert loss == 0 and x.grad.count_nonzero() == 0


@pytest.mark.parametrize('legacy', ['per_row_coef', 'token_q', 'token_weight'])
def test_v3_rejects_legacy_loss_inputs(legacy):
    with pytest.raises(ValueError, match='legacy'):
        compute_world_model_loss(torch.zeros(1, 2), torch.ones(1, 2), loss_type='use_v3',
                                 use_v3=torch.ones(1, 2), **{legacy: torch.ones(1, 2)})


def make_step(c, obs, prev, prev2, next_obs, step):
    history = ''
    for n, value in enumerate([prev2, prev]):
        if value is not None:
            history += f"[Observation {step - 1 + n}: '{value}', Action {step - 1 + n}: 'look']\n"
    text = history + f'Your current observation is: {obs}'
    _, rendered = c._render_user_prompt(text)
    prompt = c.tokenizer.encode(rendered, add_special_tokens=False)
    prompt = [c.tokenizer.pad_token_id] * (256 - len(prompt)) + prompt
    prompt = torch.tensor([prompt])
    attn = prompt.ne(c.tokenizer.pad_token_id).long()
    batch = DataProto.from_dict({'input_ids': prompt, 'attention_mask': attn})
    c._add_use_source_token_ids(batch, {'text': [text], 'anchor': [obs]}, [prev], [prev2])
    reply = '<think>Consider next step</think>\n<action> look </action>'
    response = torch.tensor([c.tokenizer.encode(reply, add_special_tokens=False) + [c.tokenizer.eos_token_id]])
    batch.batch['responses'] = response
    batch.batch['input_ids'] = torch.cat([prompt, response], 1)
    batch.batch['attention_mask'] = torch.cat([attn, torch.ones_like(response)], 1)
    batch.batch['position_ids'] = (batch.batch['attention_mask'].cumsum(1) - 1).clamp_min(0)
    a, b = c._build_action_query_masks(response, torch.ones_like(response))
    batch.batch['wm_action_query_mask'], batch.batch['wm_think_action_query_mask'] = a, b
    keep = c._compute_wm_append_keep_mask(batch, {'anchor': [next_obs]}, [True])
    c._append_observation_prediction(batch, {'anchor': [next_obs]}, keep)
    batch.non_tensor_batch.update(traj_uid=np.array(['traj']), step_idx=np.array([step]), active_masks=np.array([True]))
    return batch


@pytest.mark.parametrize('observations', [
    ['You are in the room.', 'You see a bowl 1 and an apple 2.', 'The door is open.',
     'You pick up the apple 2.', 'Done.'],
    ["'Search'", "'Back to Search' [SEP] 'B09KP78G37' [SEP] 'Blue Shirt' [SEP] '$15.99'",
     "'size' [SEP] 'small' [SEP] 'Buy Now'", "'Back to Search' [SEP] 'Buy Now'", "'Done'"],
])
@pytest.mark.parametrize("method", ["v3", "v4"])
def test_rollout_gather_probe_mapping_and_backward(tokenizer, observations, method):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer, _strip_wm_for_logprob, _restore_attention

    c = collector(tokenizer)
    c.config.actor_rollout_ref.actor.paw.use_weight.method = method
    rows = []
    for step in range(4):
        batch = make_step(c, observations[step], observations[step-1] if step else None,
                          observations[step-2] if step > 1 else None, observations[step+1], step)
        assert not batch.non_tensor_batch['paw_tgt_align_fail'][0]
        rows.extend(to_list_of_dict(batch))
    batch = c.gather_rollout_data([rows], np.array([0.]), np.array([4]), {}, np.array(['traj']), np.array([0.]))
    target = batch.batch['wm_tgt_token_idx_resp']
    wm_mask = batch.batch['wm_loss_mask_resp']
    assert torch.equal(target >= 0, wm_mask.bool())
    assert not batch.batch['wm_action_query_mask'][batch.batch['wm_obs_mask_resp'].bool()].any()
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer._paw_use_config = {'method': method, 'future_action_count': 3}
    metrics = {}
    trainer._prepare_observation_masks(batch, metrics, paw_enabled=True)
    batch.reorder(torch.tensor([2, 0, 3, 1]))
    saved = _strip_wm_for_logprob(batch)
    inputs = DataParallelPPOActor._obs_use_probe_inputs(batch.batch)
    model = tiny_model()
    valid = batch.batch['attention_mask'].bool()
    # Real tokenizer coordinates; a small vocabulary keeps the CPU model inexpensive.
    with ObsUseAttentionProbe(model, attention_layers=[0], num_bins=3, token_level=True) as probe:
        probe.set_micro_batch(**inputs)
        with torch.no_grad():
            model((batch.batch['input_ids'][valid] % 128)[None],
                  position_ids=batch.batch['position_ids'][valid][None], use_cache=False)
        batch.batch['wm_use_mass'] = probe.pop_result()
    _restore_attention(batch, saved)
    trainer._apply_paw_token_use(batch, metrics)
    if method == "v4":
        from verl.trainer.ppo.paw_use_weight import finalize_paw_v4_chunks
        finalize_paw_v4_chunks([batch], len(batch))
    use = batch.batch['wm_use_token_resp']
    assert use.shape == batch.batch['responses'].shape and use.sum() > 0
    assert use[batch.non_tensor_batch['step_idx'] == 3].sum() == 0
    assert metrics[f'paw_use_{method}/future_reads_mean'] == 1.5
    assert metrics[f'paw_use_{method}/unaligned_or_invisible_reads'] == 0
    ids = batch.batch['input_ids'] % 128
    logits = model(ids, attention_mask=batch.batch['attention_mask']).logits
    log_p = logits.log_softmax(-1).gather(-1, ids.roll(-1, 1)[..., None]).squeeze(-1)
    full_use = torch.nn.functional.pad(use, (ids.size(1) - use.size(1), 0))
    kwargs = {'use_v3': full_use} if method == "v3" else {
        'token_weight': full_use, 'v4_rows_per_token': batch.meta_info['wm_v4_rows_per_token']}
    loss = compute_world_model_loss(log_p, batch.batch['world_model_mask'], loss_type=f'use_{method}', **kwargs)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and loss > 0
    assert all(torch.isfinite(g).all() for g in grads) and any(g.count_nonzero() for g in grads)


@pytest.mark.parametrize('aggregation', ['token-mean', 'seq-mean-token-mean', 'seq-mean-token-sum'])
@pytest.mark.parametrize('all_zero_use', [False, True])
@pytest.mark.parametrize("method", ["v3", "v4"])
def test_actual_actor_update_has_finite_token_loss_without_reward_coefficient(monkeypatch, aggregation, all_zero_use, method):
    import verl.workers.actor.dp_actor as actor_module
    import verl.utils.debug.performance as performance

    # Exercise the real actor loss/backward/optimizer path on CPU, replacing only GPU utilities.
    monkeypatch.setattr(actor_module, 'get_torch_device', lambda: SimpleNamespace(current_device=lambda: 'cpu'))
    monkeypatch.setattr(performance, '_get_current_mem_info', lambda: ('0', '0', '0', '0'))
    monkeypatch.setattr(actor_module, 'logprobs_from_logits',
                        lambda logits, labels, **kwargs: logits.float().log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1))
    def reject_reward(*args, **kwargs):
        raise AssertionError('v3 reached reward coefficient')
    monkeypatch.setattr(actor_module, 'compute_paw_reward_coefficient', reject_reward)
    config = OmegaConf.load(Path(__file__).resolve().parents[3] / 'verl/trainer/config/ppo_trainer.yaml')
    actor_config = config.actor_rollout_ref.actor
    actor_config.update({'use_remove_padding': False, 'use_torch_compile': False,
                         'ppo_mini_batch_size': 2, 'ppo_micro_batch_size_per_gpu': 2,
                         'use_dynamic_bsz': False, 'ppo_epochs': 1, 'use_kl_loss': False,
                         'entropy_coeff': 0., 'loss_agg_mode': aggregation})
    actor_config.paw.update({'enabled': True, 'loss_type': f'use_{method}', 'reward_adaptive': True,
                            'cmae_threshold': 'unused', 'loss_coefficient': 1.})
    actor_config.paw.use_weight.update({'enabled': True, 'method': method})
    model = tiny_model()
    actor = DataParallelPPOActor(actor_config, model, torch.optim.Adam(model.parameters(), lr=.001))
    actor.device_name = 'cpu'
    ids = torch.tensor([[2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]])
    attention = torch.ones_like(ids)
    batch = DataProto.from_dict({
        'input_ids': ids, 'responses': ids[:, 2:], 'attention_mask': attention,
        'position_ids': torch.arange(6).expand(2, -1),
        'advantages': torch.ones(2, 4),
        'world_model_mask': torch.tensor([[0., 0., 0., 0., 1., 1.], [0., 0., 0., 0., 0., 0.]]),
        'wm_obs_mask_resp': torch.tensor([[0., 0., 1., 1.], [0., 0., 0., 0.]]),
        'wm_use_token_resp': torch.zeros(2, 4) if all_zero_use else torch.tensor([[0., 0., .05, .1], [0., 0., 0., 0.]]),
    }, meta_info={'temperature': 1.})
    if method == "v4":
        batch.meta_info["wm_v4_rows_per_token"] = 1.
    with torch.no_grad():
        _, old_log_prob = actor._forward_micro_batch(batch.batch, temperature=1.)
    batch.batch['old_log_probs'] = old_log_prob
    before = model.model.embed_tokens.weight.detach().clone()
    metrics = actor.update_policy(batch)
    assert metrics['actor/optimizer_updates'] == 1
    assert torch.isfinite(torch.tensor(metrics['actor/world_model_loss'])).all()
    if all_zero_use:
        assert metrics['actor/world_model_loss'] == [0.]
        if method == "v3":
            assert metrics['actor/paw_use_v3_grad_mass'] == [0.]
    else:
        assert metrics['actor/world_model_loss'][0] > 0
        if method == "v3":
            assert metrics['actor/paw_use_v3_grad_mass'][0] > 0
    assert not torch.equal(before, model.model.embed_tokens.weight)
    assert not any('reward_coef' in k or 'cmae_clip' in k for k in metrics)


def test_driver_disables_inherited_reward_adaptive(tokenizer, monkeypatch):
    import verl.trainer.ppo.ray_trainer as trainer_module
    trainer = trainer_module.RayPPOTrainer.__new__(trainer_module.RayPPOTrainer)
    trainer.config = collector(tokenizer).config
    def reject_lookup(*args):
        raise AssertionError('v3 requested reward normalization')
    monkeypatch.setattr(trainer_module, '_lookup_env_rmax', reject_lookup)
    trainer._set_task_mode()
    assert trainer._wm_ep_rmax is None


def test_target_alignment_failure_disables_only_wm_loss(tokenizer, monkeypatch):
    c = collector(tokenizer)
    original = c._build_llm_predict_turn_ids
    def misalign(*args):
        ids, start, length = original(*args)
        ids[start] = tokenizer.eos_token_id
        return ids, start, length
    monkeypatch.setattr(c, '_build_llm_predict_turn_ids', misalign)
    batch = make_step(c, 'Room.', None, None, 'Door.', 0)
    assert batch.non_tensor_batch['paw_tgt_align_fail'][0]
    assert batch.batch['wm_loss_mask_resp'].sum() == 0
    assert (batch.batch['wm_tgt_token_idx_resp'] == -1).all()
    assert batch.batch['wm_action_query_mask'].sum() > 0


def test_source_offset_transfer_preserves_attention_mass(tokenizer):
    c = collector(tokenizer)
    batch = make_step(c, "'size' [SEP] 'small'", "'Search'", None, "'Buy Now'", 1)
    for slot, mapping in batch.non_tensor_batch['wm_use_source_token_map'][0].items():
        positions = torch.tensor(mapping['positions'])
        indices = torch.tensor(mapping['token_indices'])
        weights = torch.tensor(mapping['weights'])
        totals = torch.zeros(batch.batch['wm_use_source_slot'].size(1))
        totals.index_add_(0, positions, weights)
        labelled = batch.batch['wm_use_source_slot'][0] == slot
        torch.testing.assert_close(totals[labelled], torch.ones_like(totals[labelled]))
        assert indices.unique().numel() == mapping['token_count']
    assert not batch.non_tensor_batch['paw_use_locate_fail'][0]


@pytest.mark.parametrize('p', [.01, .5, .99])
@pytest.mark.parametrize('u', [1e-8, 1e-6, .001, 10.])
def test_v3_small_strength_fp32_keeps_positive_loss_and_gradient(p, u):
    x = torch.tensor([[math.log(p), 0.]], requires_grad=True)
    loss = compute_world_model_loss(x, torch.tensor([[0., 1.]]), loss_type='use_v3',
                                    use_v3=torch.tensor([[0., u]]))
    loss.backward()
    expected_grad = -p * math.log1p(u/p) / (2 * math.log(2))
    reference = (math.log1p(u) + u*math.log1p((1-p)/(p+u)) - p*math.log1p(u/p)) / (2*math.log(2))
    assert loss > 0
    assert loss.item() == pytest.approx(reference, rel=1e-4, abs=1e-13)
    assert x.grad[0, 0].item() == pytest.approx(expected_grad, rel=1e-4, abs=1e-13)


@pytest.mark.parametrize('include_think', [False, True])
def test_actor_old_logprob_probe_matches_across_microbatches(monkeypatch, include_think):
    import verl.workers.actor.dp_actor as actor_module
    import verl.utils.debug.performance as performance
    from flash_attn import bert_padding

    monkeypatch.setattr(performance, '_get_current_mem_info', lambda: ('0', '0', '0', '0'))
    for name in ['index_first_axis', 'pad_input', 'rearrange', 'unpad_input']:
        monkeypatch.setattr(actor_module, name, getattr(bert_padding, name), raising=False)
    monkeypatch.setattr(actor_module, 'logprobs_from_logits',
                        lambda logits, labels, **kwargs: logits.float().log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1))
    model = tiny_model()
    original_forward = model.forward
    def packed_forward(input_ids, position_ids, **kwargs):
        # CPU equivalent of the per-sequence causal mask supplied by flash-attn varlen.
        seq = (position_ids[0] == 0).cumsum(0)
        valid = (seq[:, None] == seq[None, :]) & (position_ids[0, :, None] >= position_ids[0, None, :])
        mask = torch.zeros(1, 1, valid.size(0), valid.size(1)).masked_fill(~valid, torch.finfo(torch.float32).min)
        kwargs['attention_mask'] = mask
        return original_forward(input_ids=input_ids, position_ids=position_ids, **kwargs)
    monkeypatch.setattr(model, 'forward', packed_forward)
    config = OmegaConf.create({'use_remove_padding': True, 'use_torch_compile': False,
                               'ulysses_sequence_parallel_size': 1,
                               'paw': {'use_weight': {'enabled': True, 'method': 'v3',
                                                      'attention_layers': [0],
                                                      'include_think_in_query': include_think}}})
    actor = DataParallelPPOActor(config, model)
    ids = torch.arange(36).reshape(3, 12) + 1
    mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
                         [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                         [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    batch = DataProto.from_dict({
        'input_ids': ids, 'responses': ids[:, 8:], 'attention_mask': mask,
        'position_ids': (mask.cumsum(1) - 1).clamp_min(0),
        'wm_use_source_slot': torch.ones(3, 8),
        'wm_obs_mask_resp': torch.tensor([[0, 0, 1, 1]] * 3),
        'wm_action_query_mask': torch.tensor([[0, 1, 0, 0]] * 3),
        'wm_think_action_query_mask': torch.tensor([[1, 1, 0, 0]] * 3),
    }, meta_info={'temperature': 1., 'micro_batch_size': 1, 'use_dynamic_bsz': False, 'max_token_len': 12})
    reference = actor.compute_log_prob(batch, calculate_entropy=True, compute_obs_use=True)
    for micro_size, dynamic in [(2, False), (3, True)]:
        batch.meta_info.update(micro_batch_size=micro_size, use_dynamic_bsz=dynamic)
        got = actor.compute_log_prob(batch, calculate_entropy=True, compute_obs_use=True)
        for output_idx, (actual, expected) in enumerate(zip(got, reference)):
            # Log probabilities beyond the final action predict packed-row
            # boundaries and are deliberately excluded by the training mask.
            if output_idx < 2:
                valid_response = mask[:, 8:].bool()
                actual, expected = actual[valid_response], expected[valid_response]
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-3)


def test_source_slots_multiple_rows_and_identical_text_in_action(tokenizer):
    c = collector(tokenizer)
    current = ['Room.', "'size' [SEP] 'small'", 'Room.']
    previous = ['Old room.', "'Search'", 'Room.']
    older = ['Outside.', "'Back to Search'", 'Room.']
    contents, rows = [], []
    for now, prev, old in zip(current, previous, older):
        content = (f"[Observation 1: '{old}', Action 1: 'look']\n"
                   f"[Observation 2: '{prev}', Action 2: '{prev}']\n"
                   f"Your current observation is: {now}")
        contents.append(content)
        rows.append(tokenizer.encode(c._render_user_prompt(content)[1], add_special_tokens=False))
    width = max(map(len, rows)) + 3
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(row)) + row for row in rows])
    batch = DataProto.from_dict({'input_ids': ids, 'attention_mask': ids.ne(tokenizer.pad_token_id)})
    c._add_use_source_token_ids(batch, {'text': contents, 'anchor': current}, previous, older)
    assert not batch.non_tensor_batch['paw_use_locate_fail'].any()
    for row in range(3):
        for slot, value in enumerate([current[row], previous[row], older[row]], start=1):
            mapping = batch.non_tensor_batch['wm_use_source_token_map'][row][slot]
            assert mapping['token_count'] == len(tokenizer.encode(value, add_special_tokens=False))
            assert (batch.batch['wm_use_source_slot'][row] == slot).any()
    # The middle history observation precedes the repeated text inside Action 2.
    decoded_history = tokenizer.decode(ids[0, batch.batch['wm_use_source_slot'][0] == 2])
    assert 'Old room.' in decoded_history


def test_v3_filters_inactive_before_dedup(tokenizer):
    c = collector(tokenizer)
    reply = tokenizer.encode('<action>look</action>', add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = torch.tensor([[10, 11] + reply] * 2)
    batch = DataProto.from_dict({'input_ids': ids, 'responses': torch.tensor([reply] * 2),
                                'attention_mask': torch.ones_like(ids)})
    kept = c._compute_wm_append_keep_mask(batch, {'anchor': ['Room.', 'Room.']}, [False, True])
    assert kept.tolist() == [False, True]
    assert not batch.non_tensor_batch['wm_dedup_filter_filtered'].any()
