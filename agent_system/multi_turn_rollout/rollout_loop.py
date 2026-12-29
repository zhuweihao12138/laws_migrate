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

import torch
import numpy as np
import random
import hashlib
import re
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.multi_turn_rollout.paw_obs_segments import (
    SEG_TEXT_SEP,
    extract_action_text,
    get_obs_profile,
    token_seg_ids_from_offsets,
)
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.training_modes import observation_prediction_enabled

DIRECT_OBS_INSTRUCTION = "Do not think. Directly output the observation."

PREDICTION_PROMPTS = [
    "Given the history and state, what does this action cause?",
    "Given the current state, what happens after this action?",
    "Based on the history, what result follows this action?",
    "Based on the state, what observation follows this action?",
    "From this context and action, predict the result.",
    "From the history and action, predict the next observation.",
    "With this state and action, what happens next?",
    "With the prior context, what does this action lead to?",
    "After this action, what is the next state?",
    "After this action, what is observed next?",
    "Given the previous context, predict the outcome.",
    "Given the current context, predict the observation.",
    "Based on the current state, predict the result.",
    "Based on this action, what feedback follows?",
    "Using the history and state, predict what follows.",
    "Using the current state, predict the action result.",
    "What result does this action produce here?",
    "What observation does this action produce here?",
    "What follows from this action in this state?",
    "What does the environment return after this action?",
]

class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.
        
        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def _use_weight_config(self):
        """Return the ``paw.use_weight`` config when the use-weighted WM loss is on, else ``None``."""
        paw_config = self.config.actor_rollout_ref.actor.get("paw", {})
        if not paw_config.get("enabled", False):
            return None
        use_config = paw_config.get("use_weight", None) or {}
        return use_config if use_config.get("enabled", False) else None

    def _render_user_prompt(self, obs_content: str):
        """Return the chat and its templated prompt string for one user observation."""
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs
        )
        return chat, prompt_with_chat_template

    def _add_use_source_seg_ids(self, batch: DataProto, obs: dict, prev_anchors, max_segments: int) -> None:
        """Label prompt tokens with the observation segment they belong to.

        ``wm_use_seg_ids`` (bs, prompt_len): ``k + 1`` for segment k of the current
        observation o_s, ``K + k + 1`` for segment k of the latest history
        observation o_{s-1}, 0 elsewhere (K = ``max_segments``). The attention the
        response pays to these tokens is the "use" of o_s (by step s) and of
        o_{s-1} (by step s + 1) in the PaW use-weighted world-model loss.
        """
        input_ids = batch.batch["input_ids"]
        attention_mask = batch.batch["attention_mask"]
        bs, prompt_len = input_ids.shape
        profile = get_obs_profile(self.config.env.env_name)
        obs_texts = obs.get("text", obs.get("anchor"))
        anchors = obs.get("anchor")
        seg_ids = torch.zeros((bs, prompt_len), dtype=torch.int16)
        locate_fail = np.zeros(bs, dtype=bool)
        for i in range(bs):
            _, prompt_text = self._render_user_prompt(obs_texts[i] if obs_texts[i] is not None else "")
            encoded = self.tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
            token_ids = encoded["input_ids"]
            valid = attention_mask[i].bool().cpu()
            n_valid = int(valid.sum().item())
            if len(token_ids) != n_valid or input_ids[i].cpu()[valid].tolist() != token_ids:
                locate_fail[i] = True
                continue
            cur_obs = str(anchors[i]) if anchors is not None and anchors[i] is not None else None
            prev_obs = None
            if prev_anchors is not None and prev_anchors[i] is not None:
                prev_obs = str(prev_anchors[i])
            cur_pos, prev_pos = profile.locate(prompt_text, cur_obs, prev_obs)

            row = [0] * len(token_ids)
            if cur_pos is None:
                locate_fail[i] = True
            else:
                spans, _ = profile.split(cur_obs, max_segments)
                row = token_seg_ids_from_offsets(encoded["offset_mapping"], spans, cur_pos, 0)
            if prev_obs is not None:
                if prev_pos is None:
                    locate_fail[i] = True
                else:
                    spans, _ = profile.split(prev_obs, max_segments)
                    prev_row = token_seg_ids_from_offsets(encoded["offset_mapping"], spans, prev_pos, max_segments)
                    row = [a if a else b for a, b in zip(row, prev_row)]
            seg_ids[i, prompt_len - n_valid:] = torch.tensor(row, dtype=torch.int16)
        batch.batch["wm_use_seg_ids"] = seg_ids.to(input_ids.device)
        batch.non_tensor_batch["paw_use_locate_fail"] = locate_fail

    def _add_use_source_token_ids(self, batch: DataProto, obs: dict, prev_anchors, prev2_anchors) -> None:
        """Label current and two history observations with source slots and token indices for v3."""
        input_ids = batch.batch["input_ids"]
        attention_mask = batch.batch["attention_mask"]
        bs, prompt_len = input_ids.shape
        obs_texts = obs.get("text", obs.get("anchor"))
        anchors = obs.get("anchor")
        slots = torch.zeros((bs, prompt_len), dtype=torch.int16)
        token_indices = torch.full((bs, prompt_len), -1, dtype=torch.int32)
        locate_fail = np.zeros(bs, dtype=bool)
        source_maps = np.empty(bs, dtype=object)
        source_maps[:] = [{} for _ in range(bs)]
        is_search = self.config.env.env_name.lower() == "search"

        def locate_positions(prompt_text, values):
            marker = prompt_text.rfind("current observation is: ")
            if marker < 0:
                return [None] * len(values)
            current = marker + len("current observation is: ")
            found = [current if values[0] and prompt_text.startswith(values[0], current) else None]
            # Match observation fields only, never identical text in an action or instruction.
            history_fields = list(re.finditer(r"\[Observation \d+: '", prompt_text[:marker]))
            for offset, value in enumerate(values[1:], start=1):
                base = history_fields[-offset].end() if len(history_fields) >= offset else None
                found.append(base if base is not None and value and prompt_text.startswith(value, base) else None)
            return found

        for i in range(bs):
            current = str(anchors[i]) if anchors is not None and anchors[i] is not None else ""
            history = [
                current,
                str(prev_anchors[i]) if prev_anchors is not None and prev_anchors[i] is not None else "",
                str(prev2_anchors[i]) if prev2_anchors is not None and prev2_anchors[i] is not None else "",
            ]
            _, prompt_text = self._render_user_prompt(obs_texts[i] if obs_texts[i] is not None else "")
            encoded = self.tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
            valid = attention_mask[i].bool().cpu()
            n_valid = int(valid.sum().item())
            encoded_ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            if n_valid and len(encoded_ids) > n_valid and self.config.data.get("truncation") == "left":
                encoded_ids = encoded_ids[-n_valid:]
                offsets = offsets[-n_valid:]
            if len(encoded_ids) != n_valid or input_ids[i].cpu()[valid].tolist() != encoded_ids:
                locate_fail[i] = True
                continue
            if is_search:
                content_start = prompt_text.rfind(obs_texts[i])
                starts = obs["source_observation_starts"][i]
                prompt_positions = [content_start + start if content_start >= 0 and start is not None else None
                                    for start in starts]
            else:
                prompt_positions = locate_positions(prompt_text, history)
            row_slots = [0] * n_valid
            row_indices = [-1] * n_valid
            for slot, value in enumerate(history, start=1):
                if not value or prompt_positions[slot - 1] is None:
                    continue
                base = prompt_positions[slot - 1]
                if not prompt_text.startswith(value, base):
                    locate_fail[i] = True
                    continue
                obs_encoded = self.tokenizer(value, add_special_tokens=False, return_offsets_mapping=True)
                obs_offsets = [tuple(pair) for pair in obs_encoded["offset_mapping"]]
                token_positions = [
                    j for j, (a, b) in enumerate(offsets)
                    if b > a and b > base and a < base + len(value)
                ]
                relative_offsets = [
                    (max(0, offsets[j][0] - base),
                     min(len(value), offsets[j][1] - base))
                    for j in token_positions
                ]
                # BPE can change at the quotes/spaces surrounding an observation.
                # Transfer each source token's mass by character overlap, preserving
                # its total mass instead of guessing one target index.
                positions, target_ids, weights = [], [], []
                covered = set()
                valid_map = True
                target_cursor = 0
                for j, (left, right) in zip(token_positions, relative_offsets):
                    while target_cursor < len(obs_offsets) and obs_offsets[target_cursor][1] <= left:
                        target_cursor += 1
                    overlaps = []
                    k = target_cursor
                    while k < len(obs_offsets) and obs_offsets[k][0] < right:
                        oa, ob = obs_offsets[k]
                        overlap = max(0, min(right, ob) - max(left, oa))
                        if overlap:
                            overlaps.append((k, overlap))
                        k += 1
                    total = sum(overlap for _, overlap in overlaps)
                    if total <= 0:
                        valid_map = False
                        break
                    row_slots[j] = slot
                    row_indices[j] = max(overlaps, key=lambda pair: pair[1])[0]
                    for token_idx, overlap in overlaps:
                        positions.append(prompt_len - n_valid + j)
                        target_ids.append(token_idx)
                        weights.append(overlap / total)
                        covered.add(token_idx)
                if not valid_map or len(covered) != len(obs_offsets) or not obs_offsets:
                    locate_fail[i] = True
                    for j in token_positions:
                        row_slots[j], row_indices[j] = 0, -1
                    continue
                source_maps[i][slot] = {
                    "positions": positions, "token_indices": target_ids, "weights": weights,
                    "token_count": len(obs_offsets),
                }
            if current and not any(slot == 1 for slot in row_slots):
                locate_fail[i] = True
            slots[i, prompt_len - n_valid:] = torch.tensor(row_slots, dtype=torch.int16)
            token_indices[i, prompt_len - n_valid:] = torch.tensor(row_indices, dtype=torch.int32)
        batch.batch["wm_use_source_slot"] = slots.to(input_ids.device)
        batch.batch["wm_use_source_token_idx"] = token_indices.to(input_ids.device)
        batch.non_tensor_batch["paw_use_locate_fail"] = locate_fail
        batch.non_tensor_batch["wm_use_source_token_map"] = source_maps

    def _compute_wm_append_keep_mask(self, batch: DataProto, next_obs: dict, active_masks=None) -> torch.Tensor:
        """Select unique, high-uncertainty transitions for PaW supervision."""
        responses = batch.batch["responses"]
        raw_obs_texts = next_obs.get("anchor", next_obs.get("text", None))
        batch_size = responses.size(0)
        device = responses.device
        keep = torch.ones(batch_size, dtype=torch.bool, device=device)
        paw_config = self.config.actor_rollout_ref.actor.get("paw", {})
        use_config = paw_config.get("use_weight", None) or {}
        token_level_use = bool(use_config.get("enabled", False)) and use_config.get("method", "legacy") in {"v3", "v4"}
        if token_level_use or paw_config.get("selector_valid_only", False):
            if active_masks is None and not token_level_use:
                raise ValueError("PaW selector_valid_only requires pre-action active_masks.")
            active = torch.ones_like(keep) if active_masks is None else torch.as_tensor(active_masks, dtype=torch.bool, device=device)
            if active.shape != (batch_size,):
                raise ValueError(f"Expected active_masks with shape ({batch_size},), got {tuple(active.shape)}.")
            raw_obs_texts, missing_observation, _, no_eos = self._observation_prediction_inputs(batch, next_obs)
            keep &= active & torch.as_tensor(~(missing_observation | no_eos), device=device)

        input_ids = batch.batch["input_ids"]
        attention_mask = batch.batch["attention_mask"]
        seen = set()
        dedup_filtered = np.zeros(batch_size, dtype=bool)
        for i in range(batch_size):
            if not keep[i].item():
                continue
            ids_bytes = input_ids[i][attention_mask[i] > 0].detach().cpu().numpy().tobytes()
            if raw_obs_texts is not None:
                obs_text = raw_obs_texts[i] if isinstance(raw_obs_texts[i], str) else str(raw_obs_texts[i])
                ids_bytes += b"\xffpaw_obs\xff" + obs_text.encode("utf-8", errors="replace")
            transition_hash = hashlib.sha1(ids_bytes).digest()
            if transition_hash in seen:
                keep[i] = False
                dedup_filtered[i] = True
            else:
                seen.add(transition_hash)

        if token_level_use:
            batch.non_tensor_batch["wm_append_keep"] = keep.detach().cpu().numpy().astype(bool)
            batch.non_tensor_batch["wm_dedup_filter_filtered"] = dedup_filtered
            batch.non_tensor_batch["wm_selector_eligible"] = keep.detach().cpu().numpy().astype(bool)
            batch.non_tensor_batch["wm_selector_kept"] = keep.detach().cpu().numpy().astype(bool)
            batch.non_tensor_batch["wm_selector_score"] = np.full(batch_size, np.nan, dtype=np.float32)
            batch.non_tensor_batch["wm_selector_threshold"] = np.full(batch_size, np.nan, dtype=np.float32)
            return keep

        rollout_log_probs = batch.batch.get("rollout_log_probs")
        if rollout_log_probs is None:
            raise KeyError("PaW transition selection requires rollout_log_probs.")

        selection_ratio = float(paw_config.get("selection_ratio", 0.75))
        if not 0.0 < selection_ratio <= 1.0:
            raise ValueError(f"paw.selection_ratio must be in (0, 1], got {selection_ratio}.")

        eligible = keep.detach().cpu().numpy().astype(bool)
        response_mask = attention_mask[:, -responses.size(1):].float()
        action_token_count = response_mask.sum(dim=1).clamp(min=1)
        uncertainty_score = -(rollout_log_probs * response_mask).sum(dim=1) / action_token_count
        eligible_rows = keep.nonzero(as_tuple=True)[0]
        selected = torch.zeros_like(keep)
        threshold = torch.tensor(float("nan"), dtype=uncertainty_score.dtype, device=device)
        if eligible_rows.numel() > 0:
            selected_count = max(1, int(eligible_rows.numel() * selection_ratio))
            selected_count = min(selected_count, eligible_rows.numel())
            selected_indices = uncertainty_score[eligible_rows].topk(selected_count).indices
            selected[eligible_rows[selected_indices]] = True
            threshold = uncertainty_score[eligible_rows[selected_indices]].min()
        keep &= selected

        batch.non_tensor_batch["wm_append_keep"] = keep.detach().cpu().numpy().astype(bool)
        batch.non_tensor_batch["wm_dedup_filter_filtered"] = dedup_filtered
        batch.non_tensor_batch["wm_selector_eligible"] = eligible
        batch.non_tensor_batch["wm_selector_kept"] = keep.detach().cpu().numpy().astype(bool)
        batch.non_tensor_batch["wm_selector_score"] = uncertainty_score.detach().cpu().numpy().astype(np.float32)
        batch.non_tensor_batch["wm_selector_threshold"] = np.full(
            batch_size, float(threshold.detach().cpu().item()), dtype=np.float32
        )
        return keep

    def _observation_prediction_inputs(self, batch: DataProto, next_obs: dict):
        """Resolve observation targets and EOS eligibility shared by selection and append."""
        raw_obs_texts = next_obs.get("anchor", next_obs.get("text"))
        if raw_obs_texts is None:
            raw_obs_texts = next_obs.get("text")
        responses = batch.batch["responses"]
        bs, resp_len = responses.shape
        if raw_obs_texts is None:
            raw_obs_texts = [None] * bs
        if len(raw_obs_texts) != bs:
            raise ValueError(f"Expected {bs} next observations, got {len(raw_obs_texts)}.")
        missing_observation = np.array(
            [text is None or (isinstance(text, str) and not text.strip()) for text in raw_obs_texts], dtype=bool
        )
        actual_resp_lens = batch.batch["attention_mask"][:, -resp_len:].sum(dim=1).int()
        eos_positions = []
        for i in range(bs):
            valid_response = responses[i, :actual_resp_lens[i].item()]
            positions = (valid_response == self.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            eos_positions.append(int(positions[0].item()) if positions.numel() else None)
        no_eos = np.array([position is None for position in eos_positions], dtype=bool)
        return raw_obs_texts, missing_observation, eos_positions, no_eos

    def _build_action_query_masks(self, responses: torch.Tensor, response_mask: torch.Tensor):
        """Locate the final action and optional preceding think blocks in original token coordinates."""
        is_search = self.config.env.env_name.lower() == "search"
        if is_search:
            from agent_system.environments.env_package.search.projection import find_search_action_block

        action_mask = torch.zeros_like(responses, dtype=torch.bool)
        think_action_mask = torch.zeros_like(responses, dtype=torch.bool)
        for i in range(responses.size(0)):
            positions = response_mask[i].bool().nonzero(as_tuple=True)[0]
            ids = responses[i, positions].detach().cpu().tolist()
            if self.tokenizer.eos_token_id in ids:
                end = ids.index(self.tokenizer.eos_token_id)
                positions, ids = positions[:end], ids[:end]
            decoded = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            encoded = self.tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
            offsets = encoded["offset_mapping"]
            if encoded["input_ids"] != ids:
                # Generated BPE splits need not match a fresh encoding. Recover
                # offsets from the original prefixes, including split UTF-8.
                offsets, start = [], 0
                for end in range(1, len(ids) + 1):
                    prefix = self.tokenizer.decode(
                        ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )
                    stable = prefix.rstrip("\ufffd")
                    if "\ufffd" in decoded or not decoded.startswith(stable) or len(stable) < start:
                        offsets = None
                        break
                    stop = len(stable) + int(len(stable) < len(prefix))
                    offsets.append((start, stop))
                    start = len(stable)
                if offsets is None or start != len(decoded):
                    continue
            if is_search:
                action = find_search_action_block(decoded)
            else:
                actions = list(re.finditer(r"<action>(.*?)</action>", decoded, re.S | re.I))
                action = actions[-1] if actions else None
            if action is None or not action.group(1).strip():
                continue
            think_spans = [m.span() for m in re.finditer(
                r"<think>.*?</think>", decoded[:action.start()], re.S | re.I
            )]
            for j, (a, b) in enumerate(offsets):
                if b <= a:
                    continue
                in_action = b > action.start() and a < action.end()
                in_think = any(b > left and a < right for left, right in think_spans)
                action_mask[i, positions[j]] = in_action
                think_action_mask[i, positions[j]] = in_action or in_think
        return action_mask, think_action_mask

    def _append_observation_prediction(self, batch: DataProto, next_obs: dict, wm_append_keep: torch.Tensor = None) -> DataProto:
        """Append a prediction request and the next observation after the action.

        The entire appended turn is excluded from the policy loss, while only
        the assistant observation answer is used for world-model supervision.
        """
        raw_obs_texts, missing_observation, eos_positions, no_eos = self._observation_prediction_inputs(batch, next_obs)

        responses = batch.batch['responses']
        input_ids = batch.batch['input_ids']
        attention_mask = batch.batch['attention_mask']
        position_ids = batch.batch['position_ids']
        bs, resp_len = responses.shape
        prompt_len = input_ids.shape[1] - resp_len
        device = input_ids.device
        pad_token_id = self.tokenizer.pad_token_id
        if wm_append_keep is None:
            wm_append_keep = torch.ones(bs, dtype=torch.bool, device=device)
        actual_resp_lens = attention_mask[:, prompt_len:].sum(dim=1).int()
        wm_append_keep = wm_append_keep.to(device=device, dtype=torch.bool) & torch.as_tensor(
            ~(missing_observation | no_eos), device=device
        )
        batch.non_tensor_batch['wm_missing_observation'] = missing_observation
        batch.non_tensor_batch['wm_action_no_eos'] = no_eos
        use_config = self._use_weight_config()
        token_level_use = use_config is not None and use_config.get("method", "legacy") in {"v3", "v4"}
        legacy_use = use_config is not None and not token_level_use
        max_segments = int(use_config.get("max_segments", 64)) if legacy_use else 0
        split_segments = get_obs_profile(self.config.env.env_name).split if legacy_use else None
        all_answer_seg_ids = [[] for _ in range(bs)]  # segment id + 1 of each observation token in the answer
        seg_texts = np.full(bs, "", dtype=object)
        align_fail = np.zeros(bs, dtype=bool)
        seg_truncated = np.zeros(bs, dtype=bool)

        all_turn_ids = []
        all_turn_lens = []
        all_answer_starts = []  # answer start offset inside the appended turn
        all_answer_lens = []  # length of answer part only (obs_text + <|im_end|>)
        all_answer_token_counts = []
        for i, text in enumerate(raw_obs_texts):
            if not wm_append_keep[i].item():
                all_turn_ids.append([])
                all_turn_lens.append(0)
                all_answer_starts.append(0)
                all_answer_lens.append(0)
                all_answer_token_counts.append(0)
                continue
            t = text if isinstance(text, str) else str(text)
            turn_ids, answer_start, answer_len = self._build_llm_predict_turn_ids(
                random.choice(PREDICTION_PROMPTS),
                t,
            )
            all_turn_ids.append(turn_ids)
            all_turn_lens.append(len(turn_ids))
            all_answer_starts.append(answer_start)
            all_answer_lens.append(answer_len)
            all_answer_token_counts.append(0)
            self._check_prediction_context(batch, i, prompt_len, eos_positions[i] + 1, len(turn_ids))
            if token_level_use:
                obs_ids = self.tokenizer.encode(t, add_special_tokens=False)
                if obs_ids and len(obs_ids) <= answer_len and turn_ids[answer_start:answer_start + len(obs_ids)] == obs_ids:
                    all_answer_token_counts[-1] = len(obs_ids)
                else:
                    align_fail[i] = True
            elif legacy_use:
                encoded = self.tokenizer(t, add_special_tokens=False, return_offsets_mapping=True)
                obs_ids = encoded["input_ids"]
                if len(obs_ids) <= answer_len and turn_ids[answer_start:answer_start + len(obs_ids)] == obs_ids:
                    spans, seg_truncated[i] = split_segments(t, max_segments)
                    all_answer_seg_ids[i] = token_seg_ids_from_offsets(encoded["offset_mapping"], spans)
                    seg_texts[i] = SEG_TEXT_SEP.join(t[a:b] for a, b in spans)
                else:
                    align_fail[i] = True

        max_turn_len = max(all_turn_lens) if all_turn_lens else 0
        turn_ids_padded = torch.full((bs, max_turn_len), pad_token_id, dtype=input_ids.dtype, device=device)
        for i, ids in enumerate(all_turn_ids):
            if ids:
                turn_ids_padded[i, :len(ids)] = torch.tensor(ids, dtype=input_ids.dtype, device=device)

        new_resp_len = resp_len + max_turn_len

        # Extend tensors
        new_responses = torch.full((bs, new_resp_len), pad_token_id, dtype=responses.dtype, device=device)
        new_responses[:, :resp_len] = responses

        new_input_ids = torch.full((bs, prompt_len + new_resp_len), pad_token_id, dtype=input_ids.dtype, device=device)
        new_input_ids[:, :prompt_len + resp_len] = input_ids

        new_attn_mask = torch.zeros((bs, prompt_len + new_resp_len), dtype=attention_mask.dtype, device=device)
        new_attn_mask[:, :prompt_len + resp_len] = attention_mask

        new_pos_ids = torch.zeros((bs, prompt_len + new_resp_len), dtype=position_ids.dtype, device=device)
        new_pos_ids[:, :prompt_len + resp_len] = position_ids

        wm_obs_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)
        wm_loss_mask_resp = torch.zeros((bs, new_resp_len), dtype=torch.float32, device=device)
        wm_tgt_seg_resp = torch.zeros((bs, new_resp_len), dtype=torch.int16, device=device)
        wm_tgt_token_idx_resp = torch.full((bs, new_resp_len), -1, dtype=torch.int32, device=device)
        old_action_query = batch.batch.get("wm_action_query_mask")
        old_think_action_query = batch.batch.get("wm_think_action_query_mask")
        wm_action_query_mask = torch.zeros((bs, new_resp_len), dtype=torch.bool, device=device)
        wm_think_action_query_mask = torch.zeros((bs, new_resp_len), dtype=torch.bool, device=device)
        if old_action_query is not None:
            wm_action_query_mask[:, :resp_len] = old_action_query
        if old_think_action_query is not None:
            wm_think_action_query_mask[:, :resp_len] = old_think_action_query

        for i in range(bs):
            if not wm_append_keep[i].item():
                continue
            arl = actual_resp_lens[i].item()
            tl = all_turn_lens[i]
            ans_start = all_answer_starts[i]
            al = all_answer_lens[i]  # answer part length
            if tl <= 0:
                continue

            eos_pos = eos_positions[i]

            insert_pos = eos_pos + 1

            # Truncate if not enough room
            avail = new_resp_len - insert_pos
            if avail <= 0:
                continue
            tl_actual = min(tl, avail)

            new_responses[i, insert_pos:insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_input_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = turn_ids_padded[i, :tl_actual]
            new_attn_mask[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = 1

            last_pos = position_ids[i, prompt_len + eos_pos] if eos_pos < arl else position_ids[i, prompt_len + arl - 1]
            new_pos_ids[i, prompt_len + insert_pos:prompt_len + insert_pos + tl_actual] = (
                last_pos + 1 + torch.arange(tl_actual, device=device)
            )

            # Policy exclusion mask: entire appended portion (ask + answer)
            wm_obs_mask_resp[i, insert_pos:insert_pos + tl_actual] = 1.0

            # WM loss mask: only the assistant answer part
            answer_start = insert_pos + ans_start
            al_actual = min(al, new_resp_len - answer_start) if answer_start < new_resp_len else 0
            if al_actual > 0:
                if not token_level_use:
                    wm_loss_mask_resp[i, answer_start:answer_start + al_actual] = 1.0
                token_count = min(all_answer_token_counts[i], al_actual)
                if token_level_use and token_count != all_answer_token_counts[i]:
                    align_fail[i] = True
                if token_level_use and token_count > 0 and not align_fail[i]:
                    wm_loss_mask_resp[i, answer_start:answer_start + token_count] = 1.0
                    wm_tgt_token_idx_resp[i, answer_start:answer_start + token_count] = torch.arange(
                        token_count, device=device, dtype=torch.int32
                    )
                if use_config is not None and use_config.get("method", "legacy") not in {"v3", "v4"}:
                    answer_seg_ids = all_answer_seg_ids[i][:al_actual]
                    if answer_seg_ids:
                        wm_tgt_seg_resp[i, answer_start:answer_start + len(answer_seg_ids)] = torch.tensor(
                            answer_seg_ids, dtype=torch.int16, device=device
                        )

        batch.batch['responses'] = new_responses
        batch.batch['input_ids'] = new_input_ids
        batch.batch['attention_mask'] = new_attn_mask
        batch.batch['position_ids'] = new_pos_ids
        batch.batch['wm_obs_mask_resp'] = wm_obs_mask_resp
        batch.batch['wm_loss_mask_resp'] = wm_loss_mask_resp
        if use_config is not None and use_config.get("method", "legacy") in {"v3", "v4"}:
            batch.batch['wm_tgt_token_idx_resp'] = wm_tgt_token_idx_resp
            batch.non_tensor_batch['paw_tgt_align_fail'] = align_fail
        if use_config is not None and use_config.get("method", "legacy") in {"v3", "v4"}:
            batch.batch['wm_action_query_mask'] = wm_action_query_mask
            batch.batch['wm_think_action_query_mask'] = wm_think_action_query_mask
        batch.non_tensor_batch['wm_aux_empty'] = (wm_loss_mask_resp.sum(dim=1) == 0).detach().cpu().numpy()
        if use_config is not None and use_config.get("method", "legacy") not in {"v3", "v4"}:
            batch.batch['wm_tgt_seg_resp'] = wm_tgt_seg_resp
            batch.non_tensor_batch['paw_seg_texts'] = seg_texts
            batch.non_tensor_batch['paw_tgt_align_fail'] = align_fail
            batch.non_tensor_batch['paw_seg_truncated'] = seg_truncated

        if 'rollout_log_probs' in batch.batch:
            old_log_probs = batch.batch['rollout_log_probs']
            new_log_probs = torch.full((bs, new_resp_len), -1.0, dtype=old_log_probs.dtype, device=device)
            new_log_probs[:, :resp_len] = old_log_probs
            batch.batch['rollout_log_probs'] = new_log_probs

        return batch

    def _check_prediction_context(self, batch, row: int, prompt_len: int, action_len: int, turn_len: int) -> None:
        """Check the actor model capacity against tokens, excluding left padding."""
        runtime = getattr(batch, 'meta_info', {}).get('task_runtime', {})
        model_limit = runtime.get('model_max_length')
        if model_limit is None:
            model_config = getattr(self.config.actor_rollout_ref, 'model', None)
            if model_config is not None:
                override = model_config.get('override_config', {}) if hasattr(model_config, 'get') else getattr(
                    model_config, 'override_config', {}
                )
                if override is not None:
                    model_limit = override.get('max_position_embeddings') if hasattr(override, 'get') else getattr(
                        override, 'max_position_embeddings', None
                    )
        if model_limit is None:
            return
        valid_prompt_len = int(batch.batch['attention_mask'][row, :prompt_len].sum().item())
        actual_length = valid_prompt_len + action_len + turn_len
        if actual_length > int(model_limit):
            env_config = getattr(self.config, 'env', None)
            task = runtime.get('task_id', runtime.get('task_name', getattr(env_config, 'env_name', 'unknown')))
            raise ValueError(
                f"Observation prediction for task {task!r}, row {row}, has {actual_length} tokens "
                f"(prompt={valid_prompt_len}, action={action_len}, prediction={turn_len}), "
                f"exceeding model context capacity {model_limit}."
            )

    @staticmethod
    def _strip_qwen3_auto_think_before(text: str, marker: str) -> str:
        """Remove the empty ``<think>\\n\\n</think>\\n\\n`` block that the Qwen3
        chat template auto-injects right before the LAST assistant message's
        content.

        Background: Qwen3's template renders the *last* assistant message as
        ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{content}<|im_end|>\\n``
        regardless of ``enable_thinking``, while the *same* assistant message
        in a non-last position is rendered as ``<|im_start|>assistant\\n{content}<|im_end|>\\n``.
        This breaks prefix-based slicing in ``_build_llm_predict_turn_ids``
        because the dummy assistant is rendered last in ``prefix_messages`` but
        non-last in ``full_messages``.

        For tokenizers that do not perform this injection (e.g. Qwen2.5), the
        target pattern simply will not appear and ``text`` is returned
        unchanged, so this helper is safe to call universally.
        """
        AUTO_THINK = "<think>\n\n</think>\n\n"
        target = AUTO_THINK + marker
        if target in text:
            return text.replace(target, marker, 1)
        return text

    def _build_llm_predict_turn_ids(self, ask_text: str, obs_text: str):
        """Build prediction-turn token ids with the tokenizer's native chat template."""
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        ask_content = f"{ask_text}\n{DIRECT_OBS_INSTRUCTION}"

        DUMMY_USER_MARKER = "__paw_dummy_user__"
        DUMMY_ASSISTANT_MARKER = "__paw_dummy_assistant__"

        prefix_messages = [
            {"role": "user", "content": DUMMY_USER_MARKER},
            {"role": "assistant", "content": DUMMY_ASSISTANT_MARKER},
        ]
        ask_messages = prefix_messages + [
            {"role": "user", "content": ask_content},
        ]
        full_messages = ask_messages + [
            {"role": "assistant", "content": obs_text},
        ]

        prefix_text = self.tokenizer.apply_chat_template(
            prefix_messages,
            add_generation_prompt=False,
            tokenize=False,
            **apply_chat_template_kwargs,
        )
        before_answer_text = self.tokenizer.apply_chat_template(
            ask_messages,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs,
        )
        full_text = self.tokenizer.apply_chat_template(
            full_messages,
            add_generation_prompt=False,
            tokenize=False,
            **apply_chat_template_kwargs,
        )

        # Qwen3-specific compensation: when the dummy assistant is the *last*
        # message (as in ``prefix_messages``) the chat template auto-injects an
        # empty ``<think>...</think>`` block before its content. The same
        # dummy assistant is non-last in ``full_messages`` so no injection
        # happens there. Strip the auto-injection so ``prefix_text`` is a true
        # prefix of ``full_text``. No-op for tokenizers without this behaviour
        # (Qwen2.5 etc.).
        prefix_text = self._strip_qwen3_auto_think_before(prefix_text, DUMMY_ASSISTANT_MARKER)

        # Rollout responses contain the assistant EOS token, but not necessarily
        # template whitespace after it. Keep that separator in the appended turn.
        prefix_boundary_text = prefix_text.rstrip()

        if not full_text.startswith(prefix_boundary_text):
            raise ValueError("Failed to split llm_predict chat template at prefix.")
        if not full_text.startswith(before_answer_text):
            raise ValueError("Failed to split llm_predict chat template at assistant answer.")

        appended_text = full_text[len(prefix_boundary_text):]
        ask_part = before_answer_text[len(prefix_boundary_text):]
        answer_part = full_text[len(before_answer_text):]

        turn_ids = self.tokenizer.encode(appended_text, add_special_tokens=False)
        answer_start = len(self.tokenizer.encode(ask_part, add_special_tokens=False))
        answer_len = len(self.tokenizer.encode(answer_part, add_special_tokens=False))
        return turn_ids, answer_start, answer_len

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images) 
        into a format processable by the model.
        
        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]
        
        # Get observation components
        obs_texts = obs.get('text', None)
        obs_images = obs.get('image', None)
        obs_anchors = obs.get('anchor', None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content: 
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ''
        if obs_text is not None:
            obs_content += obs_text
        else:
            print(f"Warning: No text observation found!")

        # Apply chat template
        chat, prompt_with_chat_template = self._render_user_prompt(obs_content)
        
        # Initialize return dict
        row_dict = {}
        
        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                                self.processor.image_token)

        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            if "Qwen3VLProcessor" in self.processor.__class__.__name__:
                from verl.models.transformers.qwen3_vl import get_rope_index
            else:
                from verl.models.transformers.qwen2_vl import get_rope_index

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_length)
            valid_mask = attention_mask[0].bool()
            text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            position_ids = [torch.cat((text_position_ids, vision_position_ids), dim=0)]  # (1, 4, seq_length)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")

        # Build final output dict
        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source
        })

        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch


    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)
        
        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    if 'diagnostic_task_id' in data:
                        values = success.get('success_rate')
                        data['diagnostic_success'] = bool(values[bs]) if values is not None else None
                    if 'paw_log_instruction' in data:
                        success_values = success.get('success_rate')
                        data['paw_log_success'] = bool(success_values[bs]) if success_values is not None else None
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
            
        # Pad tensors to uniform sizes before collating (different steps may
        # have different sequence lengths when obs tokens are appended)
        if effective_batch:
            tensor_max_sizes = {}
            for data in effective_batch:
                for key, val in data.items():
                    if isinstance(val, torch.Tensor) and val.dim() >= 1:
                        cur_max = tensor_max_sizes.get(key, 0)
                        tensor_max_sizes[key] = max(cur_max, val.shape[0])
            pad_value_map = {
                'input_ids': self.tokenizer.pad_token_id, 'responses': self.tokenizer.pad_token_id,
                'wm_tgt_token_idx_resp': -1, 'wm_use_source_token_idx': -1,
            }
            for data in effective_batch:
                for key, val in data.items():
                    if isinstance(val, torch.Tensor) and val.dim() >= 1:
                        target_len = tensor_max_sizes[key]
                        if val.shape[0] < target_len:
                            pad_val = pad_value_map.get(key, 0)
                            data[key] = torch.nn.functional.pad(val, (0, target_len - val.shape[0]), value=pad_val)

        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
        
        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """

        batch_size = len(gen_batch.batch)

        # Initial observations from the environment
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

        diagnostic_capture = bool(gen_batch.meta_info.get('diagnostic_capture', False))
        if diagnostic_capture:
            diagnostic_task_ids = [str(info.get('diagnostic_task_id', info.get('extra.gamefile', '')))
                                   for info in infos]

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        paw_config = self.config.actor_rollout_ref.actor.get("paw", {})
        paw_enabled = is_train and bool(paw_config.get("enabled", False))
        observation_enabled = is_train and observation_prediction_enabled(self.config.actor_rollout_ref.actor)
        use_config = self._use_weight_config() if paw_enabled else None
        capture_config = gen_batch.meta_info.get("paw_trajectory_capture") if use_config is not None else None
        instructions = getattr(envs, "tasks", None) if capture_config is not None else None
        prev_anchors = None  # o_{s-1}, the latest observation in the step-s history
        prev2_anchors = None  # o_{s-2}, the second latest observation
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            if use_config is not None:
                if use_config.get("method", "legacy") in {"v3", "v4"}:
                    self._add_use_source_token_ids(batch, obs, prev_anchors, prev2_anchors)
                else:
                    self._add_use_source_seg_ids(batch, obs, prev_anchors, int(use_config.get("max_segments", 64)))

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            # pad to be divisible by dp_size
            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
            # # unpad
            batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid

            batch = batch.union(batch_output)
            
            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            if diagnostic_capture:
                if gen_batch.meta_info.get('diagnostic_log_steps', True):
                    from diagnostics.observation_interference.progress import emit
                    emit('collect/step', step=_step + 1, max_steps=self.config.env.max_steps,
                         active=int(active_masks.sum()), trajectories=batch_size,
                         label=gen_batch.meta_info.get('diagnostic_label', ''))
                batch.non_tensor_batch['diagnostic_task_id'] = np.array(diagnostic_task_ids, dtype=object)
                batch.non_tensor_batch['diagnostic_reply'] = np.array(text_actions, dtype=object)
                batch.non_tensor_batch['diagnostic_action'] = np.array(
                    [extract_action_text(reply, self.config.env.env_name) for reply in text_actions], dtype=object)
                current = obs.get('anchor', obs.get('text'))
                batch.non_tensor_batch['diagnostic_observation'] = np.array(current, dtype=object)
            if capture_config is not None:
                # Projections mutate text_actions and the appended WM turn changes responses.
                batch.non_tensor_batch['paw_log_response'] = np.array(text_actions, dtype=object)
                current_obs = obs.get('anchor', obs.get('text'))
                batch.non_tensor_batch['paw_log_observation'] = np.array(
                    current_obs if current_obs is not None else [None] * batch_size, dtype=object
                )
                batch.non_tensor_batch['paw_log_instruction'] = np.array(
                    instructions if instructions is not None else [None] * batch_size, dtype=object
                )
                if capture_config.get('include_prompt', False):
                    prompt_len = batch.batch['prompts'].size(1)
                    batch.non_tensor_batch['paw_log_prompt'] = np.array([
                        self.tokenizer.decode(batch.batch['prompts'][i][batch.batch['attention_mask'][i, :prompt_len].bool()],
                                              skip_special_tokens=False) for i in range(batch_size)
                    ], dtype=object)
                if capture_config.get('include_token_ids', False):
                    prompt_len = batch.batch['prompts'].size(1)
                    for key, tensor, mask in (
                        ('input_ids', batch.batch['prompts'], batch.batch['attention_mask'][:, :prompt_len]),
                        ('output_ids', batch.batch['responses'], batch.batch['attention_mask'][:, prompt_len:]),
                    ):
                        ids = np.empty(batch_size, dtype=object)
                        ids[:] = [tensor[i][mask[i].bool()].detach().cpu().tolist() for i in range(batch_size)]
                        batch.non_tensor_batch[f'paw_log_{key}'] = ids
            if use_config is not None:
                # Before envs.step: the ALFWorld / WebShop projections rewrite text_actions in place.
                batch.non_tensor_batch['paw_action_text'] = np.array(
                    [extract_action_text(action, self.config.env.env_name) for action in text_actions], dtype=object
                )
                if use_config.get("method", "legacy") in {"v3", "v4"}:
                    response_len = batch.batch["responses"].size(1)
                    response_mask = batch.batch["attention_mask"][:, -response_len:]
                    action_query, think_action_query = self._build_action_query_masks(
                        batch.batch["responses"], response_mask
                    )
                    batch.batch["wm_action_query_mask"] = action_query
                    batch.batch["wm_think_action_query_mask"] = think_action_query
            
            next_obs, rewards, dones, infos = envs.step(text_actions)
            if diagnostic_capture:
                batch.non_tensor_batch['diagnostic_next_observation'] = np.array(
                    next_obs.get('anchor', next_obs.get('text')), dtype=object)
            if capture_config is not None:
                next_text = next_obs.get('anchor', next_obs.get('text'))
                batch.non_tensor_batch['paw_log_next_observation'] = np.array(
                    next_text if next_text is not None else [None] * batch_size, dtype=object
                )
                log_done = np.asarray(dones).reshape(-1).astype(bool)
                batch.non_tensor_batch['paw_log_done'] = log_done
                batch.non_tensor_batch['paw_log_termination_reason'] = np.array([
                    'environment_done' if log_done[i] else
                    ('max_steps' if _step == self.config.env.max_steps - 1 else None)
                    for i in range(batch_size)
                ], dtype=object)

            if not is_train:
                next_obs_text = next_obs.get('text', None)
                next_anchor_obs = next_obs.get('anchor', None)
                batch.non_tensor_batch['next_obs_text'] = np.array(
                    next_obs_text if next_obs_text is not None else [None] * batch_size, dtype=object
                )
                batch.non_tensor_batch['next_anchor_obs'] = np.array(
                    next_anchor_obs if next_anchor_obs is not None else [None] * batch_size, dtype=object
                )
                batch.non_tensor_batch['done'] = np.array(dones, dtype=object)

            if observation_enabled:
                if paw_enabled:
                    wm_append_keep = self._compute_wm_append_keep_mask(batch, next_obs, active_masks=active_masks)
                else:
                    # All transitions that were active before the action, including
                    # the action that terminates an episode, receive CE supervision.
                    wm_append_keep = torch.as_tensor(active_masks, dtype=torch.bool, device=batch.batch['responses'].device)
                batch = self._append_observation_prediction(batch, next_obs, wm_append_keep=wm_append_keep)
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            # Create reward tensor, only assign rewards for active environments
            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            batch.non_tensor_batch['step_idx'] = np.full(batch_size, _step, dtype=object)
            
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)
                
            # Update observations for next step
            prev2_anchors = prev_anchors
            prev_anchors = obs.get('anchor')
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings
    
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(batch_list=batch_list, 
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                tool_callings=tool_callings, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
            
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                is_train=is_train,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
        )
        gen_batch_output.meta_info.update(gen_batch.meta_info)
        
        return gen_batch_output
