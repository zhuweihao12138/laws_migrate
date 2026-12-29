# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import itertools
import logging
import os
from contextlib import nullcontext
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_paw_reward_coefficient,
    compute_policy_loss,
    compute_policy_loss_gspo,
    compute_world_model_loss,
    kl_penalty,
)
from verl.trainer.ppo.paw_use_weight import compute_paw_use_actor_metrics
from verl.trainer.ppo.training_modes import observation_prediction_enabled
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.actor.paw_obs_use_probe import ObsUseAttentionProbe

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False, return_full_log_probs=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
            full_log_probs (optional): # (bs, seqlen) if return_full_log_probs=True
        """
        response_length = micro_batch["responses"].size(-1)
        diagnostic_component_only = getattr(self, "_diagnostic_component_only", False)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            full_log_probs_out = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)
                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # Both component losses use this one log-probability node. In a
                    # component replay, entropy is only used for scalar metrics.
                    inplace_backward = diagnostic_component_only or not (calculate_entropy or return_full_log_probs)
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_logits = logits_rmpad.detach() if diagnostic_component_only else logits_rmpad
                        entropy_rmpad = self.compute_entropy_from_logits(entropy_logits)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if return_full_log_probs:
                    full_log_probs_out = full_log_probs.squeeze(-1)  # (bsz, seqlen)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)
                    if return_full_log_probs:
                        full_log_probs_out = output.log_probs  # (bsz, seqlen)

                else:
                    logits = output.logits
                    logits.div_(temperature)
                    if return_full_log_probs:
                        # Compute full sequence log_probs before slicing
                        input_ids_rolled = torch.roll(input_ids, shifts=-1, dims=1)
                        full_log_probs_out = logprobs_from_logits(logits, input_ids_rolled)  # (bsz, seqlen)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy_logits = logits.detach() if diagnostic_component_only else logits
                        entropy = verl_F.entropy_from_logits(entropy_logits)  # (bsz, response_length)

            if return_full_log_probs:
                return entropy, log_probs, full_log_probs_out
            else:
                return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # Reuse the clipping result; diagnostics never copy training gradients.
        finite = bool(torch.isfinite(grad_norm).item())
        coefficient = torch.clamp(self.config.grad_clip / (grad_norm + 1e-6), max=1.0)
        self._last_optimizer_step_stats = {
            "grad_norm": float(grad_norm.detach()),
            "clipped": bool(coefficient < 1.0) if finite else None,
            "clip_coef": float(coefficient.detach()) if finite else None,
            "successful": finite,
            "skipped": not finite,
        }
        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            print(f"WARN: rank {rank} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    def _build_obs_use_probe(self) -> ObsUseAttentionProbe:
        if not self.use_remove_padding or self.use_ulysses_sp:
            raise ValueError("paw.use_weight requires use_remove_padding=True and ulysses_sequence_parallel_size=1.")
        use_config = self.config.get("paw", {}).get("use_weight", {})
        if use_config.get("method", "legacy") in {"v3", "v4"}:
            return ObsUseAttentionProbe(
                self.actor_module,
                attention_layers=[int(x) for x in use_config.get("attention_layers", [9, 11, 14, 16, 18])],
                num_bins=3,
                token_level=True,
            )
        return ObsUseAttentionProbe(
            self.actor_module,
            layer_frac=float(use_config.get("layer_frac", 0.25)),
            num_bins=2 * int(use_config.get("max_segments", 64)),
        )

    @staticmethod
    def _obs_use_probe_inputs(micro_batch, include_think_in_query=False):
        """Full-sequence segment labels and query mask (response action tokens, WM turn excluded)."""
        attention_mask = micro_batch["attention_mask"]
        response_length = micro_batch["responses"].size(-1)
        if "wm_use_source_slot" in micro_batch:
            prompt_seg_ids = micro_batch["wm_use_source_slot"]
            if prompt_seg_ids.size(-1) != attention_mask.size(-1) - response_length:
                raise ValueError("v3 source slots must have the same width as the prompt.")
            query_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
            query_key = "wm_think_action_query_mask" if include_think_in_query else "wm_action_query_mask"
            query_mask[:, -response_length:] = (
                micro_batch[query_key].bool() & ~micro_batch["wm_obs_mask_resp"].bool()
            )
            query_mask &= attention_mask.bool()
            return {"attention_mask": attention_mask, "seg_ids": F.pad(prompt_seg_ids.long(), (0, response_length), value=0), "query_mask": query_mask}
        prompt_seg_ids = micro_batch["wm_use_seg_ids"]
        if prompt_seg_ids.size(-1) != attention_mask.size(-1) - response_length:
            raise ValueError(f"wm_use_seg_ids width {prompt_seg_ids.size(-1)} != prompt length {attention_mask.size(-1) - response_length}.")
        seg_ids = F.pad(prompt_seg_ids.long(), (0, response_length), value=0)
        query_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        query_mask[:, -response_length:] = attention_mask[:, -response_length:].bool() & (micro_batch["wm_obs_mask_resp"] == 0)
        return {"attention_mask": attention_mask, "seg_ids": seg_ids, "query_mask": query_mask}

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False, compute_obs_use=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        When ``compute_obs_use`` is True (PaW use-weighted WM loss), additionally
        returns the attention mass of the response on the labelled observation
        segments (``wm_use_seg_ids``), shape (bs, 2 * max_segments), and records the
        probe time in ``self.last_obs_use_probe_seconds``.

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        probe = None
        if compute_obs_use:
            use_config = self.config.get("paw", {}).get("use_weight", {})
            if use_config.get("method", "legacy") in {"v3", "v4"}:
                select_keys += ["wm_use_source_slot", "wm_action_query_mask", "wm_think_action_query_mask", "wm_obs_mask_resp"]
            else:
                select_keys += ["wm_use_seg_ids", "wm_obs_mask_resp"]
            probe = self._build_obs_use_probe()
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        obs_use_lst = []
        with probe if probe is not None else nullcontext():
            for micro_batch in micro_batches:
                if isinstance(micro_batch, DataProto):
                    micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                if probe is not None:
                    probe_inputs = self._obs_use_probe_inputs(
                        micro_batch, include_think_in_query=use_config.get("include_think_in_query", False)
                    )
                    probe.set_micro_batch(**probe_inputs)
                with torch.no_grad():
                    entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
                log_probs_lst.append(log_probs)
                if calculate_entropy:
                    entropy_lst.append(entropy)
                if probe is not None:
                    obs_use_lst.append(probe.pop_result())

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if entropys is not None:
                entropys = entropys[revert_indices]

        if probe is not None:
            obs_use = torch.concat(obs_use_lst, dim=0)
            if use_dynamic_bsz:
                obs_use = obs_use[revert_indices]
            self.last_obs_use_probe_seconds = probe.elapsed_seconds()
            return log_probs, entropys, obs_use
        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto, *, optimizer_step: bool = True, zero_grad: bool = True, loss_scale: float = 1.0):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)
        task_runtime = data.meta_info.get("task_runtime", {})
        mini_batch_size = int(data.meta_info.get("actor_ppo_mini_batch_size_per_rank", self.config.ppo_mini_batch_size))
        v4_rows_per_token = data.meta_info.get("wm_v4_rows_per_token")
        micro_batch_size = task_runtime.get("actor_ppo_micro_batch_size_per_gpu", self.config.ppo_micro_batch_size_per_gpu)
        micro_batch_size = int(micro_batch_size) if micro_batch_size is not None else None
        if mini_batch_size <= 0 or (micro_batch_size is not None and micro_batch_size <= 0):
            raise ValueError("Actor mini batch and per-GPU micro batch must be positive.")
        if not self.config.use_dynamic_bsz and micro_batch_size is None:
            raise ValueError("A per-GPU actor micro batch is required when dynamic batching is disabled.")
        if "actor_ppo_mini_batch_size" in task_runtime and "actor_ppo_mini_batch_size_per_rank" not in data.meta_info:
            raise ValueError("Task actor mini batch must be normalized by the model worker before update_policy.")
        paw_config = self.config.get("paw", {})
        paw_enabled = bool(paw_config.get("enabled", False))
        observation_enabled = observation_prediction_enabled(self.config, task_runtime)
        use_config = paw_config.get("use_weight", None) or {}
        token_level_use = paw_enabled and bool(use_config.get("enabled", False)) and use_config.get("method", "legacy") in {"v3", "v4"}
        reward_adaptive = paw_enabled and bool(paw_config.get("reward_adaptive", True)) and not token_level_use
        use_weight_enabled = paw_enabled and bool(use_config.get("enabled", False))
        use_weight_mult = use_config.get("loss_form", "mult") == "mult"
        wm_ep_rmax = float(data.meta_info.get("wm_ep_rmax", 0.0))
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if observation_enabled:
            select_keys.extend(["world_model_mask", "wm_obs_mask_resp"])
            if reward_adaptive and "wm_ep_group_mean" in data.batch.keys():
                select_keys.append("wm_ep_group_mean")
            if use_weight_enabled:
                if token_level_use:
                    select_keys.append("wm_use_token_resp")
                else:
                    select_keys.extend(["wm_w_resp" if use_weight_mult else "wm_q_resp", "wm_key_resp"])
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        if has_multi_modal_inputs:
            non_tensor_select_keys = ["multi_modal_inputs"]
            selected = data.select(select_keys, non_tensor_select_keys)
            dataloader = [
                selected.slice(start, min(start + mini_batch_size, len(selected)))
                for start in range(0, len(selected), mini_batch_size)
            ]
        else:
            dataloader = batch.split(mini_batch_size)

        metrics = {}
        optimizer_updates = 0
        self._gradient_update_records = []
        optimizer_step_attempts = 0
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                effective_mini_batch_size = len(mini_batch)
                if has_multi_modal_inputs:
                    selected = mini_batch.select(select_keys, non_tensor_select_keys)
                    micro_batches = [
                        selected.slice(start, min(start + micro_batch_size, len(selected)))
                        for start in range(0, len(selected), micro_batch_size)
                    ]
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    # TensorDict.split retains a smaller final micro batch.
                    micro_batches = mini_batch.split(micro_batch_size)
                self.gradient_accumulation = len(micro_batches)

                if zero_grad:
                    self.actor_optimizer.zero_grad()

                # Update the policy over all micro-batches.
                for data in micro_batches:
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    model_max_length = task_runtime.get("model_max_length")
                    if model_max_length is not None:
                        actual_length = int(attention_mask.sum(-1).max().item())
                        if actual_length > int(model_max_length):
                            raise ValueError(
                                f"Task {task_runtime.get('task_id', 'unknown')} actor sequence length {actual_length} "
                                f"exceeds model context capacity {model_max_length}."
                            )
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    # Prediction turns never contribute to the policy objective.
                    if observation_enabled and "wm_obs_mask_resp" in data:
                        response_mask = response_mask.float() * (1.0 - data["wm_obs_mask_resp"])

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = task_runtime.get("entropy_coeff", self.config.entropy_coeff)
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True

                    if observation_enabled:
                        entropy, log_prob, full_log_probs = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                            return_full_log_probs=True,
                        )
                    else:
                        entropy, log_prob = self._forward_micro_batch(
                            micro_batch=data,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                        )
                    
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                        metrics["actor/entropy_bonus"] = (entropy_loss * entropy_coeff).detach().item()
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef
                        metrics["actor/kl_penalty_scaled"] = (kl_loss * self.config.kl_loss_coef).detach().item()

                    if observation_enabled:
                        world_model_mask = data["world_model_mask"]
                        loss_type = paw_config.get("loss_type", "cmae") if paw_enabled else "ce"
                        cmae_threshold = None if token_level_use else float(paw_config.get("cmae_threshold", 0.2))
                        loss_config = paw_config if paw_enabled else (self.config.get("observation_prediction", None) or {})
                        loss_coefficient = loss_config.get("loss_coefficient", 1.0)
                        if token_level_use:
                            loss_coefficient = task_runtime.get("paw_loss_coefficient", loss_coefficient)
                        loss_coefficient = float(loss_coefficient)

                        per_row_coef = None
                        wm_metrics = {}
                        if reward_adaptive:
                            if wm_ep_rmax <= 0:
                                raise ValueError("PaW reward_adaptive requires a registered positive R_max.")
                            if "wm_ep_group_mean" not in data:
                                raise KeyError("PaW reward_adaptive requires wm_ep_group_mean in the actor batch.")
                            group_mean = data["wm_ep_group_mean"].to(full_log_probs.device).float()
                            per_row_coef = compute_paw_reward_coefficient(group_mean, wm_ep_rmax)
                            wm_metrics["actor/paw_reward_coef_mean"] = per_row_coef.mean().item()
                            wm_metrics["actor/paw_reward_coef_min"] = per_row_coef.min().item()
                            wm_metrics["actor/paw_reward_coef_max"] = per_row_coef.max().item()

                        token_q = token_weight = use_v3_strength = None
                        if use_weight_enabled:
                            prompt_length = world_model_mask.size(1) - response_length
                            if loss_type == "use_v4":
                                token_weight = F.pad(data["wm_use_token_resp"].float(), (prompt_length, 0))
                            elif token_level_use:
                                use_v3_strength = F.pad(data["wm_use_token_resp"].float(), (prompt_length, 0), value=0.0)
                            elif use_weight_mult:
                                token_weight = F.pad(data["wm_w_resp"].float(), (prompt_length, 0), value=1.0)
                            else:
                                token_q = F.pad(data["wm_q_resp"].float(), (prompt_length, 0), value=1.0)

                        if not torch.any(world_model_mask[:, 1:]):
                            # Keep a differentiable zero for empty supervision,
                            # including aggregation modes with per-row means.
                            world_model_loss = full_log_probs.sum() * 0.0
                        else:
                            world_model_inputs = dict(
                                full_log_prob=full_log_probs,
                                world_model_mask=world_model_mask,
                                loss_agg_mode=loss_agg_mode,
                                loss_type=loss_type,
                                cmae_threshold=cmae_threshold,
                                per_row_coef=per_row_coef,
                                token_q=token_q,
                                token_weight=token_weight,
                                use_v3=use_v3_strength,
                                v4_rows_per_token=v4_rows_per_token,
                            )
                            if loss_agg_mode == "seq-mean-token-mean" and loss_type != "use_v4":
                                # Empty supervision rows are skipped, rather
                                # than dividing their zero token sum by zero.
                                supervised_rows = world_model_mask[:, 1:].any(dim=-1)
                                for key in ("full_log_prob", "world_model_mask", "per_row_coef", "token_q", "token_weight", "use_v3"):
                                    if world_model_inputs[key] is not None:
                                        world_model_inputs[key] = world_model_inputs[key][supervised_rows]
                            world_model_loss = compute_world_model_loss(**world_model_inputs)
                        wm_loss_scaled = world_model_loss * loss_coefficient
                        total_loss = policy_loss + wm_loss_scaled

                        wm_metrics["actor/world_model_loss"] = world_model_loss.detach().item()
                        coefficient_metric = "actor/paw_loss_coefficient" if paw_enabled else "actor/observation_loss_coefficient"
                        wm_metrics[coefficient_metric] = loss_coefficient
                        wm_metrics["actor/policy_loss"] = policy_loss.detach().item()
                        wm_metrics["actor/world_model_loss_scaled"] = wm_loss_scaled.detach().item()
                        wm_metrics["actor/total_loss"] = total_loss.detach().item()

                        shift_mask = world_model_mask[:, 1:]
                        shift_log_prob = full_log_probs[:, :-1]
                        wm_total_tokens = shift_mask.sum().item()
                        wm_metrics["actor/wm_active_tokens"] = wm_total_tokens
                        wm_metrics["actor/wm_token_ratio"] = wm_total_tokens / max(shift_mask.numel(), 1)
                        if token_level_use and use_v3_strength is not None:
                            v3_use = use_v3_strength[:, 1:].detach()
                            v3_prob = shift_log_prob.exp().detach().clamp_min(1e-12)
                            # Magnitude of d ell / d log(p); the softmax Jacobian is applied by autograd.
                            v3_grad = v3_prob * torch.log1p(v3_use / v3_prob) / (2.0 * torch.log(torch.tensor(2.0, device=v3_prob.device)))
                            wm_metrics["actor/paw_use_v3_token_positive_ratio"] = (
                                ((v3_use > 0) * shift_mask).sum() / max(wm_total_tokens, 1)
                            ).detach().item()
                            wm_metrics["actor/paw_use_v3_grad_mass"] = (v3_grad * shift_mask).sum().detach().item()
                            wm_metrics["actor/paw_use_v3_grad_mean"] = (
                                (v3_grad * shift_mask).sum() / max(wm_total_tokens, 1)
                            ).detach().item()
                        if wm_total_tokens > 0:
                            obs_log_probs = (shift_log_prob * shift_mask).sum() / shift_mask.sum()
                            wm_metrics["actor/wm_obs_mean_log_prob"] = obs_log_probs.detach().item()
                            wm_metrics["actor/wm_obs_mean_prob"] = obs_log_probs.exp().detach().item()
                            if loss_type == "cmae":
                                clipped = ((shift_log_prob.exp() > cmae_threshold) * shift_mask).sum()
                                wm_metrics["actor/wm_cmae_clip_ratio"] = (clipped / shift_mask.sum()).detach().item()
                            if use_weight_enabled and not token_level_use:
                                key_mask = F.pad(data["wm_key_resp"].float(), (prompt_length, 0), value=0.0)
                                wm_metrics.update(
                                    compute_paw_use_actor_metrics(
                                        full_log_prob=full_log_probs.detach(),
                                        world_model_mask=world_model_mask,
                                        token_q=token_q,
                                        key_mask=key_mask,
                                        cmae_threshold=cmae_threshold,
                                        per_row_coef=per_row_coef,
                                        token_weight=token_weight,
                                    )
                                )
                        append_to_dict(metrics, wm_metrics)
                    else:
                        total_loss = policy_loss
                    # --- Backward ---
                    # Normalize by actual rows, including a short final micro/mini batch.
                    scale = responses.size(0) / effective_mini_batch_size

                    # Explicit offline diagnostics use the SAME losses and accumulation
                    # as training. The hook is absent in every normal actor instance.
                    diagnostic_hook = getattr(self, "_diagnostic_loss_hook", None)
                    if diagnostic_hook is not None:
                        zero = pg_loss * 0.0
                        components = {
                            "grpo": pg_loss,
                            "entropy": -entropy_loss * entropy_coeff if entropy_coeff != 0 else zero,
                            "kl": kl_loss * self.config.kl_loss_coef if self.config.use_kl_loss else zero,
                            "obs_ce": world_model_loss if observation_enabled else zero,
                            "obs_scaled": wm_loss_scaled if observation_enabled else zero,
                            "total": total_loss,
                        }
                        total_loss = diagnostic_hook(components, data, scale,
                                                     log_prob=log_prob, response_mask=response_mask)
                    if not getattr(self, "_diagnostic_no_backward", False):
                        (total_loss * scale * loss_scale).backward()

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                if optimizer_step:
                    self._last_optimizer_step_stats = None
                    grad_norm = self._optimizer_step()
                    optimizer_step_attempts += 1
                    optimizer_updates += int(torch.isfinite(grad_norm).item())
                    data = {"actor/grad_norm": grad_norm.detach().item()}
                    append_to_dict(metrics, data)
                    if self._last_optimizer_step_stats is not None:
                        self._gradient_update_records.append(dict(self._last_optimizer_step_stats))
        if optimizer_step:
            self.actor_optimizer.zero_grad()
        metrics["actor/optimizer_updates"] = optimizer_updates
        metrics["actor/optimizer_step_attempts"] = optimizer_step_attempts
        metrics["actor/ppo_mini_batch_size_per_rank"] = mini_batch_size
        if micro_batch_size is not None:
            metrics["actor/ppo_micro_batch_size_per_gpu"] = micro_batch_size
        return metrics
