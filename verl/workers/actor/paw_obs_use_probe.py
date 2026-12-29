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
"""Attention "use" probe for the PaW use-weighted world-model loss.

Flash-attention never materialises attention probabilities, so the probe hooks
the self-attention modules of the last layers, recomputes Q (response tokens
only) and K (all tokens) from the hooked inputs, and accumulates how much
attention the response pays to each labelled prompt segment.
"""

import math
import time
from typing import List

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _find_attention_modules(module: torch.nn.Module) -> List[torch.nn.Module]:
    found = {}
    for _, sub in module.named_modules():
        layer_idx = getattr(sub, "layer_idx", None)
        if isinstance(layer_idx, int) and hasattr(sub, "q_proj") and hasattr(sub, "k_proj") and hasattr(sub, "head_dim"):
            found.setdefault(layer_idx, sub)
    return [found[idx] for idx in sorted(found)]


class ObsUseAttentionProbe:
    """Accumulate per-segment attention mass of response tokens over packed micro-batches.

    Usage (no-grad, remove-padding forward)::

        with ObsUseAttentionProbe(model, layer_frac, num_bins) as probe:
            probe.set_micro_batch(attention_mask, seg_ids, query_mask)
            model(input_ids_rmpad, position_ids=position_ids_rmpad, ...)
            use = probe.pop_result()  # (bs, num_bins)

    ``seg_ids`` (bs, seqlen) holds bin ids in ``[0, num_bins]`` (0 = unlabelled).
    The result for a row is, averaged over the selected layers, heads and query
    tokens, the attention probability that lands on each bin.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        layer_frac: float = 0.25,
        num_bins: int = 128,
        attention_layers=None,
        token_level: bool = False,
    ):
        attn_modules = _find_attention_modules(module)
        if not attn_modules:
            raise ValueError("ObsUseAttentionProbe found no attention modules with q_proj/k_proj/layer_idx.")
        if attention_layers is not None:
            if not attention_layers or any(type(idx) is not int or idx < 0 for idx in attention_layers):
                raise ValueError("attention_layers must be a non-empty list of non-negative integers.")
            wanted = set(attention_layers)
            if len(wanted) != len(attention_layers):
                raise ValueError("attention_layers must not contain duplicate indices.")
            self.attn_modules = [attn for attn in attn_modules if int(attn.layer_idx) in wanted]
            missing = sorted(wanted - {int(attn.layer_idx) for attn in self.attn_modules})
            if missing:
                raise ValueError(f"Requested attention layers are unavailable: {missing}")
        else:
            num_layers = min(len(attn_modules), max(1, math.ceil(layer_frac * len(attn_modules))))
            self.attn_modules = attn_modules[-num_layers:]
        self.num_bins = num_bins
        self.token_level = bool(token_level)
        self._handles = []
        self._mb = None
        self._acc = None
        self._acc_token = None
        self._layers_seen = 0
        self._events = []
        self._cpu_seconds = 0.0

    def __enter__(self):
        for attn in self.attn_modules:
            self._handles.append(attn.register_forward_pre_hook(self._hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._mb = None
        return False

    def set_micro_batch(self, attention_mask: torch.Tensor, seg_ids: torch.Tensor, query_mask: torch.Tensor) -> None:
        """Pack labels in the same order as ``unpad_input`` (row-major over attended tokens)."""
        bs = attention_mask.size(0)
        if seg_ids.shape != attention_mask.shape or query_mask.shape != attention_mask.shape:
            raise ValueError("Attention mask, source labels, and query mask must have identical shapes.")
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
        seqlens = attention_mask.sum(dim=-1, dtype=torch.long)
        cu_seqlens = F.pad(seqlens.cumsum(0), (1, 0))
        query_pos = torch.nonzero(query_mask.flatten()[indices].bool(), as_tuple=False).flatten()
        self._mb = {
            "nnz": indices.numel(),
            "seg": seg_ids.flatten()[indices].long().clamp(0, self.num_bins),
            "query_pos": query_pos,
            "cu": cu_seqlens.tolist(),
            "query_cu": torch.searchsorted(query_pos, cu_seqlens).tolist(),
            # Keep the mapping from each packed row back to its padded token positions.
            "row_positions": [torch.nonzero(attention_mask[b], as_tuple=True)[0] for b in range(bs)],
        }
        self._acc = torch.zeros(bs, self.num_bins + 1, dtype=torch.float32, device=attention_mask.device)
        self._acc_token = torch.zeros(bs, attention_mask.size(1), dtype=torch.float32, device=attention_mask.device)
        self._layers_seen = 0

    def pop_result(self) -> torch.Tensor:
        if self._layers_seen != len(self.attn_modules):
            raise RuntimeError(f"ObsUseAttentionProbe saw {self._layers_seen} of {len(self.attn_modules)} hooked layers.")
        if self.token_level:
            result = self._acc_token / self._layers_seen
        else:
            result = self._acc[:, 1:] / self._layers_seen
        self._mb = None
        self._acc = None
        self._acc_token = None
        return result

    def elapsed_seconds(self) -> float:
        """Total probe time so far (synchronises CUDA once)."""
        total = self._cpu_seconds
        if self._events:
            torch.cuda.synchronize()
            total += sum(start.elapsed_time(end) for start, end in self._events) / 1000.0
        return total

    @torch.no_grad()
    def _hook(self, attn, args, kwargs):
        mb = self._mb
        if mb is None:
            return None
        self._layers_seen += 1
        query_pos = mb["query_pos"]
        if query_pos.numel() == 0:
            return None
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        cos, sin = kwargs["position_embeddings"]
        if hidden.dim() != 3 or hidden.size(0) != 1 or hidden.size(1) != mb["nnz"]:
            raise RuntimeError(
                f"ObsUseAttentionProbe expects a packed (1, {mb['nnz']}, hidden) input, got {tuple(hidden.shape)}; "
                "it requires use_remove_padding=True and ulysses_sequence_parallel_size=1."
            )

        use_cuda = hidden.is_cuda
        if use_cuda:
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
        else:
            t0 = time.perf_counter()

        head_dim = attn.head_dim
        h = hidden[0]
        cos, sin = cos[0], sin[0]  # (nnz, head_dim)
        q = attn.q_proj(h[query_pos]).view(query_pos.numel(), -1, head_dim)
        k = attn.k_proj(h).view(h.size(0), -1, head_dim)
        q = (q * cos[query_pos, None] + _rotate_half(q) * sin[query_pos, None]).float()
        k = (k * cos[:, None] + _rotate_half(k) * sin[:, None]).float()
        n_rep = q.size(1) // k.size(1)
        scaling = getattr(attn, "scaling", head_dim**-0.5)

        cu, query_cu, seg = mb["cu"], mb["query_cu"], mb["seg"]
        for b in range(len(cu) - 1):
            qa, qe = query_cu[b], query_cu[b + 1]
            if qe <= qa:
                continue
            s, e = cu[b], cu[b + 1]
            kb = k[s:e].repeat_interleave(n_rep, dim=1)  # (L, heads, head_dim)
            # The actor runs under bf16 autocast. Keep probe scores and the
            # accumulation in fp32; index_add_ requires matching dtypes.
            with torch.autocast(device_type=h.device.type, enabled=False):
                scores = torch.einsum("qhd,khd->hqk", q[qa:qe], kb) * scaling
            q_local = query_pos[qa:qe] - s
            future = torch.arange(e - s, device=h.device)[None, :] > q_local[:, None]
            scores.masked_fill_(future[None], float("-inf"))
            mass = scores.softmax(dim=-1, dtype=torch.float32).mean(dim=(0, 1))  # (L,)
            if self.token_level:
                row_positions = mb["row_positions"][b]
                if row_positions.numel() != mass.numel():
                    raise RuntimeError(
                        f"Packed attention row length {mass.numel()} does not match padded row length "
                        f"{row_positions.numel()} for row {b}."
                    )
                self._acc_token[b].index_add_(0, row_positions, mass)
            else:
                self._acc[b].index_add_(0, seg[s:e], mass)

        if use_cuda:
            end_evt.record()
            self._events.append((start_evt, end_evt))
        else:
            self._cpu_seconds += time.perf_counter() - t0
        return None
