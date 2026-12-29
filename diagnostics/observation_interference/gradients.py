"""Shard reductions: reduce dot products BEFORE calculating a cosine."""
import math
import re

import torch
import torch.distributed as dist


def layer_name(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return f"layer_{int(match[1]):02d}" if match else "non_transformer"


def reduce_values(values, op=None):
    tensor = torch.tensor(values, dtype=torch.float64,
                          device=torch.cuda.current_device() if dist.is_initialized() and dist.get_backend() == "nccl" else "cpu")
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op or dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def statistics(left, right=None, threshold=1e-12):
    """Dictionaries of aligned local parameter shards; no full model all-gather."""
    right = left if right is None else right
    if left.keys() != right.keys():
        raise ValueError("Gradient parameter order differs")
    groups = {"all": [0., 0., 0.]}
    for key in left:
        group = layer_name(key)
        groups.setdefault(group, [0., 0., 0.])
        a = left[key].double().view(-1)
        b = a if right is left else right[key].double().view(-1)
        a2 = a.square().sum().item()
        b2 = a2 if right is left else b.square().sum().item()
        dot = a2 if right is left else (a * b).sum().item()
        for name in ("all", group):
            for i, value in enumerate((a2, b2, dot)):
                groups[name][i] += value
    result = []
    for group in sorted(groups):
        a2, b2, dot = reduce_values(groups[group])
        na, nb = math.sqrt(max(a2, 0)), math.sqrt(max(b2, 0))
        valid = all(math.isfinite(x) for x in (na, nb, dot)) and min(na, nb) > threshold
        reason = "" if valid else ("nonfinite" if not all(math.isfinite(x) for x in (na, nb, dot)) else "zero_or_empty_gradient")
        result.append(dict(layer=group, norm_left=na if math.isfinite(na) else None,
                           norm_right=nb if math.isfinite(nb) else None,
                           dot=dot if math.isfinite(dot) else None,
                           cosine=max(-1., min(1., dot / (na * nb))) if valid else None,
                           valid=valid, reason=reason))
    return result


def delta_norm(model, snapshot):
    values = {k: v.detach().cpu().float() - snapshot.parameters[k].float() for k, v in model.named_parameters()}
    return next(row["norm_left"] for row in statistics(values) if row["layer"] == "all")


@torch.no_grad()
def move_equal_norm(model, gradient, radius, threshold=1e-12):
    norm = next(row["norm_left"] for row in statistics(gradient) if row["layer"] == "all")
    if norm is None or norm <= threshold or not math.isfinite(radius) or radius <= threshold:
        return dict(valid=False, reason="zero_or_nonfinite_gradient_or_radius", requested_norm=radius)
    for key, param in model.named_parameters():
        if param.dtype != torch.float32:
            raise ValueError("Equal-norm intervention requires FP32 master parameters")
        param.add_(gradient[key].to(param.device, param.dtype), alpha=-radius / norm)
    return dict(valid=True, reason="", requested_norm=radius, raw_gradient_norm=norm)
