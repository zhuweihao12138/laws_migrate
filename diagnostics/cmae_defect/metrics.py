"""Pure CMAE metrics used by the standalone diagnosis."""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence
import numpy as np

PROBABILITY_BINS = (
    ("p<=0.01", 0.0, 0.01),
    ("0.01<p<=0.05", 0.01, 0.05),
    ("0.05<p<=0.2", 0.05, 0.2),
    ("0.2<p<=0.5", 0.2, 0.5),
    ("p>0.5", 0.5, 1.0),
)

def probability_bin(p: float) -> str:
    p = float(np.clip(p, 0.0, 1.0))
    if p <= 0.01: return "p<=0.01"
    if p <= 0.05: return "0.01<p<=0.05"
    if p <= 0.2: return "0.05<p<=0.2"
    if p <= 0.5: return "0.2<p<=0.5"
    return "p>0.5"

def token_values(probabilities: Iterable[float], threshold: float = 0.2):
    for value in probabilities:
        p = float(np.clip(value, 0.0, 1.0))
        active = p <= threshold
        yield {"p": p, "active": active, "loss": (1-p) if active else 0.0,
               "gradient": (p*(1-p)) if active else 0.0, "bin": probability_bin(p)}

def summarize_probabilities(probabilities: Sequence[float], threshold: float = 0.2):
    values = list(token_values(probabilities, threshold)); total = len(values)
    loss_total = sum(v["loss"] for v in values); grad_total = sum(v["gradient"] for v in values)
    rows = []
    for name, _, _ in PROBABILITY_BINS:
        subset = [v for v in values if v["bin"] == name]
        rows.append({"bin": name, "token_count": len(subset),
            "token_ratio": len(subset)/total if total else 0.0,
            "active_ratio": sum(v["active"] for v in subset)/len(subset) if subset else 0.0,
            "loss_ratio": sum(v["loss"] for v in subset)/loss_total if loss_total else 0.0,
            "gradient_ratio": sum(v["gradient"] for v in subset)/grad_total if grad_total else 0.0,
            "mean_gradient": sum(v["gradient"] for v in subset)/len(subset) if subset else 0.0})
    return rows

def summarize_groups(groups: Mapping[str, Sequence[float]], threshold: float = 0.2):
    prepared = {name: list(token_values(values, threshold)) for name, values in groups.items()}
    total_tokens = sum(map(len, prepared.values()))
    total_gradient = sum(x["gradient"] for vals in prepared.values() for x in vals)
    rows = []
    for name, values in prepared.items():
        count = len(values); gradient = sum(x["gradient"] for x in values)
        token_ratio = count/total_tokens if total_tokens else 0.0
        grad_ratio = gradient/total_gradient if total_gradient else 0.0
        rows.append({"group": name, "token_count": count, "token_ratio": token_ratio,
            "mean_probability": sum(x["p"] for x in values)/count if count else 0.0,
            "active_ratio": sum(x["active"] for x in values)/count if count else 0.0,
            "mean_gradient": gradient/count if count else 0.0, "gradient_sum": gradient,
            "gradient_ratio": grad_ratio,
            "gradient_to_token_ratio": grad_ratio/token_ratio if token_ratio else 0.0})
    return rows

def occlusion_effect(full_probability: float, occluded_probability: float):
    full = float(np.clip(full_probability, 0.0, 1.0)); occluded = float(np.clip(occluded_probability, 0.0, 1.0))
    return {"full_probability": full, "occluded_probability": occluded,
            "probability_delta": full-occluded,
            "log_probability_delta": float(np.log(max(full, 1e-12))-np.log(max(occluded, 1e-12)))}

