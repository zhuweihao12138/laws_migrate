"""Resolve observation supervision independently of the policy advantage estimator."""

import math


def observation_prediction_enabled(actor_config, task_runtime=None):
    """Missing/null preserves the historical PAW-controlled rollout behavior."""
    paw_enabled = bool(actor_config.get("paw", {}).get("enabled", False))
    observation_config = actor_config.get("observation_prediction", None) or {}
    enabled = (task_runtime or {}).get("observation_prediction_enabled", observation_config.get("enabled"))
    if enabled is None:
        return paw_enabled
    if not isinstance(enabled, bool):
        raise ValueError("observation_prediction.enabled must be a boolean or null.")
    if paw_enabled and not enabled:
        raise ValueError("PAW requires observation_prediction.enabled=True (or null for legacy behavior).")
    coefficient = float(observation_config.get("loss_coefficient", 1.0))
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("observation_prediction.loss_coefficient must be finite and non-negative.")
    token_selection_ratio = float(observation_config.get("token_selection_ratio", 1.0))
    if not math.isfinite(token_selection_ratio) or not 0.0 <= token_selection_ratio <= 1.0:
        raise ValueError("observation_prediction.token_selection_ratio must be finite and in [0, 1].")
    return bool(enabled)
