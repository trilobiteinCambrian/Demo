"""Pure empirical guardrails for ten-dimensional normalized IW actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GuardrailThresholds:
    """D2 thresholds calibrated from training-control leave-one-out/P99 audits."""

    low_distance: float = 0.17303355
    high_distance: float = 0.18999777
    low_total: float = 497.48048
    high_total: float = 450.76915


def bhp_regime(mean_bhp: float) -> str:
    """Return the D2 BHP regime; 230 belongs exactly to the low regime."""
    if not np.isfinite(mean_bhp):
        raise ValueError("mean_bhp must be finite")
    return "low" if float(mean_bhp) <= 230.0 else "high"


def thresholds_for_regime(regime: str, thresholds: GuardrailThresholds) -> tuple[float, float]:
    """Return (distance threshold, physical total-IW threshold) for a regime."""
    if regime == "low":
        return float(thresholds.low_distance), float(thresholds.low_total)
    if regime == "high":
        return float(thresholds.high_distance), float(thresholds.high_total)
    raise ValueError(f"unknown BHP regime: {regime!r}")


def _validated_action(action_norm: np.ndarray, name: str) -> np.ndarray:
    action = np.asarray(action_norm, dtype=np.float32)
    if action.shape != (10,):
        raise ValueError(f"{name} must have shape (10,), got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any(action < -1e-6) or np.any(action > 1.0 + 1e-6):
        raise ValueError(f"{name} must be normalized within [0, 1]")
    return action


def dynamic_iw_bounds(
    previous_iw: np.ndarray,
    *,
    lower: float,
    upper: float,
    max_delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-injector physical bounds after applying a one-step ramp limit."""
    previous = np.asarray(previous_iw, dtype=np.float32).reshape(-1)
    lower, upper, max_delta = float(lower), float(upper), float(max_delta)
    if previous.size == 0 or not np.isfinite(previous).all():
        raise ValueError("previous_iw must be a nonempty finite vector")
    if upper < lower:
        raise ValueError("upper bound must be at least lower bound")
    if max_delta < 0.0:
        raise ValueError("max_delta must be non-negative")
    return (
        np.maximum(lower, previous - max_delta).astype(np.float32, copy=False),
        np.minimum(upper, previous + max_delta).astype(np.float32, copy=False),
    )


def nearest_action_rms_distance(action_norm: np.ndarray, reference_actions_norm: np.ndarray) -> float:
    """Nearest same-regime RMS distance without mutating the supplied action."""
    action = _validated_action(action_norm, "action_norm")
    reference = np.asarray(reference_actions_norm, dtype=np.float32)
    if reference.ndim != 2 or reference.shape[1:] != (10,):
        raise ValueError(f"reference_actions_norm must have shape (N, 10), got {reference.shape}")
    if reference.shape[0] == 0:
        raise ValueError("reference_actions_norm must contain at least one action")
    if not np.isfinite(reference).all():
        raise ValueError("reference_actions_norm must contain only finite values")
    if np.any(reference < -1e-6) or np.any(reference > 1.0 + 1e-6):
        raise ValueError("reference_actions_norm must be normalized within [0, 1]")
    rms_per_reference = np.sqrt(np.mean((reference - action[None, :]) ** 2, axis=1))
    return float(np.min(rms_per_reference))


def project_box_sum_upper(
    values: np.ndarray,
    *,
    lower: float | np.ndarray,
    upper: float | np.ndarray,
    total_cap: float,
    atol: float = 1e-6,
) -> np.ndarray:
    """Euclidean-project physical IW onto per-well box bounds and a total upper cap."""
    raw = np.asarray(values, dtype=np.float32).reshape(-1)
    total_cap = float(total_cap)
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError("values must be a nonempty finite vector")
    try:
        lower_arr = np.broadcast_to(np.asarray(lower, dtype=np.float32), raw.shape).copy()
        upper_arr = np.broadcast_to(np.asarray(upper, dtype=np.float32), raw.shape).copy()
    except ValueError as exc:
        raise ValueError("lower and upper must be scalars or match values shape") from exc
    if not np.isfinite(lower_arr).all() or not np.isfinite(upper_arr).all():
        raise ValueError("lower and upper bounds must be finite")
    if np.any(upper_arr < lower_arr):
        raise ValueError("upper bound must be at least lower bound for every injector")
    if total_cap < float(lower_arr.sum()) - atol:
        raise ValueError("infeasible total cap is below the sum of lower bounds")
    clipped = np.clip(raw, lower_arr, upper_arr)
    if float(clipped.sum()) <= total_cap + atol:
        return clipped.astype(np.float32, copy=False)
    low = float((raw - upper_arr).min())
    high = float((raw - lower_arr).max())
    for _ in range(64):
        midpoint = 0.5 * (low + high)
        if float(np.clip(raw - midpoint, lower_arr, upper_arr).sum()) > total_cap:
            low = midpoint
        else:
            high = midpoint
    return np.clip(raw - 0.5 * (low + high), lower_arr, upper_arr).astype(np.float32, copy=False)


def empirical_guardrail_penalty(
    action_norm: np.ndarray,
    reference_actions_norm: np.ndarray,
    mean_bhp: float,
    distance_weight: float,
    total_weight: float,
    thresholds: GuardrailThresholds,
    iw_min: float = 0.0,
    iw_max: float = 70.0,
) -> dict[str, float | str]:
    """Calculate soft, data-calibrated penalties for a normalized IW action."""
    if float(distance_weight) < 0.0 or float(total_weight) < 0.0:
        raise ValueError("guardrail weights must be non-negative")
    if not float(iw_max) > float(iw_min):
        raise ValueError("iw_max must be greater than iw_min")
    action = _validated_action(action_norm, "action_norm")
    regime = bhp_regime(float(mean_bhp))
    distance_threshold, total_threshold = thresholds_for_regime(regime, thresholds)
    distance = nearest_action_rms_distance(action, reference_actions_norm)
    total_iw = float(np.sum(float(iw_min) + (float(iw_max) - float(iw_min)) * action))
    distance_excess = max(0.0, distance - distance_threshold)
    total_excess_normalized = max(0.0, (total_iw - total_threshold) / 700.0)
    distance_penalty = float(distance_weight) * distance_excess**2
    total_penalty = float(total_weight) * total_excess_normalized**2
    return {
        "regime": regime,
        "distance": float(distance),
        "distance_threshold": float(distance_threshold),
        "distance_penalty": float(distance_penalty),
        "total_iw": float(total_iw),
        "total_threshold": float(total_threshold),
        "total_penalty_normalized": float(total_excess_normalized),
        "total_penalty": float(total_penalty),
        "penalty": float(distance_penalty + total_penalty),
    }
