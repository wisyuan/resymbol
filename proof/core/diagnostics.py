"""Shared finite-horizon diagnostics. All cutoffs are independent of branch ID.

Use held-out trajectories, a common state scale and a fixed intervention grid
when comparing models. The regimes summarize the sampled window. In
particular, a D1 label does not establish an infinite-time limit.
"""

import math

import numpy as np


def _finite(values, name):
    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError(f"{name} needs nonempty finite measurements")
    return data


def _vector(values, name, minimum):
    data = _finite(values, name)
    if data.ndim != 1 or data.size < minimum:
        raise ValueError(f"{name} needs a vector of length >= {minimum}")
    return data


def _rate(values, name, low=0):
    data = _finite(values, name)
    if np.any((data < low) | (data > 1)):
        raise ValueError(f"{name} must lie in [{low}, 1]")
    return float(data.mean())


def eval_d1_closure(rollout_errors_by_step):
    """Per-step mean nonnegative rollout errors, starting at step one.

    Compare average slopes on the first and last halves. A late slope more
    than 1.5 times the early slope signals acceleration if error has doubled.
    A plateau (late slope <= 25% of the early slope), shrinking error, and
    changes smaller than 50% of the baseline are classed as bounded.
    Ratios use a 1e-12 floor in the experiment's normalized error units.
    """
    errors = _vector(rollout_errors_by_step, "rollout errors", 3)
    if np.any(errors < 0):
        raise ValueError("rollout errors must be nonnegative")
    first, last = float(errors[0]), float(errors[-1])
    mid = (len(errors) - 1) // 2
    early = (errors[mid] - first) / mid
    late = (last - errors[mid]) / (len(errors) - 1 - mid)
    floor = 1e-12
    growth = (last + floor) / (first + floor)
    if growth >= 2 and late > 1.5 * max(early, floor):
        regime = "divergent"
    elif growth < 1.5 or late <= 0.25 * max(early, floor):
        regime = "bounded"
    else:
        regime = "linear"
    return dict(step1_err=first, stepk_err=last, growth_ratio=growth, regime=regime)


def eval_d2_perturbation(deltas, state_responses):
    """Responses on an increasing dose grid, one scalar or state vector per dose.

    R² uses the total residual energy of a least-squares affine response.
    Jump ratio is peak local speed divided by mean local speed. With ratio
    >= 3, plateaus on >= 70% of intervals (speed <= 5% of mean speed
    over the full dose range, weighted by interval width) give an
    attractor step. A jump with ongoing within-mode motion gives mode switch.
    Monotonicity is the fraction of nondecreasing distances from dose one.
    A completely flat trace has zero evidence for a fitted dose response.
    """
    x = _vector(deltas, "perturbations", 5)
    y = _finite(state_responses, "responses")
    if y.ndim not in (1, 2) or y.shape[0] != len(x) or np.any(np.diff(x) <= 0):
        raise ValueError("supply one response per strictly increasing dose")
    y = y.reshape(len(x), -1)
    xc, yc = x - x.mean(), y - y.mean(axis=0)
    slopes = (xc @ yc) / (xc @ xc)
    residual = yc - xc[:, None] * slopes
    total_energy = float(np.sum(yc**2))
    r2 = max(0.0, 1 - float(np.sum(residual**2)) / total_energy) if total_energy else 0.0
    steps = np.linalg.norm(np.diff(y, axis=0), axis=1)
    speeds = steps / np.diff(x)
    peak = float(speeds.max())
    mean_speed = float(steps.sum() / (x[-1] - x[0]))
    jump = peak / mean_speed if peak else 0.0
    distances = np.linalg.norm(y - y[0], axis=1)
    monotone = float(np.mean(np.diff(distances) >= -1e-12 * distances.max()))
    regime = "smooth"
    if jump >= 3:
        plateau_fraction = np.mean(speeds <= 0.05 * mean_speed)
        regime = "attractor_step" if plateau_fraction >= 0.7 else "mode_switch"
    return dict(smoothness_r2=r2, step_jump_ratio=jump, monotone_score=monotone, regime=regime)


def eval_d3_dim_scaling(entity_counts, eff_dims):
    """OLS dimensions/entity. Scaling requires positive slope and a twofold span."""
    counts = _vector(entity_counts, "entity counts", 2)
    dims = _vector(eff_dims, "effective dimensions", 2)
    if (counts.shape != dims.shape or np.any(counts <= 0) or np.any(dims <= 0)
            or len(np.unique(counts)) != len(counts) or np.any(counts != np.floor(counts))):
        raise ValueError("use distinct positive entity counts and matching positive dimensions")
    centered = counts - counts.mean()
    slope = float(centered @ (dims - dims.mean()) / (centered @ centered))
    ratio = float(dims.max() / dims.min())
    regime = "scaling" if slope > 0 and ratio >= 2 else "saturated"
    return dict(slope=slope, max_to_min_ratio=ratio, regime=regime)


def eval_d4_locality_spillover(delta_matrix, target_mask):
    """Rows are interventions, columns are measured response coordinates.

    Spillover is off-target absolute change / all absolute change. A sparse
    response has >= 50% of coordinates within 5% of their row peak and
    <= 15% off-target mass. At least one intervention must produce change.
    """
    delta = np.abs(_finite(delta_matrix, "state changes"))
    mask = np.asarray(target_mask)
    if delta.ndim != 2 or mask.dtype.kind != "b":
        raise ValueError("use a 2D changes matrix and a boolean target mask")
    mask = np.broadcast_to(mask, delta.shape)
    if np.any(~mask.any(axis=1)) or np.any(mask.all(axis=1)) or not np.any(delta):
        raise ValueError("each row needs target and control coordinates and the assay needs a response")
    sparsity = float(np.mean(delta <= 0.05 * delta.max(axis=1, keepdims=True)))
    spill = float(delta[~mask].sum() / delta.sum())
    regime = "sparse_local" if spill <= 0.15 and sparsity >= 0.5 else "dense_global"
    return dict(sparsity_ratio=sparsity, off_target_spillover=spill, regime=regime)


def eval_d5_rule_revision(continue_match, restart_match, state_drift_on_revision):
    """Mean match rates on distinct fork outcomes, drift in position-range units.

    Invariance = 1 - mean clipped relative drift. Both arms at >= 90% with
    invariance >= 90% signal operator switching. Drift >= 50% signals rewrite.
    """
    cont = _rate(continue_match, "continue match")
    restart = _rate(restart_match, "restart match")
    drift = _finite(state_drift_on_revision, "revision drift")
    if np.any(drift < 0):
        raise ValueError("revision drift must be nonnegative")
    invariance = 1 - float(np.minimum(drift, 1).mean())
    if min(cont, restart, invariance) >= 0.9:
        regime = "operator_switch"
    elif invariance <= 0.5:
        regime = "full_state_rewrite"
    else:
        regime = "no_separation"
    return dict(continue_acc=cont, restart_acc=restart, state_invariance=invariance, regime=regime)


def eval_d6_history_conflict(truncation_drop, conflict_follows_state_rate):
    """Full minus truncated accuracy, plus state-choice rate in binary conflicts.

    A drop of 0.3 or more, or a majority following history, triggers the
    history-dependent label. Keep both continuous metrics to expose ambiguity.
    """
    drop = _rate(truncation_drop, "truncation drop", -1)
    state = _rate(conflict_follows_state_rate, "conflict state-choice rate")
    regime = "history_dependent" if drop >= 0.3 or state < 0.5 else "state_closed"
    return dict(truncation_drop=drop, state_dominance=state, regime=regime)


_REGIMES = {
    "d1": {"bounded", "linear", "divergent"},
    "d2": {"smooth", "attractor_step", "mode_switch"},
    "d3": {"saturated", "scaling"},
    "d4": {"dense_global", "sparse_local"},
    "d5": {"operator_switch", "full_state_rewrite", "no_separation"},
    "d6": {"state_closed", "history_dependent"},
}
_UNIT = (0, 1)
_NONNEG = (0, math.inf)
_BOUNDS = {
    "d1": {"step1_err": _NONNEG, "stepk_err": _NONNEG, "growth_ratio": _NONNEG},
    "d2": {"smoothness_r2": _UNIT, "step_jump_ratio": _NONNEG, "monotone_score": _UNIT},
    "d3": {"slope": (-math.inf, math.inf), "max_to_min_ratio": (1, math.inf)},
    "d4": {"sparsity_ratio": _UNIT, "off_target_spillover": _UNIT},
    "d5": {"continue_acc": _UNIT, "restart_acc": _UNIT, "state_invariance": _UNIT},
    "d6": {"truncation_drop": (-1, 1), "state_dominance": _UNIT},
    "efficiency": dict.fromkeys(("neural_flops_proxy", "decoupled_flops_proxy",
                                 "neural_state_bytes", "decoupled_state_bytes"), _NONNEG),
}


def _check_json(value, path):
    """Reject nonfinite numbers in extensions too, including nested arrays."""
    if isinstance(value, dict):
        for key, child in value.items():
            _check_json(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_json(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be finite")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"{path} must be JSON data")


def validate_metrics_schema(metrics_dict):
    """Validate decoded JSON and return True, or raise ValueError naming the field."""
    if not isinstance(metrics_dict, dict) or metrics_dict.get("branch_id") not in (
        "B1", "B2", "B3", "B4", "B5"
    ):
        raise ValueError("branch_id must be B1 through B5")
    if type(metrics_dict.get("seed")) is not int or metrics_dict["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    _check_json(metrics_dict, "metrics")
    for section, fields in _BOUNDS.items():
        values = metrics_dict.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"missing or invalid {section}")
        if section in _REGIMES and values.get("regime") not in tuple(_REGIMES[section]):
            raise ValueError(f"invalid {section}.regime")
        for name, (low, high) in fields.items():
            value = values.get(name)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"invalid {section}.{name}")
    return True
