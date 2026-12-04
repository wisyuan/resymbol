"""Prefix-safe event proposals and evaluator-only interface measurements."""

import numpy as np

from diagnostics import eval_d1_closure


def _array(values, name):
    data = np.asarray(values, dtype=float)
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"{name} must be nonempty and finite")
    return data


def detect_transition_boundaries(traj, threshold_ratio=0.25, *, reference_step=1.0):
    """A boundary at t uses only x[t-1:t+1] and a fixed training scale."""
    x = _array(traj, "trajectory")
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) < 2 or not np.isfinite([threshold_ratio, reference_step]).all():
        raise ValueError("expected a trajectory with at least two steps and finite settings")
    if threshold_ratio < 0 or reference_step <= 0:
        raise ValueError("invalid boundary detection scale")
    step = np.linalg.norm(np.diff(x, axis=0), axis=1)
    indices = np.flatnonzero(step > threshold_ratio * reference_step) + 1
    return {"boundaries": indices.tolist(), "published_at": indices.tolist(),
            "stuttering_ratio": 1 - len(indices) / len(step), "micro_transitions": len(step)}


def score_boundaries(predicted, truth, tolerance=0):
    """Maximum cardinality ordered matching, then smallest localization error."""
    proposed, actual = list(predicted), list(truth)
    if tolerance < 0 or any(a != sorted(set(a)) for a in (proposed, actual)):
        raise ValueError("boundary indices must be sorted and unique")
    prev = [(0, 0)] * (len(actual) + 1)
    for p in proposed:
        row = [(0, 0)]
        for j, t in enumerate(actual):
            best = max(prev[j + 1], row[-1])
            if abs(p - t) <= tolerance:
                count, neg_error = prev[j]
                best = max(best, (count + 1, neg_error - abs(p - t)))
            row.append(best)
        prev = row
    matched, negative_error = prev[-1]
    return {"matched": matched, "proposed": len(proposed), "actual": len(actual),
            "precision": matched / len(proposed) if proposed else None,
            "recall": matched / len(actual) if actual else None,
            "mean_localization_error": -negative_error / matched if matched else None}


def eval_pseudo_b5_check(token_order_errors, causal_order_errors, *,
                         noise_floor=1e-8, closure_tolerance=0.05):
    """Both error curves must use identical logical endpoints, actions and budgets."""
    if noise_floor < 0 or closure_tolerance < 0:
        raise ValueError("invalid calibrated tolerance")
    raw, aligned = (_array(x, "endpoint errors") for x in (token_order_errors, causal_order_errors))
    if raw.shape != aligned.shape:
        raise ValueError("logical endpoints must match")
    before, after = eval_d1_closure(raw), eval_d1_closure(aligned)
    first, second = float(raw.mean()), float(aligned.mean())
    pseudo = (before["regime"] == "divergent" and after["regime"] == "bounded"
              and max(aligned) <= closure_tolerance and first > noise_floor and first >= 5 * second)
    return {"raw_d1": before, "aligned_d1": after, "raw_mean_error": first,
            "aligned_mean_error": second, "logical_endpoints": len(raw),
            "error_reduction_ratio": first / second if second else None,
            "ratio_note": None if second else "zero aligned error denominator",
            "is_pseudo_b5": bool(pseudo)}


def eval_factor_separation(raw_mixed_spillover, factored_spillover, cross_pos_intervention_acc,
                           *, four_cells, interaction_tolerance):
    """Matched factorial cells in order 00, 01, 10, 11, with common output coordinates."""
    cells = _array(four_cells, "factorial cells")
    if len(cells) != 4 or interaction_tolerance < 0:
        raise ValueError("expected four cells and a nonnegative interaction tolerance")
    raw = _array(raw_mixed_spillover, "original spillover")
    separated = _array(factored_spillover, "separated spillover")
    both = _array(cross_pos_intervention_acc, "paired cross-position success")
    if raw.shape != separated.shape or min(raw.min(), separated.min()) < 0 or np.any((both < 0) | (both > 1)):
        raise ValueError("invalid matched spillover or success scores")
    delta = cells[3] - cells[2] - cells[1] + cells[0]
    return {"raw_mixed_spillover": float(raw.mean()), "factored_spillover": float(separated.mean()),
            "cross_pos_intervention_acc": float(both.mean()), "paired_interventions": both.size,
            "factorial_interaction": delta.tolist(), "max_abs_interaction": float(np.max(abs(delta))),
            "detectable_interaction": bool(np.max(abs(delta)) > interaction_tolerance),
            "interaction_tolerance": interaction_tolerance}


def validate_interface_metrics(metrics):
    """Reject missing measurements and undefined scalars lacking their denominator evidence."""
    if "is_pseudo_b5" in metrics:
        required = {"boundaries", "published_at", "stuttering_ratio", "micro_transitions",
                    "raw_d1", "aligned_d1", "raw_mean_error", "aligned_mean_error",
                    "error_reduction_ratio", "logical_endpoints", "boundary_score"}
        if not required <= metrics.keys():
            raise ValueError("incomplete event measurements")
        score = metrics["boundary_score"]
        if not {"matched", "proposed", "actual", "precision", "recall", "mean_localization_error"} <= score.keys():
            raise ValueError("incomplete boundary matching")
        if not 0 <= metrics["stuttering_ratio"] <= 1 or metrics["micro_transitions"] < 1:
            raise ValueError("invalid stuttering denominator")
        for key in ("raw_mean_error", "aligned_mean_error"):
            if not np.isfinite(metrics[key]) or metrics[key] < 0:
                raise ValueError("invalid rollout error")
        ratio = metrics["error_reduction_ratio"]
        if ratio is None:
            if metrics["aligned_mean_error"] != 0 or not metrics.get("ratio_note"):
                raise ValueError("unexplained null ratio")
        elif not np.isfinite(ratio) or ratio < 0:
            raise ValueError("invalid error reduction")
    elif "factorial_interaction" in metrics:
        required = {"raw_mixed_spillover", "factored_spillover", "cross_pos_intervention_acc",
                    "paired_interventions", "max_abs_interaction", "detectable_interaction"}
        if not required <= metrics.keys() or metrics["paired_interventions"] < 1:
            raise ValueError("incomplete factor measurements")
        _array([metrics[k] for k in required - {"detectable_interaction"}], "factor measures")
        if not 0 <= metrics["cross_pos_intervention_acc"] <= 1:
            raise ValueError("invalid intervention accuracy")
    else:
        raise ValueError("unknown interface metrics")
    return True
