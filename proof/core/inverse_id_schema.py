"""Public wire format for blind system identification. Arrays are [world, time, feature]."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


PUBLIC = frozenset({"obs", "ops", "times", "mask", "queries"})
SCHEMA_VERSION = "2.0.0"
CONTROL_TYPES = {"mismatch", "nonidentifiability", "protocol_failure"}


def public_view(data, *, training):
    """Make immutable wire arrays. In training, op[t] maps obs[t] to target[t].

    For P visible observations, ops[P:H+P] are the scheduled controls. The
    first advances the last visible state to prediction step zero. Prefix
    controls must encode the observed history under the documented convention
    of the generating task, and must contain no unrevealed future transitions.
    """
    fields = PUBLIC | ({"targets"} if training else set())
    if not isinstance(data, dict) or set(data) != fields:
        raise ValueError(f"expected exactly {sorted(fields)}")
    result = {}
    for name in sorted(fields):
        a = np.asarray(data[name])
        if (a.ndim != 3 or min(a.shape) <= 0 or a.dtype.kind not in "biuf"
                or not np.isfinite(a).all()):
            raise ValueError(f"{name}: expected finite real [world,time,feature] data")
        result[name] = np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)
    batch, length, width = result["times"].shape
    if width != 1 or np.any(np.diff(result["times"].astype(float), axis=1) < 0):
        raise ValueError("times must have one nondecreasing coordinate")
    if any(a.shape[0] != batch or (name != "obs" and a.shape[1] != length)
           for name, a in result.items()):
        raise ValueError("inconsistent world/time dimensions")
    prefix = result["obs"].shape[1]
    if (training and prefix != length) or (not training and prefix >= length):
        raise ValueError("training needs full observations; prediction needs a strict prefix")
    mask = result["mask"]
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must contain only 0 or 1")
    if training and mask.shape[-1] not in (1, result["targets"].shape[-1]):
        raise ValueError("mask must be broadcastable to targets")
    return result


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def protocol_hash(path=None):
    path = Path(path) if path is not None else Path(__file__).with_name("blind_protocol.json")
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def array_hash(values):
    a = np.ascontiguousarray(values)
    h = hashlib.sha256(json_bytes([a.dtype.str, list(a.shape)]))
    h.update(a.tobytes())
    return h.hexdigest()


def validate_id_metrics(metrics):
    """Validate the evaluator's record after predictions and verdicts are sealed."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    json_bytes(metrics)  # strict JSON, including extension fields
    required = {"schema_version", "run_id", "seed", "split_summary", "protocol_hash",
                "branch_id", "prediction_ref", "in_family_rollout_nrmse",
                "identified_structure", "parameter_recovery_err", "parameter_identifiable",
                "efficiency_gain", "efficiency", "negative_controls"}
    if missing := required - metrics.keys():
        raise ValueError(f"missing id metrics: {sorted(missing)}")
    if metrics["schema_version"] != SCHEMA_VERSION or metrics["branch_id"] not in (
        "B1", "B2", "B3", "B4", "B5"
    ):
        raise ValueError("invalid schema version or source")
    if type(metrics["seed"]) is not int or metrics["seed"] < 0:
        raise ValueError("invalid seed")
    for key in ("protocol_hash",):
        value = metrics[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)):
            raise ValueError(f"{key} must be a SHA-256 digest")
    for key in ("prediction_ref", "run_id"):
        if not isinstance(metrics[key], str) or not metrics[key].strip():
            raise ValueError(f"missing {key}")
    if not isinstance(metrics["identified_structure"], dict) or not metrics["identified_structure"]:
        raise ValueError("empty identified_structure")
    if not isinstance(metrics["split_summary"], dict) or not metrics["split_summary"]:
        raise ValueError("empty split_summary")

    def numeric(value):
        return type(value) in (int, float) and math.isfinite(value)

    for key in ("in_family_rollout_nrmse", "efficiency_gain"):
        if not numeric(metrics[key]):
            raise ValueError(f"{key} must be finite")
    if metrics["in_family_rollout_nrmse"] < 0:
        raise ValueError("negative NRMSE")
    budgets = metrics["efficiency"]
    for key in ("baseline_ops", "model_ops", "baseline_bytes", "model_bytes"):
        if not isinstance(budgets, dict) or not numeric(budgets.get(key)) or budgets[key] < 0:
            raise ValueError(f"invalid efficiency.{key}")
    error = metrics["parameter_recovery_err"]
    if type(metrics["parameter_identifiable"]) is not bool:
        raise ValueError("missing prespecified parameter identifiability flag")
    if metrics["parameter_identifiable"]:
        if not numeric(error) or error < 0:
            raise ValueError("identifiable parameter needs a nonnegative error")
    elif error is not None or not str(metrics.get("parameter_uncertainty_reason") or "").strip():
        raise ValueError("unidentified parameter needs a null error and explanation")
    controls = metrics["negative_controls"]
    if not isinstance(controls, dict) or set(controls) != CONTROL_TYPES:
        raise ValueError("each of the three negative control groups must be reported")
    for group, cases in controls.items():
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"empty negative control group: {group}")
        for case in cases:
            if (not isinstance(case, dict) or case.get("expected") is None or "measured" not in case
                    or case["measured"] is None or case.get("passed") is not True):
                raise ValueError(f"missing or failed negative control in {group}")
    return True
