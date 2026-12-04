"""Evaluator-side builders for the phase-II public time and intervention conventions."""

import hashlib
import json
from pathlib import Path

import numpy as np

from inverse_id_schema import public_view


def frozen_config():
    return json.loads(Path(__file__).with_name("blind_protocol.json").read_text(encoding="utf-8"))


def _trajectory_arrays(states, actions):
    x = np.asarray(states)
    u = np.asarray(actions)
    if u.ndim == 2:
        u = u[..., None]
    if x.ndim != 3 or u.ndim != 3 or x.shape[:2] != (len(u), u.shape[1] + 1):
        raise ValueError("a trajectory with T+1 observations requires T actions")
    return x, u


def _design(x, length, times, queries, mask):
    batch, _, dim = x.shape
    t = np.broadcast_to(np.arange(length)[None, :, None], (batch, length, 1))
    q = np.broadcast_to(np.arange(dim)[None, None, :], (batch, length, dim))
    return {"times": t if times is None else times,
            "queries": q if queries is None else queries,
            "mask": np.ones((batch, length, 1), dtype=bool) if mask is None else mask}


def supervised_view(states, actions, *, times=None, queries=None, mask=None):
    """Action at training time t advances observation t to target t."""
    x, u = _trajectory_arrays(states, actions)
    design = _design(x, u.shape[1], times, queries, mask)
    return public_view({**design, "obs": x[:, :-1], "ops": u, "targets": x[:, 1:]}, training=True)


def rollout_view(states, actions, prefix, *, times=None, queries=None, mask=None):
    """Return a public request and separate private target; only the evaluator gets both.

    The dummy control at sample zero is fixed across worlds. For t>0 ops[t]
    advances observation t-1 to t, including the first scheduled prediction.
    """
    x, u = _trajectory_arrays(states, actions)
    if not 1 <= prefix < x.shape[1]:
        raise ValueError("rollout requires a nonempty prefix and future")
    schedule = np.concatenate([np.zeros_like(u[:, :1]), u], axis=1)
    design = _design(x, x.shape[1], times, queries, mask)
    request = public_view({**design, "obs": x[:, :prefix], "ops": schedule}, training=False)
    return request, x[:, prefix:].copy()


def split_summary(split_world_ids):
    """Reject a world in two splits, permit repeated intervention arms inside one split."""
    if set(split_world_ids) != {"train", "calibration", "test"}:
        raise ValueError("three disjoint world groups required")
    seen, summary = set(), {}
    for name, ids in split_world_ids.items():
        ids = list(map(str, ids))
        distinct = set(ids)
        if not distinct or seen & distinct:
            raise ValueError("empty or overlapping world group")
        seen.update(distinct)
        digest = hashlib.sha256(json.dumps(sorted(distinct), separators=(",", ":")).encode()).hexdigest()
        summary[name] = {"worlds": len(distinct), "trajectories": len(ids), "world_keys_sha256": digest}
    return summary
