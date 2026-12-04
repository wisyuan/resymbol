"""Single-trajectory streaming adapter for ordered, repeated or reversed reports."""

import numpy as np


def _readout(states):
    # One redundant analog channel, not a boundary/phase indicator.
    x = np.asarray(states, dtype=float)
    return np.concatenate((x, x.mean(axis=-1, keepdims=True)), axis=-1)


def calibration_pairs(states, *, noise=0., rng=None):
    """Two repeated sensor exposures at each training state calibrate a no-change envelope."""
    rng = np.random.default_rng(0) if rng is None else rng
    obs = np.repeat(_readout(states).reshape(-1, np.shape(states)[-1]+1)[:, None, :], 2, axis=1)
    return {"obs": obs + rng.uniform(-noise, noise, obs.shape)}


def fit_frontend(train_data):
    repeated = np.asarray(train_data["obs"], dtype=float)
    if repeated.ndim != 3 or repeated.shape[1] != 2 or repeated.shape[-1] < 2:
        raise ValueError("two repeated training exposures per calibration state are required")
    peak = np.linalg.norm(repeated[:, 1] - repeated[:, 0], axis=-1).max()
    return {"threshold": float(max(2*peak, 1e-12)), "dimensions": repeated.shape[-1] - 1}


def encode_shell(states, *, mode="normal", repeats=1, planning=True, rng=None, noise=0.):
    """Generate the recording of a *released* block, never include forecast targets.

    ops publishes a prescheduled playback direction, packet count, exposure
    count and whether repeated exposures may occur. None identifies a boundary.
    private is evaluator-only. Prefix slicing uses the same cutoff for all keys.
    """
    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or not len(x) or mode not in {"normal", "stutter", "reverse"}:
        raise ValueError("expected a nonempty released [logical time, feature] block")
    rng = np.random.default_rng(0) if rng is None else rng
    if mode == "stutter" and np.isscalar(repeats) and repeats == 1:
        repeats = rng.integers(1, 5, len(x))
    counts = np.broadcast_to(np.asarray(repeats, dtype=int), (len(x),))
    if np.any(counts < 1):
        raise ValueError("each observation needs at least one exposure")
    reversed_playback = mode == "reverse"
    order = np.arange(len(x))[::-1] if reversed_playback else np.arange(len(x))
    report = np.repeat(order, counts[order])
    obs = _readout(x[report])
    obs += rng.uniform(-noise, noise, obs.shape)
    direction = (-1 if reversed_playback else 1) if planning else 0
    schedule = [direction, len(x), len(obs), int(np.any(counts != 1))]
    public = {"obs":obs, "ops":np.tile(schedule, (len(obs), 1)), "times":np.arange(len(obs))[:, None],
              "mask":np.ones((len(obs), 1), dtype=bool), "queries":np.zeros((len(obs), 1))}
    return public, {"logical_indices":report, "boundaries":(np.flatnonzero(np.diff(report)) + 1).tolist()}


def transform_prefix(frontend, public_prefix):
    """Emit only logically ordered observations justified by this physical prefix.

    Reverse playback buffers a whole declared block. Forward playback emits
    on arrival. No hidden order or retrospective boundary enters the adapter.
    """
    obs, ops = (np.asarray(public_prefix[k]) for k in ("obs", "ops"))
    if obs.ndim != 2 or obs.shape[1] != frontend["dimensions"]+1 or ops.shape != (len(obs), 4):
        raise ValueError("incorrect event-prefix dimensions")
    if not len(obs):
        return {"events":[], "boundaries":[], "status":"pending", "reason":"empty prefix"}
    direction, count, exposures, variable = map(int, ops[0])
    if np.any(ops != ops[0]) or direction not in (-1, 0, 1) or count <= 0 or len(obs) > exposures:
        raise ValueError("inconsistent public acquisition schedule")
    if not variable:
        cuts = np.arange(1, len(obs))
    else:
        cuts = np.flatnonzero(np.linalg.norm(np.diff(obs, axis=0), axis=-1) > frontend["threshold"])+1
    starts = [0, *map(int, cuts)]
    unfinished = len(obs) < exposures
    if direction == 0 or not np.asarray(public_prefix["mask"]).all():
        return {"events":[], "boundaries":list(map(int,cuts)), "status":"unknown",
                "reason":"missing playback direction or sensor coverage"}
    if direction < 0 and unfinished:
        return {"events":[], "boundaries":list(map(int,cuts)), "status":"pending", "reason":"reverse block incomplete"}
    # The all-constant two-packet control is only identifiable up to sensor
    # tolerance. A longer collision does not localize the missing transition.
    if not unfinished and count == 2 and len(starts) == 1:
        starts.append(len(obs)-1)
    collision = not unfinished and len(starts) != count
    if direction < 0 and not collision:
        starts.reverse()
    if direction < 0 and collision:
        starts = []
    events = [{"value":obs[i, :-1].tolist(), "position":j,
               "published_at":len(obs)-1 if direction < 0 else i, "sensor_index":i}
              for j,i in enumerate(starts)]
    return {"events":events, "boundaries":list(map(int,cuts)),
            "status":"unknown" if collision else "pending" if unfinished else "ok",
            "reason":"unlocalized transitions below sensor resolution" if collision else None}
