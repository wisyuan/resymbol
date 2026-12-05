"""Causal acquisition and candidate for the finite, instrumented Phase III controls."""
from itertools import combinations, product

import numpy as np


BLOCKS = ("a", "b", "c")
SUBSETS = [subset for k in range(4) for subset in combinations(BLOCKS, k)]
VIEWS = {"S": (), "O": (), **{"V_" + "".join(v): v for v in SUBSETS if 0 < len(v) < 3}, "F": BLOCKS}


def inputs(rng, count):
    """Random choices are coupled across every view and intervention of a world."""
    rule = rng.integers(2, size=count, dtype=np.uint8)
    masks = rng.integers(2, size=(count, 2, 2), dtype=np.uint8)
    odd = np.argsort(np.argsort(rng.random((count, 8)), axis=1), axis=1) < 4
    actions = np.diff(np.column_stack([np.zeros(count), odd]), axis=1).astype(bool)
    return rule, masks, actions.astype(np.uint8)


def transition(state, rule, action, gate):
    return state ^ (rule & action & gate)


def diagnostic(kind, policy, rule, masks, keep=BLOCKS, *, swapped=None):
    """A reachable donor checkpoint sets the context, with all other variables matched."""
    zero = np.zeros_like(rule)
    one = np.ones_like(rule)
    donor_context = one if policy == "I2" else zero
    if swapped is not None:
        donor_context = np.broadcast_to(np.asarray(swapped, dtype=rule.dtype), rule.shape)
    gate = donor_context if kind == "exchange_gate" else one
    if kind == "unexcited":
        gate = zero
    z = transition(zero, rule, one, gate)
    history = np.stack((zero, z), axis=1)
    public = history.copy() if kind == "public_probe" and policy in ("I1", "I2") else np.zeros_like(history)
    # The local-instrument and visible-sensor tasks have different measurement maps.
    # The third mask for the public-sensor task is an independent-of-rule nuisance.
    data = {}
    for i, key in enumerate(BLOCKS):
        if key not in keep:
            continue
        if kind == "local" and i == 0:
            data[key] = history.copy()
        elif i < 2:
            data[key] = masks[:, :, i].copy()
        elif kind in ("local", "public_probe"):
            data[key] = masks[:, :, 0] ^ masks[:, :, 1]
        else:
            data[key] = masks[:, :, 0] ^ masks[:, :, 1] ^ history
    return public, data


def request(view, public, blocks, actions, panel):
    # Construct an independent message: no reference to the acquisition object survives.
    msg = {"summary": np.array(panel, copy=True), "actions": actions.copy()}
    if view != "S":
        msg["obs"] = public.copy()
    msg.update({k: blocks[k].copy() for k in VIEWS[view]})
    for a in msg.values():
        a.flags.writeable = False
    return msg


def features(msg):
    allowed = {"summary", "actions", "obs", *BLOCKS}
    if not {"summary", "actions"} <= msg.keys() <= allowed:
        raise ValueError("candidate received extra or missing fields")
    n = len(msg["actions"])
    cols = [msg[k][:, -1] for k in ("obs", *BLOCKS) if k in msg]
    return np.column_stack(cols).astype(np.uint8) if cols else np.empty((n, 0), dtype=np.uint8)


def parity(x, cols):
    return np.bitwise_xor.reduce(x[:, cols], axis=1, initial=np.uint8(0))


def fit(msg, labels):
    x = features(msg)
    for width in range(1, x.shape[1] + 1):
        for cols in combinations(range(x.shape[1]), width):
            if np.array_equal(parity(x, cols), labels):
                return {"columns": list(cols), "constant": None}
    return {"columns": [], "constant": float(np.mean(labels))}


def predict(msg, model):
    x = features(msg)
    bit = (parity(x, model["columns"]) if model["columns"] else
           np.full(len(x), model["constant"]))
    # Both allowable transitions have closed eight-step solutions from a fresh zero state.
    odd = np.bitwise_xor.accumulate(msg["actions"], axis=1)
    treated = bit[:, None] * odd
    return np.stack((np.zeros_like(treated), treated), axis=1)


def execute_future(rule, actions):
    """Evaluator replays each arm stepwise; called only after all forecasts are sealed."""
    state = np.zeros((len(rule), 2), dtype=np.uint8)
    arms = np.array([0, 1], dtype=np.uint8)
    history = []
    for action in actions.T:
        state = transition(state, rule[:, None], action[:, None] * arms, 1)
        history.append(state.copy())
    return np.stack(history, axis=-1)


def transcript_counts(kind, policy, bit, subset):
    """Full two-event probability law, including fresh masks at both times."""
    masks = np.array(list(product((0, 1), repeat=4)), dtype=np.uint8).reshape(-1, 2, 2)
    rule = np.full(len(masks), bit, dtype=np.uint8)
    sensor, blocks = diagnostic(kind, policy, rule, masks, subset)
    records = np.column_stack([sensor, *(blocks[k] for k in subset)])
    vals, counts = np.unique(records, axis=0, return_counts=True)
    return {tuple(v): int(c) for v, c in zip(vals, counts)}
