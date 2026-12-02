"""Fit a guarded recurrent cell and intervene on its rule register and position."""

import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
import diagnostics as probes


def physical(x, mode, op):
    if op == "a":
        return x + (3 if mode else 1)
    if op == "b":
        return 2*x
    return .75*x + (x >= 0)


class SwitchedCell:
    """One threshold neuron and smooth tanh units with a scalar linear skip."""

    def __init__(self, rng):
        self.weights = rng.uniform(.2, 1.1, 4)
        self.bias = rng.uniform(-.4, .4, 4)
        self.banks = {}
        for mode in (0, 1):
            for op in ("a", "b", "guard"):
                x = np.sort(rng.uniform(-5, 5, 900))
                y = physical(x, mode, op) + rng.normal(0, .006, len(x))
                # Refine a suspected discontinuity with new training queries.
                # Even a small guard error can put a rollout in the wrong basin.
                i = np.argmax(abs(np.diff(y)))
                if abs(y[i + 1] - y[i]) > .25:
                    extra = np.linspace(x[i], x[i + 1], 130)[1:-1]
                    x = np.insert(x, i + 1, extra)
                    y = np.insert(y, i + 1, physical(extra, mode, op) + rng.normal(0, .006, len(extra)))
                    i = np.argmax(abs(np.diff(y)))
                threshold = (x[i + 1] + x[i])/2
                features = np.column_stack((self.smooth(x), x >= threshold))
                readout = np.linalg.lstsq(features, y, rcond=1e-9)[0]
                self.banks[mode, op] = threshold, readout

    def smooth(self, x):
        return np.column_stack((np.ones(len(x)), x,
                                np.tanh(x[:, None]*self.weights + self.bias)))

    def step(self, state, op, target=0):
        mode, coords = state
        threshold, w = self.banks[int(mode), op]
        x = coords[:, target]
        new = coords.copy()
        new[:, target] = self.smooth(x) @ w[:-1] + (x >= threshold)*w[-1]
        return mode, new

    @staticmethod
    def revise(state, new_mode):
        return np.uint8(new_mode), state[1]

    def query(self, history, checkpoint, op):
        if checkpoint is None:
            state, actions = history
            for event in actions:
                state = self.step(state, event)
        else:
            state = checkpoint
        return self.step(state, op)[1]


def rms(x):
    return float(np.mean(x*x)**.5)


def main():
    rng = np.random.default_rng(42)
    net = SwitchedCell(rng)
    coords = rng.uniform(-.9, .9, (600, 2))
    start = np.uint8(0), coords

    state = start
    truth = coords.copy()
    errors = []
    for i in range(12):
        j = i % 2
        state = net.step(state, "guard", j)
        truth[:, j] = physical(truth[:, j], 0, "guard")
        errors.append(rms(state[1] - truth))
    assert max(errors) < .15
    d1 = probes.eval_d1_closure(errors)

    doses = np.linspace(-.4, .4, 81)
    sweep = np.column_stack((doses, np.zeros_like(doses)))
    response = net.step((0, sweep), "guard")[1]
    d2 = probes.eval_d2_perturbation(doses, response)
    # A smooth expert alone must lose the boundary signature.
    _, smooth_w = net.banks[0, "guard"]
    assert probes.eval_d2_perturbation(doses, net.smooth(doses) @ smooth_w[:-1])["regime"] == "smooth"

    dims = []
    train = rng.uniform(-1, 1, (400, 2))
    for n in (2, 4, 8):
        views = rng.normal(size=(2, n))
        decoder = np.linalg.lstsq(train @ views, train, rcond=None)[0]
        z = net.step((0, coords @ views @ decoder), "guard")[1]
        eig = np.linalg.eigvalsh(np.cov(z, rowvar=False))
        dims.append(float(eig.sum()**2 / (eig @ eig)))
    d3 = probes.eval_d3_dim_scaling([2, 4, 8], dims)
    effects, masks = [], []
    for j in (0, 1):
        bumped = coords + .15*np.eye(2)[j]
        effects.append(net.step((0, bumped), "guard", j)[1] - net.step(start, "guard", j)[1])
        masks.append(np.broadcast_to(np.arange(2) == j, coords.shape))
    d4 = probes.eval_d4_locality_spillover(np.vstack(effects), np.vstack(masks))

    old = net.step(start, "a")
    pos_before_edit = old[1].copy()
    revised = net.revise(old, 1)
    continued = net.step(revised, "b")[1][:, 0]
    restarted = net.step(net.step(net.revise(start, 1), "a"), "b")[1][:, 0]
    c_ref = physical(physical(coords[:, 0], 0, "a"), 1, "b")
    r_ref = physical(physical(coords[:, 0], 1, "a"), 1, "b")
    assert np.all(abs(c_ref - r_ref) > 3)
    d5 = probes.eval_d5_rule_revision(abs(continued - c_ref) < .1, abs(restarted - r_ref) < .1,
                                      np.linalg.norm(revised[1] - pos_before_edit, axis=1) / 2)

    history = (start, ["a"])
    other_history = (net.revise(start, 1), ["a"])
    full = net.query(history, revised, "b")[:, 0]
    truncated = net.query(None, revised, "b")[:, 0]
    conflict = net.query(other_history, revised, "b")[:, 0]
    history_only = net.query(other_history, None, "b")[:, 0]
    assert np.mean(abs(history_only - r_ref) < .1) > .95
    acc = lambda x: np.mean(abs(x - c_ref) < .1)
    d6 = probes.eval_d6_history_conflict(acc(full) - acc(truncated),
                                         abs(conflict - c_ref) < abs(conflict - r_ref))
    # Count multiply/add, activation and comparison as one each.
    hidden = len(net.weights)
    flop_count = 3*hidden + 2*(hidden + 1) + 3  # tanh units, affine readout, gated offset
    size = start[0].nbytes + coords[0].nbytes
    metrics = dict(branch_id="B4", seed=42, d1=d1, d2=d2, d3=d3, d4=d4, d5=d5, d6=d6,
                   efficiency=dict(neural_flops_proxy=flop_count, decoupled_flops_proxy=3,
                                   neural_state_bytes=size, decoupled_state_bytes=size),
                   measurements=dict(rollout_rmse=errors, effective_dims=dims,
                                     guard_threshold=float(net.banks[0, "guard"][0]), fork_trials=len(coords)))
    probes.validate_metrics_schema(metrics)
    assert d2["regime"] == "mode_switch" and d5["regime"] == "operator_switch"
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print("B4:", *(d["regime"] for d in (d1, d2, d3, d4, d5, d6)),
          "jump ratio=", d2["step_jump_ratio"], "fork=", d5["continue_acc"], d5["restart_acc"])


if __name__ == "__main__":
    main()
