"""A four-coordinate recurrent state seen through a variable number of sensors."""

import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
import diagnostics as probes


def augmented(x):
    return np.column_stack((x, np.ones(len(x))))


class Flow:
    def __init__(self, rng):
        # Each control rotates/mixes all four coordinates with contractive gain.
        self.a = [gain * np.linalg.qr(rng.normal(size=(4, 4)))[0]
                  for gain in (0.68, 0.78, 0.74)]
        self.b = rng.uniform(-0.25, 0.25, (3, 4))

    def step(self, z, op):
        return z @ self.a[op] + self.b[op]


class NeuralFlow:
    """Action-conditioned two-layer tanh cell. Only z persists to the next step."""

    def __init__(self, world, rng):
        self.weight = rng.normal(scale=.42, size=(4, 48))
        self.bias = rng.uniform(-.5, .5, 48)
        self.readout = []
        z = rng.uniform(-1, 1, (1000, 4))
        states = [z]
        for op in (0, 1, 2):
            z = world.step(z, op)
            states.append(z)
        train = np.vstack(states)
        features = self.features(train)
        for op in range(3):
            self.readout.append(np.linalg.lstsq(features, world.step(train, op), rcond=None)[0])

    def features(self, z):
        return augmented(np.tanh(z @ self.weight + self.bias))

    def step(self, z, op):
        return self.features(z) @ self.readout[op]

    def resume(self, history, checkpoint, op):
        # A checkpoint contains the recurrent hidden state at the end of history.
        if checkpoint is None:
            state, actions = history
            for action in actions:
                state = self.step(state, action)
        else:
            state = checkpoint
        return self.step(state, op)


def entity_scaling(net, rng):
    train = rng.uniform(-1, 1, (800, 4))
    test = rng.uniform(-1, 1, (400, 4))
    dims = []
    for n in (2, 4, 8):
        # Every entity reports two projections of the same latent position.
        sensor = rng.normal(size=(4, 2 * n))
        decoder = np.linalg.lstsq(train @ sensor, train, rcond=None)[0]
        code = (test @ sensor) @ decoder
        assert np.max(np.abs(code - test)) < 1e-9
        eig = np.linalg.eigvalsh(np.cov(net.step(code, 0), rowvar=False))
        dims.append(float(eig.sum()**2 / (eig @ eig)))
    return probes.eval_d3_dim_scaling([2, 4, 8], dims), dims


def main():
    rng = np.random.default_rng(42)
    world = Flow(rng)
    net = NeuralFlow(world, rng)
    x = rng.uniform(-.9, .9, (320, 4))
    rmse = lambda a, b: float(np.mean((a - b)**2)**.5)
    assert rmse(net.step(x, 0), world.step(x, 0)) < .02
    assert rmse(net.step(x, 1), world.step(x, 0)) > .15  # shuffled control

    neural = ref = x
    errors = []
    for op in rng.integers(3, size=16):
        ref, neural = world.step(ref, op), net.step(neural, op)
        errors.append(rmse(neural, ref))
    d1 = probes.eval_d1_closure(errors)

    doses = np.linspace(-.4, .4, 41)
    perturb = x[:1] + doses[:, None] * np.eye(4)[0]
    d2 = probes.eval_d2_perturbation(doses, net.step(perturb, 0))
    d3, dims = entity_scaling(net, rng)
    changes, masks = [], []
    for j in range(4):
        changes.append(net.step(x + .15 * np.eye(4)[j], 0) - net.step(x, 0))
        masks.append(np.broadcast_to(np.arange(4) == j, x.shape))
    d4 = probes.eval_d4_locality_spillover(np.vstack(changes), np.vstack(masks))

    # Prospective revision redirects operation a from bank 0 to bank 2.
    # Operation b (bank 1) retains its meaning in the two forks.
    dispatch = {"a": 0, "b": 1}
    checkpoint = net.step(x, dispatch["a"])
    before_revision = checkpoint.copy()
    dispatch["a"] = 2
    revised_a, b = dispatch["a"], dispatch["b"]
    continue_pos = net.step(checkpoint, b)
    restart_pos = net.step(net.step(x, revised_a), b)
    expected = world.step(world.step(x, 0), b)
    alternative = world.step(world.step(x, revised_a), b)
    dist = lambda a, b: np.linalg.norm(a - b, axis=1)
    positioned = (dist(expected, alternative) > .15)
    match = lambda a, truth: dist(a, truth) < .07
    d5 = probes.eval_d5_rule_revision(match(continue_pos, expected)[positioned],
                                      match(restart_pos, alternative)[positioned],
                                      dist(before_revision, checkpoint))

    history = (x, [0])
    full = net.resume(history, checkpoint, b)
    truncated = net.resume(None, checkpoint, b)
    conflict_history = (x, [revised_a])
    conflict = net.resume(conflict_history, checkpoint, b)
    history_only = net.resume(conflict_history, None, b)
    assert np.all(dist(history_only, alternative)[positioned] < .07)
    follows = dist(conflict, expected) < dist(conflict, alternative)
    d6 = probes.eval_d6_history_conflict(match(full, expected).mean() - match(truncated, expected).mean(),
                                         follows[positioned])
    metrics = dict(branch_id="B1", seed=42, d1=d1, d2=d2, d3=d3, d4=d4, d5=d5, d6=d6,
                   matched_d4_4=d4,
                   efficiency=dict(neural_flops_proxy=int(2*(net.weight.size + net.readout[0][:-1].size)
                                                           + net.bias.size),
                                   decoupled_flops_proxy=int(2*world.a[0].size),
                                   neural_state_bytes=checkpoint[0].nbytes, decoupled_state_bytes=x[0].nbytes),
                   measurements=dict(rollout_rmse=errors, effective_dims=dims,
                                     fork_trials=int(positioned.sum())))
    probes.validate_metrics_schema(metrics)
    assert d2["smoothness_r2"] >= .85 and d3["regime"] == "saturated"
    assert d4["regime"] == "dense_global" and d6["state_dominance"] >= .8
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print("B1:", *(d["regime"] for d in (d1, d2, d3, d4, d5, d6)),
          "R2=", d2["smoothness_r2"], "D6=", d6["state_dominance"])


if __name__ == "__main__":
    main()
