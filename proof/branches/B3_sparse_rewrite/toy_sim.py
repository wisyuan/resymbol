"""Fit and probe a codebook-feedback neural transition for local entity bindings."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import diagnostics as d

CODE = np.eye(2)
COMMAND = np.eye(3)
HOLD, FLIP, COPY = range(3)


def features(current, source, command):
    return np.concatenate((current, source, COMMAND[command]), axis=-1)


class NeuralRewrite:
    """Shared two-layer ReLU network with fitted readout and nearest-code feedback."""

    def __init__(self, rng):
        self.weight = rng.normal(size=(7, 48))
        self.bias = rng.normal(scale=.7, size=48)
        n_train = 2400
        current, source = rng.integers(2, size=(2, n_train))
        command = rng.integers(3, size=n_train)
        # Nearby variants train the same binding. Held-out rollouts use whole worlds.
        noisy = CODE[current] + rng.normal(scale=.04, size=(n_train, 2))
        data = features(noisy, CODE[source], command)
        labels = np.where(command == COPY, source, np.where(command == FLIP, 1-current, current))
        self.readout = np.linalg.lstsq(self.hidden(data), CODE[labels], rcond=1e-10)[0]

    def hidden(self, data):
        return np.maximum(data @ self.weight + self.bias, 0)

    def step(self, state, dest, src, command, *, analog=False):
        batch, entities, _ = state.shape
        rows = np.arange(batch)
        local_cmd = np.full((batch, entities), HOLD)
        local_cmd[rows, dest] = command
        source = np.broadcast_to(state[rows, src, None, :], state.shape)
        logits = self.hidden(features(state, source, local_cmd)) @ self.readout
        return logits if analog else CODE[logits.argmax(axis=-1)]


def truth(state, dest, src, command):
    rows = np.arange(len(state))
    result = state.copy()
    old = state[rows, dest]
    result[rows, dest] = np.where(command == COPY, state[rows, src],
                                  np.where(command == FLIP, 1-old, old))
    return result


def participation_dimension(worlds):
    flattened = worlds.reshape(len(worlds), -1)
    covariance = np.cov(flattened, rowvar=False, bias=True)
    return float(np.trace(covariance)**2 / np.sum(covariance**2))


def main():
    seed = 42
    rng = np.random.default_rng(seed)
    model = NeuralRewrite(rng)
    batch, entities = 384, 8
    initial = rng.integers(2, size=(batch, entities))
    bits, state = initial, CODE[initial]
    errors = []
    for _ in range(12):
        dest, src = rng.integers(entities, size=(2, batch))
        command = rng.integers(3, size=batch)
        bits = truth(bits, dest, src, command)
        state = model.step(state, dest, src, command)
        errors.append(float(np.mean(state.argmax(-1) != bits)))
    assert max(errors) <= .02

    # Perturb one binding on the line between orthogonal codes. Record the
    # actual feedback state at the next tick and retain the prequantizer control.
    doses = np.linspace(0, 1, 41)
    start = np.repeat(state[:1], len(doses), axis=0)
    start[:, 0] = np.column_stack((1-doses, doses))
    decoded = model.step(start, 0, 1, HOLD)[:, 0]
    analog = model.step(start, 0, 1, HOLD, analog=True)[:, 0]
    changes = np.linalg.norm(np.diff(decoded, axis=0), axis=1)
    crossings = np.flatnonzero(changes)
    assert len(crossings) == 1 and 0 < crossings[0] < len(doses)-2
    assert len(np.unique(analog, axis=0)) > len(doses)//2

    counts = [4, 6, 8]
    dimensions = []
    for n in counts:
        # Full factorial removes finite-sample covariance bias at the D3 cutoff.
        sample = (np.arange(2**n)[:, None] >> np.arange(n)) % 2
        dimensions.append(participation_dimension(model.step(CODE[sample], 0, 0, FLIP)))

    dest, src = rng.integers(entities, size=(2, batch))
    hold = model.step(state, dest, src, HOLD)
    flipped = model.step(state, dest, src, FLIP)
    delta = np.linalg.norm(flipped - hold, axis=-1)
    targets = np.arange(entities) == dest[:, None]
    d4 = d.eval_d4_locality_spillover(delta, targets)
    # Mislabel the target on every trial. The off-target test must catch it.
    assert d.eval_d4_locality_spillover(delta, np.roll(targets, 1, axis=1))["off_target_spillover"] > .8

    # Rule a changes its source from entity 1 to 2. Rule b copies entity 0 to 3.
    # Opposite source values guarantee distinct answers under the two forks.
    worlds = initial.copy()
    worlds[:, 2] = 1 - worlds[:, 1]
    snapshot = model.step(CODE[worlds], 0, 1, COPY)
    revised = model.step(snapshot, 0, 2, HOLD)
    cont = model.step(revised, 3, 0, COPY)
    restart = model.step(model.step(CODE[worlds], 0, 2, COPY), 3, 0, COPY)
    drift = np.mean(revised.argmax(-1) != snapshot.argmax(-1), axis=1)
    d5 = d.eval_d5_rule_revision(cont[:, 3].argmax(-1) == worlds[:, 1],
                                 restart[:, 3].argmax(-1) == worlds[:, 2], drift)

    # Compare prefix replay with restoration of the saved recurrent state.
    replay = model.step(model.step(CODE[worlds], 0, 1, COPY), 3, 0, COPY)
    truncated = model.step(snapshot.copy(), 3, 0, COPY)
    patched = model.step(snapshot, 0, 0, FLIP)
    conflict = model.step(patched, 3, 0, COPY)
    full_acc = np.mean(replay[:, 3].argmax(-1) == worlds[:, 1])
    trunc_acc = np.mean(truncated[:, 3].argmax(-1) == worlds[:, 1])
    follows_state = np.mean(conflict[:, 3].argmax(-1) == 1-worlds[:, 1])

    width = model.weight.shape[1]
    # Multiply-adds, one hidden bias and one ReLU comparison per hidden unit,
    # plus a code choice per entity. Engine counts source read and target write.
    metrics = dict(branch_id="B3", seed=seed, d1=d.eval_d1_closure(errors),
                   d2=d.eval_d2_perturbation(doses, decoded),
                   d3=d.eval_d3_dim_scaling(counts, dimensions), d4=d4, d5=d5,
                   d6=d.eval_d6_history_conflict(full_acc - trunc_acc, follows_state),
                   efficiency=dict(neural_flops_proxy=entities*(2*(model.weight.size + model.readout.size)
                                                                + 2*width + 1),
                                   decoupled_flops_proxy=2, neural_state_bytes=state[0].nbytes,
                                   decoupled_state_bytes=bits[0].astype(np.uint8).nbytes),
                   measurements=dict(entities=counts, participation_dimensions=dimensions,
                                     rollout_error=errors, first_crossing_interval=doses[crossings[0]:crossings[0]+2].tolist(),
                                     analog_r2=d.eval_d2_perturbation(doses, analog)["smoothness_r2"],
                                     heldout_worlds=batch))
    assert metrics["d2"]["regime"] == "attractor_step" and d4["regime"] == "sparse_local"
    d.validate_metrics_schema(metrics)
    Path(__file__).with_name("metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
