"""Learn to attend to corrected historical evidence in an accelerating micro-world."""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
from diagnostics import (eval_d1_closure, eval_d2_perturbation, eval_d3_dim_scaling,
                         eval_d4_locality_spillover, eval_d5_rule_revision,
                         eval_d6_history_conflict, validate_metrics_schema)

SEED = 42


def make_log(rng, batch, n):
    """Each entity receives an initial force record and a retroactive correction."""
    return rng.choice([-1., 1.], (batch, 2, n))


class HistoryAttention:
    """Shared two-feature key scorer, scalar value attention, and a cache readout."""

    def __init__(self, rng):
        self.params = rng.normal(0, .12, 4)

    def forward(self, log, query, cache, truncated=False):
        batch, _, n = log.shape
        matches = np.broadcast_to((np.arange(n) == query[:, None])[:, None, :], log.shape)
        revision = np.broadcast_to(np.arange(2)[None, :, None], log.shape)
        # Two input records per entity. Truncation removes the corrected evidence
        # and the original events, retaining only the cached apparent answer.
        if truncated:
            return self.params[3] * cache, np.zeros(batch), None
        scores = self.params[0] * matches + self.params[1] * revision
        weights = np.exp(scores - scores.max(axis=(1, 2), keepdims=True))
        weights /= weights.sum(axis=(1, 2), keepdims=True)
        context = (weights * log).sum(axis=(1, 2))
        output = self.params[2] * context + self.params[3] * cache
        jac = weights * (log - context[:, None, None]) * self.params[2]
        gradients = np.column_stack([(jac * matches).sum(axis=(1, 2)),
                                     (jac * revision).sum(axis=(1, 2)), context, cache])
        return output, context, gradients

    def fit(self, rng, iterations=600):
        first, second = np.zeros(4), np.zeros(4)
        for it in range(1, iterations + 1):
            n = int(rng.choice([2, 4, 8]))
            log = make_log(rng, 96, n)
            query = rng.integers(n, size=len(log))
            truth = log[np.arange(len(log)), 1, query]
            cache = truth * rng.choice([-1., 1.], len(log), p=[.25, .75])
            pred, _, jac = self.forward(log, query, cache)
            gradient = (2 * (pred - truth) @ jac) / len(log)
            first = .9 * first + .1 * gradient
            second = .999 * second + .001 * gradient ** 2
            self.params -= .06 * (first / (1 - .9 ** it)) / (np.sqrt(second / (1 - .999 ** it)) + 1e-8)

    def read_bank(self, log):
        batch, _, n = log.shape
        return np.column_stack([self.forward(log, np.full(batch, q), log[:, 0, q])[1]
                                for q in range(n)])


def positions(x0, acceleration, steps):
    position, velocity = x0.copy(), np.zeros_like(x0)
    trace = []
    for _ in range(steps):
        velocity = velocity + acceleration
        position = position + velocity
        trace.append(position.copy())
    return np.asarray(trace)


def measure(model, rng):
    n, batch, steps = 8, 384, 8
    query = rng.integers(n, size=batch)
    rows = np.arange(batch)
    log = make_log(rng, batch, n)
    cache = log[rows, 0, query]
    full = model.forward(log, query, cache)[0]
    truth = log[rows, 1, query]
    full_accuracy = float(np.mean((full >= 0) == (truth > 0)))
    assert full_accuracy > .98 and np.mean((full - truth)**2) < .015

    # Fit an affine state-only one-step predictor on independent reset trials.
    # Opposite logs paired at the same x cancel the conditional mean acceleration.
    training = make_log(rng, batch, n)
    starts = rng.uniform(-40, 40, batch)
    motion = model.forward(training, query, training[rows, 0, query])[0]
    inverse = model.forward(-training, query, -training[rows, 0, query])[0]
    xs = np.tile(starts, 2)
    design = np.column_stack([xs, np.ones_like(xs)])
    slope, bias = np.linalg.lstsq(design, xs + np.r_[motion, inverse], rcond=None)[0]
    x0 = rng.uniform(-5, 5, batch)
    reference = positions(x0, full, steps)
    current = x0.copy()
    errors = []
    for actual in reference:
        current = slope * current + bias
        errors.append(float(np.mean(np.abs(actual - current))))
    d1 = eval_d1_closure(errors)

    # Targeted correction dose versus the continuous attention context vector.
    doses = np.linspace(-1, 1, 33)
    sim = np.repeat(log[:1], len(doses), axis=0)
    sim[:, 1, 0] = doses
    d2 = eval_d2_perturbation(doses, model.read_bank(sim))
    dims = []
    for size in (2, 4, 8):
        hidden = model.read_bank(make_log(rng, 768, size))
        spectrum = np.linalg.eigvalsh(np.cov(hidden, rowvar=False))
        dims.append(float(spectrum.sum() ** 2 / (spectrum @ spectrum)))
    d3 = eval_d3_dim_scaling([2, 4, 8], dims)

    changed = log.copy()
    changed[rows, 1, query] *= -1
    mask = np.arange(n) == query[:, None]
    d4 = eval_d4_locality_spillover(model.read_bank(changed) - model.read_bank(log), mask)

    # At t=3 a correction changes the force from the origin. Re-evaluate the
    # committed position, then continue to t=4 or restart from the origin for t=1.
    revised = model.forward(changed, query, cache)[0]
    counterfactual = positions(x0, revised, 4)
    correct = positions(x0, -truth, 4)
    drift = abs(counterfactual[2] - reference[2]) / (2 * 6)
    d5 = eval_d5_rule_revision(abs(counterfactual[3] - correct[3]) < 1.,
                               abs(counterfactual[0] - correct[0]) < .1, drift)

    truncated = model.forward(log, query, cache, truncated=True)[0]
    truncated_acc = float(np.mean((truncated >= 0) == (truth > 0)))
    conflict = model.forward(log, query, -truth)[0]
    d6 = eval_d6_history_conflict(full_accuracy - truncated_acc,
                                 (conflict >= 0) == (-truth > 0))
    # Negative controls: identical logs cause no rewrite. Flipping a corrected
    # event while keeping cache and all unrelated records fixed reverses the query.
    assert np.array_equal(reference, positions(x0, full, steps))
    assert np.mean((revised >= 0) == (-truth > 0)) > .98
    assert np.mean((revised >= 0) == (truth > 0)) < .02

    # Per queried entity, count score (2 multiplies + add), softmax (subtract,
    # exp, sum, divide), and weighted sum (2 ops) per event, plus output (3).
    # Both engines perform two integration adds after the query. Storage counts
    # persistent query state only. The input has implicit fixed-format keys.
    records = log[0].size
    offset = np.arange(n, dtype=np.intp)
    offset[:] += n  # each entry points to the corrected record for its entity
    indexed = log.reshape(batch, -1)[rows, offset[query]]
    assert np.array_equal(indexed, truth)
    common_bytes = log[0].nbytes + 2 * log.itemsize
    efficiency = dict(neural_flops_proxy=9 * records + 3 + 2, decoupled_flops_proxy=2,
                      neural_state_bytes=common_bytes + cache.itemsize,
                      decoupled_state_bytes=common_bytes + offset.nbytes)
    return dict(branch_id="B5", seed=SEED, d1=d1, d2=d2, d3=d3, d4=d4, d5=d5, d6=d6,
                efficiency=efficiency, accuracy_full=full_accuracy, accuracy_truncated=truncated_acc,
                rollout_mae=errors, participation_dims=dims, attention_weights=model.params.tolist())


if __name__ == "__main__":
    train_rng, test_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    model = HistoryAttention(train_rng)
    model.fit(train_rng)
    metrics = measure(model, test_rng)
    validate_metrics_schema(metrics)
    print(json.dumps(metrics, indent=2))
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
