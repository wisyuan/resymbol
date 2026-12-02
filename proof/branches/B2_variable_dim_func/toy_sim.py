"""Calibrate a shared per-coefficient neural cell on variable-length response fields."""

import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "core"))
import diagnostics as probes


GAIN = 0.82
COUNTS = (2, 4, 8, 12)
WIDTH = 8


def query(coefficients):
    """Periodic unit-spaced queries of compact linear hats of radius 4/3."""
    neighbors = np.roll(coefficients, 1, axis=-1) + np.roll(coefficients, -1, axis=-1)
    return coefficients + 0.25 * neighbors


def rms(array):
    return float(np.sqrt(np.mean(array**2)))


class SlotNet:
    """Random-feature tanh cell. Both coefficient heads are fitted by least squares."""

    def __init__(self, rng, x, event, history, target):
        self.weight = rng.normal(size=WIDTH)
        self.bias = rng.uniform(-0.4, 0.4, WIDTH)
        features = self.features(self.encode(x), event, history)
        self.heads = np.linalg.lstsq(features.reshape(-1, features.shape[-1]),
                                     np.stack((x, target), axis=-1).reshape(-1, 2),
                                     rcond=1e-10)[0]

    def encode(self, x):
        return np.tanh(x[..., None] * self.weight + self.bias)

    @staticmethod
    def features(h, event, history):
        return np.concatenate((h, event[..., None], history[..., None],
                               np.ones(h.shape[:-1] + (1,))), axis=-1)

    def infer(self, h, event, history, *, advance=True):
        return self.features(h, event, history) @ self.heads[:, int(advance)]


def sample(rng, worlds, count):
    history = rng.uniform(-1, 1, (worlds, count))
    x = 0.4 * history + rng.uniform(-0.75, 0.75, history.shape)
    event = rng.uniform(-0.55, 0.55, x.shape)
    return x, event, history, GAIN * x + event


def fit_encodings(rng, count):
    train = sample(rng, 240, count)
    # Rename and change the orientation of every basis coordinate.
    transform = np.eye(count)[:, rng.permutation(count)] * rng.choice([-1, 1], count)
    paired = tuple(a @ transform for a in train)
    model_a = SlotNet(rng, *train)
    model_b = SlotNet(rng, *paired)
    # Recover alignment only from paired states in the training worlds.
    left, _, right = np.linalg.svd(train[0].T @ paired[0])
    alignment = left @ right
    x, event, history, target = sample(rng, 160, count)
    a = model_a.infer(model_a.encode(x), event, history)
    b = model_b.infer(model_b.encode(x @ transform), event @ transform, history @ transform)
    aligned = query(b @ alignment.T)
    err = rms(aligned - query(a))
    unaligned = rms(query(b) - query(a))
    baseline = rms(query(target) - query(x))
    fit_error = rms(query(a) - query(target))
    assert fit_error < 0.05 * baseline
    assert err < 0.05 * baseline
    return model_a, dict(cross_code_rmse=err, unaligned_rmse=unaligned,
                         transition_rmse=fit_error, persistence_rmse=baseline)


def participation_ratio(hidden):
    # Full, unlabelled hidden covariance. The estimator receives no slot count.
    flat = hidden.reshape(len(hidden), -1)
    centered = flat - flat.mean(axis=0)
    eigen = np.linalg.eigvalsh(centered.T @ centered)
    return float(eigen.sum()**2 / (eigen @ eigen))


def matched_four_query_probe(model, x, history):
    """Match B1's four coordinates and +0.15 dose with the event held fixed."""
    mask = np.arange(4) == (np.arange(len(x)) % 4)[:, None]
    zero_event = np.zeros_like(x)
    base = model.infer(model.encode(x), zero_event, history)
    changed = model.infer(model.encode(x + 0.15 * mask), zero_event, history)
    return probes.eval_d4_locality_spillover(query(changed) - query(base), mask)


def diagnose(rng, model, x, history):
    count = x.shape[1]
    h = model.encode(x)
    zeros = np.zeros_like(x)
    truth, rollout_h = x, h
    errors = []
    for _ in range(10):
        event = rng.uniform(-0.25, 0.25, x.shape)
        truth = GAIN * truth + event
        rollout_h = model.encode(model.infer(rollout_h, event, zeros))
        errors.append(rms(rollout_h - model.encode(truth)))

    doses = np.linspace(0, 0.5, 31)
    responses = []
    for dose in doses:
        perturbed = x[:48].copy()
        perturbed[:, 0] += dose
        prediction = model.infer(model.encode(perturbed), zeros[:48], history[:48])
        responses.append(query(prediction).ravel())

    target_index = rng.integers(count, size=len(x))
    target_mask = np.arange(count) == target_index[:, None]
    delta_event = target_mask * rng.uniform(0.3, 0.5, (len(x), 1))
    sham = model.infer(h, zeros, history)
    delta = query(model.infer(h, delta_event, history)) - query(sham)

    # Rule revision reverses the sign of subsequent inputs. The neutral revision
    # command decodes and re-encodes the existing coefficients using head zero.
    before = model.infer(h, delta_event, history)
    before_h = model.encode(before)
    revised = model.infer(before_h, zeros, x, advance=False)
    cont = query(model.infer(model.encode(revised), -delta_event, x))
    restart = model.infer(h, -delta_event, history)
    restart = query(model.infer(model.encode(restart), -delta_event, x))
    cont_ref = query(GAIN * (GAIN * x + delta_event) - delta_event)
    restart_ref = query(GAIN * (GAIN * x - delta_event) - delta_event)
    assert np.min(np.abs((cont_ref - restart_ref)[target_mask])) > 0.4
    # Use dimensionless displacement relative to the training coordinate range.
    drift = np.linalg.norm(model.encode(revised) - before_h, axis=-1).mean(axis=1)
    drift /= np.sqrt(WIDTH) * 2  # the tanh state has coordinate range two

    full = query(model.infer(h, delta_event, history))
    truncated = query(model.infer(h, delta_event, zeros))
    reference = query(GAIN * x + delta_event)
    tolerance = 0.025
    full_matches = np.abs(full - reference) < tolerance
    truncated_matches = np.abs(truncated - reference) < tolerance
    # Swap in the complete history from another held-out world, whose state
    # implies a different answer. Measure only identifiable conflicts.
    alternate_x = np.roll(x, 1, axis=0)
    alternate_history = np.roll(history, 1, axis=0)
    alternate = query(GAIN * alternate_x + delta_event)
    conflict = query(model.infer(h, delta_event, alternate_history))
    distinguishable = np.abs(reference - alternate) > 4 * tolerance
    assert distinguishable.mean() > 0.5
    follows_state = np.abs(conflict - reference) < np.abs(conflict - alternate)
    return dict(
        d1=probes.eval_d1_closure(errors),
        d2=probes.eval_d2_perturbation(doses, responses),
        d4=probes.eval_d4_locality_spillover(delta, target_mask),
        d5=probes.eval_d5_rule_revision(
            np.abs((cont - cont_ref)[target_mask]) < tolerance,
            np.abs((restart - restart_ref)[target_mask]) < tolerance, drift),
        d6=probes.eval_d6_history_conflict(
            float(full_matches.mean() - truncated_matches.mean()), follows_state[distinguishable]),
        rollout_hidden_rmse=errors,
    )


def main():
    rng = np.random.default_rng(42)
    dimensions, fits = [], []
    for count in COUNTS:
        model, fit = fit_encodings(rng, count)
        x, _, history, _ = sample(rng, 512, count)
        h = model.encode(x)
        dimensions.append(participation_ratio(h))
        fits.append(fit)
        if count == 4:
            four_query = matched_four_query_probe(model, x, history)
    # Negative control at N=12: operating in the wrong coordinate system breaks
    # alignment despite two individually accurate networks.
    assert fits[-1]["unaligned_rmse"] > 10 * fits[-1]["cross_code_rmse"]
    results = diagnose(rng, model, x, history)
    count, width = h.shape[1:]
    ids = np.arange(count, dtype=np.int32)
    # Per recurrent update: dot product then encode (multiply, add, tanh).
    # An exact sparse coefficient table scales all active values and adds u.
    results.update(
        branch_id="B2", seed=42, d3=probes.eval_d3_dim_scaling(COUNTS, dimensions),
        entity_counts=list(COUNTS), effective_dimensions=dimensions, heldout_fits=fits,
        matched_d4_4=four_query,
        efficiency=dict(neural_flops_proxy=count * (2 * model.heads.shape[0] - 1 + 3 * width),
                        decoupled_flops_proxy=2 * count, neural_state_bytes=h[0].nbytes + ids.nbytes,
                        decoupled_state_bytes=x[0].nbytes + ids.nbytes),
    )
    probes.validate_metrics_schema(results)
    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    print(json.dumps({k: results[k] for k in ("d1", "d2", "d3", "d4", "d5", "d6")}))


if __name__ == "__main__":
    main()
