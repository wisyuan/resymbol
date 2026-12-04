"""Fitted two-channel transitions and paired interventions for the Phase II calibration."""

import hashlib
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
import diagnostics as d


EVENTS = ("advance", "next", "guard", "prospective", "retroactive", "current", "recall")
BETA = 400.
NOISE = 1e-4
TOL = .06
# Stable four-dimensional mixing; the other two worlds update addressed slots.
MIX = .35 * np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                       [1, 1, -1, -1], [1, -1, -1, 1.]])


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


def sample(branch, rng, n, width):
    if branch == "B3":
        return rng.choice([-1., 1.], (n, width))
    return rng.uniform(-1., 1., (n, width))


def teacher(branch, x, history, mode, event, target, smooth=False):
    """Task labels only. History records the original position at the first event."""
    use = (np.arange(x.shape[1]) == target[:, None])
    if event == "recall":
        return history, mode
    if event == "current":
        return x, mode
    if event == "prospective":
        return x, np.ones_like(mode)
    if event == "retroactive":
        # Correct the first advance from the saved initial evidence under the new rule.
        return teacher(branch, history, history, np.ones_like(mode), "advance", target, smooth)
    if branch == "B1":
        if event == "advance":
            return x @ MIX + .35*(2*mode[:, None]-1), mode
        return x @ MIX.T - .2, mode
    if branch == "B3":
        movement = np.where(mode[:, None] == 1, -x, x) if event == "advance" else -x
    elif event == "advance":
        movement = .75*x + .5*(2*mode[:, None]-1)
    elif event == "guard":
        movement = .75*x + (sigmoid(BETA*x) if smooth else (x >= 0))
    else:
        movement = .7*x + .1
    return np.where(use, movement, x), mode


class DualCell:
    """Shared random tanh hidden units and fitted action-conditioned linear heads.

    Both channels enter every head. The decoded mode is a predicted output even on
    the revision commands. A one-hot event selects a learned head, never a source.
    """

    def __init__(self, branch, rng, training, smooth=False):
        self.branch, self.smooth = branch, smooth
        x, h, mode, target = training
        dim = x.shape[1] if branch == "B1" else 1
        self.weight = rng.normal(scale=.4, size=(2*dim, 8))
        self.bias = rng.normal(scale=.2, size=8)
        self.head = {}
        self.center = None
        if branch == "B4":
            # Symmetric bounded training scan, half-height location. The maximum
            # single derivative is a noisy and inconsistent estimator on a flat peak.
            grid = np.linspace(-.02, .02, 1024)
            truth, _ = teacher(branch, grid[:, None], grid[:, None], np.zeros(len(grid)),
                               "guard", np.zeros(len(grid), dtype=int), smooth)
            labels = truth[:, 0] + rng.uniform(-NOISE, NOISE, len(grid))
            half_height = (labels[0] + labels[-1]) / 2
            hi = np.flatnonzero(labels >= half_height)[0]
            self.center = float(np.interp(half_height, labels[hi-1:hi+1], grid[hi-1:hi+1]))
        for event in EVENTS:
            fs = self.features(x, h, mode, target)
            next_x, next_mode = teacher(branch, x, h, mode, event, target, smooth)
            positions = next_x if branch == "B1" else next_x.reshape(-1, 1)
            modes = np.repeat(next_mode, len(positions)//len(x))
            labels = np.column_stack((positions, modes))
            labels += rng.uniform(-NOISE, NOISE, size=labels.shape)
            self.head[event] = np.linalg.lstsq(fs, labels, rcond=1e-8)[0]

    def features(self, x, h, mode, target):
        n, dim = x.shape
        if self.branch == "B1":
            pairs = np.column_stack((x, h))
            active = None
        else:
            pairs = np.column_stack((x.ravel(), h.ravel()))
            active = (np.arange(dim) == target[:, None]).ravel()[:, None]
            mode = np.repeat(mode, dim)
        layers = [np.ones((len(pairs), 1)), pairs, np.tanh(pairs @ self.weight + self.bias)]
        if self.branch == "B4":
            z = pairs[:, :1] - self.center
            layers.append(sigmoid(BETA*z) if self.smooth else (z >= 0))
        features = np.column_stack(layers)
        features = np.column_stack((features, features * mode[:, None]))
        if active is not None:
            features = np.column_stack((features, features * active))
        return features

    def forward(self, x, history, mode, event, target):
        output = self.features(x, history, mode, target) @ self.head[event]
        coords = output[:, :-1].reshape(x.shape)
        if self.branch == "B3":
            coords = np.where(coords >= 0, 1., -1.)
        mode_out = output[:, -1].reshape(len(x), -1).mean(axis=1) >= .5
        return coords, mode_out.astype(float)


def draws(branch, rng, n, width):
    x = sample(branch, rng, n, width)
    evidence = sample(branch, rng, n, width)
    mode = rng.integers(2, size=n).astype(float)
    target = rng.integers(width, size=n)
    return x, evidence, mode, target


def all_match(result, target):
    return np.max(abs(result - target), axis=1) < TOL


def digest(arrays):
    hasher = hashlib.sha256()
    for array in arrays:
        hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


def participation(x):
    eig = np.linalg.eigvalsh(np.cov(x, rowvar=False))
    return float(eig.sum()**2 / (eig @ eig))


def d3_probe(net, branch, train_x, test_x, rng):
    dims = []
    counts = [2, 4, 8]
    for n in counts:
        if branch == "B3":
            patterns = np.arange(2**n)[:, None]
            state = 2*((patterns >> np.arange(n)) % 2) - 1.
        else:
            # Two sensor readings per entity; additional sensors share latent factors.
            sensor = rng.normal(size=(train_x.shape[1], 2*n))
            decode = np.linalg.lstsq(train_x @ sensor, train_x, rcond=None)[0]
            state = test_x @ sensor @ decode
        index = np.zeros(len(state), dtype=int)
        predicted, _ = net.forward(state, np.zeros_like(state), index, "current", index)
        dims.append(participation(predicted))
    return d.eval_d3_dim_scaling(counts, dims), dims


def dose_probe(net, event):
    doses = np.linspace(-.4, .4, 80)  # even grid avoids sampling a tie at zero
    width = 4 if net.branch == "B1" else 2
    state = np.zeros((len(doses), width))
    state[:, 0] = doses
    zeros = np.zeros(len(doses), dtype=int)
    y, _ = net.forward(state, np.zeros_like(state), zeros, event, zeros)
    return d.eval_d2_perturbation(doses, y)


def guard_probes(hard, smooth):
    gaps = .2 * .5**np.arange(12)
    x = np.r_[-gaps, gaps][:, None]
    zeros = np.zeros(len(x), dtype=int)
    heights, predictions = [], []
    for net in (hard, smooth):
        y, _ = net.forward(x, np.zeros_like(x), zeros, "guard", zeros)
        predictions.append(y[:, 0])
        heights.append((y[len(gaps):]-y[:len(gaps)]).ravel())
    # Score hypotheses against the paired hard-world observations at each resolution.
    target, _ = teacher("B4", x, np.zeros_like(x), zeros, "guard", zeros)
    consistent = []
    for i in range(len(gaps)):
        indices = [i, i+len(gaps)]
        candidates = [name for name, pred in zip(("hard", "sigmoid"), predictions)
                      if np.max(abs(pred[indices] - target[indices, 0])) <= 2*NOISE]
        consistent.append(candidates)
    assert consistent[0] == ["hard", "sigmoid"] and consistent[-1] == ["hard"]
    assert heights[0][-1] > .9 and heights[1][-1] < .1
    return dict(smooth_gate_jump_ratio=dose_probe(smooth, "guard")["step_jump_ratio"],
                half_gaps=gaps.tolist(), hard_contrasts=heights[0].tolist(),
                smooth_contrasts=heights[1].tolist(), compatible=consistent,
                beta=BETA, absolute_tolerance=2*NOISE)


def rollout_statistics(predictions, truths, train_targets, rng, protocol, categorical=False):
    """Paired initial-state-persistence contrast, resampled by independent world."""
    scale = np.std(train_targets, axis=0).clip(min=protocol["normalization"]["scale_floor"])
    if categorical:
        # Fixed categorical code range from the protocol.
        scale[:] = protocol["normalization"]["constant_or_categorical_range"]
    pred = np.stack(predictions[1:], axis=1)
    truth = np.stack(truths, axis=1)
    measured = truth + rng.uniform(-NOISE, NOISE, truth.shape)
    initial = predictions[0][:, None]
    model_loss = np.mean(((pred-measured)/scale)**2, axis=(1, 2))
    persistence_loss = np.mean(((initial-measured)/scale)**2, axis=(1, 2))
    settings = protocol["statistics"]
    bootstrap = np.random.default_rng(settings["bootstrap_seed"])
    index = bootstrap.integers(len(pred), size=(settings["bootstrap_replicates"], len(pred)))
    diffs = np.sqrt(persistence_loss[index].mean(axis=1)) - np.sqrt(model_loss[index].mean(axis=1))
    return dict(nrmse=float(np.sqrt(model_loss.mean())),
                step_nrmse=np.sqrt(np.mean(((pred-measured)/scale)**2, axis=(0, 2))).tolist(),
                persistence_nrmse=float(np.sqrt(persistence_loss.mean())),
                persistence_minus_fitted_ci95=np.quantile(diffs, [.025, .975]).tolist(),
                noise_floor_nrmse=float(np.mean(((measured-truth)/scale)**2)**.5),
                fitted_world_mse=model_loss.tolist(), persistence_world_mse=persistence_loss.tolist(),
                world_count=len(pred), uncovered=0, train_scale=scale.tolist())


def measure(branch, seed, protocol):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    train_rng, cal_rng, test_rng, intervention = streams
    sizes = protocol["splits"]
    width = {"B1": 4, "B3": 8, "B4": 2}[branch]
    train, cal, test = [draws(branch, rng, sizes[key], width)
                        for rng, key in zip(streams, ("train", "calibration", "test"))]
    net = DualCell(branch, train_rng, train)
    val_errors = []
    for event in EVENTS:
        x, h, m, t = cal
        est, _ = net.forward(x, h, m, event, t)
        y, _ = teacher(branch, x, h, m, event, t)
        val_errors.append(float(np.max(abs(est-y))))
    assert max(val_errors) < TOL
    x, h, m, t = test
    count = len(x)
    zeros = np.zeros(count)
    horizon = protocol["public_view"]["horizon"]
    path = ("advance", "prospective", "advance", "next", "current", "retroactive", "guard", "next")
    pred, ref, pm, rm = x, x, m, m
    errors, predictions, truths = [], [x], []
    for j in range(horizon):
        event = path[j % len(path)]
        dest = intervention.integers(width, size=count)
        pred, pm = net.forward(pred, h, pm, event, dest)
        ref, rm = teacher(branch, ref, h, rm, event, dest)
        errors.append(float(np.mean((pred-ref)**2)**.5))
        predictions.append(pred)
        truths.append(ref)
    assert max(errors) < TOL
    d1 = d.eval_d1_closure(errors)
    event = {"B1": "advance", "B3": "current", "B4": "guard"}[branch]
    d2 = dose_probe(net, event)
    d3, dims = d3_probe(net, branch, train[0], x, intervention)
    mask = np.arange(width) == t[:, None]
    baseline, _ = net.forward(x, h, m, event, t)
    perturbed = np.where(mask, -x, x) if branch == "B3" else x + .15*mask
    updated, _ = net.forward(perturbed, h, m, event, t)
    d4 = d.eval_d4_locality_spillover(updated-baseline, mask)

    # Same initial record and old checkpoint in both kinds of revision.
    old, mode0 = net.forward(x, x, zeros, "advance", t)
    keep, new_mode = net.forward(old, x, mode0, "prospective", t)
    continued, _ = net.forward(keep, x, new_mode, "next", t)
    restart_base, restart_mode = net.forward(x, x, zeros, "prospective", t)
    restarted_a, m1 = net.forward(restart_base, x, restart_mode, "advance", t)
    restarted, _ = net.forward(restarted_a, x, m1, "next", t)
    rewound, retro_mode = net.forward(old, x, mode0, "retroactive", t)
    base0, _ = teacher(branch, x, x, zeros, "advance", t)
    base1, _ = teacher(branch, x, x, np.ones(count), "advance", t)
    c_ref, _ = teacher(branch, base0, x, np.ones(count), "next", t)
    r_ref, _ = teacher(branch, base1, x, np.ones(count), "next", t)
    assert np.all(np.max(abs(c_ref-r_ref), axis=1) > 2*TOL)
    d5 = d.eval_d5_rule_revision(all_match(continued, c_ref), all_match(restarted, r_ref),
                                 np.max(abs(keep-old), axis=1)/2)
    # Put competing, opposite histories through both read operations.
    wrong = -x
    state1, saved_mode = net.forward(x, wrong, m, "current", t)
    state2, _ = net.forward(-x, wrong, m, "current", t)
    hist1, _ = net.forward(x, wrong, m, "recall", t)
    hist2, _ = net.forward(x, -wrong, m, "recall", t)
    state_preserved, _ = net.forward(x, -wrong, m, "current", t)
    history_preserved, _ = net.forward(-x, wrong, m, "recall", t)
    full, _ = net.forward(x, h, m, "current", t)
    truncated, _ = net.forward(x, np.zeros_like(h), m, "current", t)
    recall_full, _ = net.forward(x, h, m, "recall", t)
    recall_cut, _ = net.forward(x, np.zeros_like(h), m, "recall", t)
    identifiable = np.max(abs(2*x), axis=1) > 2*TOL
    assert identifiable.mean() >= .90
    follows_state = np.linalg.norm(state1-x, axis=1) < np.linalg.norm(state1-wrong, axis=1)
    d6 = d.eval_d6_history_conflict(all_match(full,x).mean() - all_match(truncated,x).mean(),
                                    follows_state[identifiable])
    fractions = {
        "state_swap": all_match(state1,x) & all_match(state2,-x) & all_match(history_preserved,wrong),
        "history_swap": all_match(hist1,wrong) & all_match(hist2,-wrong) & all_match(state_preserved,x),
        "retrospective": all_match(rewound,base1) & (retro_mode == 1),
        "prospective": all_match(keep,base0) & (new_mode == 1),
    }
    # Repeat the crossed source swaps through real transition and correction
    # heads as well as the direct query heads, retaining all coordinates.
    changed_x, changed_h = -x, -wrong
    advance_arms = ((x, wrong), (changed_x, wrong), (x, changed_h))
    transition_ok, correction_ok = [], []
    for state, evidence in advance_arms:
        advance_y, _ = teacher(branch, state, evidence, m, "advance", t)
        retro_y, _ = teacher(branch, state, evidence, m, "retroactive", t)
        advance_prediction, _ = net.forward(state, evidence, m, "advance", t)
        retro_prediction, _ = net.forward(state, evidence, m, "retroactive", t)
        transition_ok.append(all_match(advance_prediction, advance_y))
        correction_ok.append(all_match(retro_prediction, retro_y))
    fractions["crossed_transition"] = np.logical_and.reduce(transition_ok)
    fractions["crossed_correction"] = np.logical_and.reduce(correction_ok)
    paired = {key:float(np.mean(values[identifiable])) for key,values in fractions.items()}
    assert min(paired.values()) >= .95 and min(d5["continue_acc"],d5["restart_acc"]) >= .95
    # Exchange records with an independently replayed copy from the same world.
    sham, sham_mode = net.forward(x.copy(), wrong.copy(), m.copy(), "current", t.copy())
    assert np.array_equal(sham,state1) and np.array_equal(sham_mode,saved_mode)
    perm = intervention.permutation(count)
    wrong_acc = float(np.mean(all_match(recall_full, h[perm])))
    recall_acc = float(all_match(recall_full,h).mean())
    assert recall_acc - wrong_acc >= .5
    assert recall_acc - all_match(recall_cut,h).mean() >= .3
    train_x, train_h, train_mode, train_target = train
    train_targets = np.concatenate([teacher(branch, train_x, train_h, train_mode, event, train_target)[0]
                                    for event in EVENTS])
    stats = rollout_statistics(predictions, truths, train_targets, test_rng, protocol, categorical=branch=="B3")
    assert stats["nrmse"] < protocol["statistics"]["absolute_nrmse"]
    assert stats["persistence_minus_fitted_ci95"][0] > protocol["statistics"]["separation"]
    details = dict(paired_accuracy=paired, sham_max_change=float(np.max(abs(sham-state1))),
                   shuffled_target_acc=wrong_acc, recall_acc=recall_acc,
                   recall_truncated_acc=float(all_match(recall_cut,h).mean()),
                   prospective_drift_relative=float(np.mean(np.max(abs(keep-old),axis=1)/2)),
                   state_conflict_trials=int(identifiable.sum()), rollout_rmse=errors, effective_dims=dims,
                   dev_max_errors=val_errors, calibration_tolerance=TOL, events=list(EVENTS),
                   noisy_rollout=stats, learned_output_scalars=sum(head.size for head in net.head.values()),
                   shared_frozen_scalars=net.weight.size+net.bias.size,
                   positive_controls={"crossed_sources_min_accuracy":min(paired.values()),
                                      "required_accuracy":.95},
                   negative_controls={
                       "sham": {"expected":"bitwise unchanged prediction and mode",
                                "observed_max_change":float(np.max(abs(sham - state1)))},
                       "shuffled_targets": {"expected_min_accuracy_loss":.5,
                                            "observed_accuracy_loss":recall_acc - wrong_acc},
                       "history_removed_on_recall": {"expected_min_accuracy_loss":.3,
                           "observed_accuracy_loss":recall_acc-float(all_match(recall_cut,h).mean())}})
    if branch == "B4":
        details.update(guard_probes(net, DualCell(branch, train_rng, train, smooth=True)))
    slots = 1 if branch=="B1" else width
    # Multiply/adds for dense layers, plus width nonlinear activations; excludes feature assembly.
    cost = slots * (2*(net.weight.size + net.head["advance"].size) + len(net.bias))
    primitive_cost = {"B1": 2*width**2, "B3": 2, "B4": 3}[branch]
    eff = dict(neural_flops_proxy=cost, decoupled_flops_proxy=primitive_cost,
               neural_state_bytes=int(2*width*8 + 1), decoupled_state_bytes=int(
                   2*width*(1 if branch=="B3" else 8) + 1))
    result = dict(branch_id=branch, seed=seed, d1=d1,d2=d2,d3=d3,d4=d4,d5=d5,d6=d6,
                  efficiency=eff, measurements=details,
                  split_summary={key: {"worlds":len(a[0]), "sha256":digest(a)}
                                 for key,a in zip(("train","calibration","test"),(train,cal,test))})
    if branch=="B1":
        result["matched_d4_4"] = d4
    d.validate_metrics_schema(result)
    return result
