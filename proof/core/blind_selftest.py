"""Run the small P7 development controls with python proof/core/blind_selftest.py."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import json

import numpy as np

from blind_evaluator import (Witness, all_pair_intervals, check_prefix_stability, decide, fit_and_predict,
                             paired_gap, rng_streams, save_predictions, score_predictions,
                             split_worlds, training_scale)
from inverse_id_schema import protocol_hash, public_view, validate_id_metrics


CANDIDATE = """
import numpy as np

def fit_identifier(data):
    assert sorted(data) == ['mask', 'obs', 'ops', 'queries', 'targets', 'times']
    assert all(not x.flags.writeable for x in data.values())
    history = np.concatenate((data['obs'], data['ops']), axis=-1).reshape(-1, 2)
    return np.linalg.lstsq(history, data['targets'].ravel(), rcond=None)[0]

def predict_rollout(model, data):
    assert sorted(data) == ['mask', 'obs', 'ops', 'queries', 'times']
    assert all(not x.flags.writeable for x in data.values())
    prefix = data['obs'].shape[1]
    state = data['obs'][:, -1]
    answers = []
    for t in range(prefix, data['ops'].shape[1]):
        state = model[0]*state + model[1]*data['ops'][:, t]
        answers.append(state)
    return {'prediction': np.stack(answers, axis=1), 'structure': {'order': 1}}
"""


def require(condition, name):
    if not condition:
        raise AssertionError(name)


def rejects(operation, message, errors=(ValueError,)):
    try:
        operation()
    except errors as exc:
        require(message in str(exc), f"unexpected failure: {exc}")
        return
    raise AssertionError(f"expected rejection: {message}")


def view_fields(rng, worlds, length, prefix):
    x = rng.normal(size=(worlds, 1))
    actions = rng.choice([-1., 1.], size=(worlds, length, 1))
    reads, targets = [], []
    for t in range(length):
        reads.append(x)
        x = .7*x + actions[:, t]
        targets.append(x)
    observations = np.stack(reads, axis=1)
    future = np.stack(targets, axis=1)
    times = np.broadcast_to(np.arange(length)[None, :, None], actions.shape)
    view = {"obs": observations[:, :prefix], "ops": actions, "times": times,
            "mask": np.ones_like(actions), "queries": np.zeros_like(actions)}
    if prefix == length:
        view["targets"] = future
        return view, None
    # ops[P] is the first unseen transition, advancing the final visible state.
    aligned = np.concatenate((actions[:, :1], actions[:, :-1]), axis=1)
    view["ops"] = aligned
    return view, observations[:, prefix:]


def blind_calls(tmp):
    streams = rng_streams(42)
    train, _ = view_fields(streams["train"], 48, 8, 8)
    req, target = view_fields(streams["test"], 32, 10, 2)
    candidate = tmp / "ordinary.py"
    candidate.write_text(CANDIDATE, encoding="utf-8")
    truth = target.copy()
    seal = fit_and_predict(candidate, train, req)
    truth[:] = np.roll(target, 1, axis=0)
    second = fit_and_predict(candidate, train, req)
    require(seal.digest == second.digest and seal.values.tobytes() == second.values.tobytes(),
            "private target perturbation changed predictions")
    scale = training_scale(train["targets"], train["mask"])
    mask = req["mask"][:, 2:]
    correct = score_predictions(seal, target, mask, scale)
    permuted = score_predictions(second, truth, mask, scale)
    require(correct["nrmse"] < 1e-12 and permuted["nrmse"] > .5,
            "target permutation did not change externally recomputed scores")
    wrong = dict(req, ops=-req["ops"])
    mismatched = score_predictions(fit_and_predict(candidate, train, wrong), target, mask, scale)
    excess = paired_gap(correct["trajectory_mse"], mismatched["trajectory_mse"], np.arange(len(target)))
    require(excess[0] > .02, "wrong scheduled actions should be separated")
    save_predictions(tmp / "seal.npz", seal)
    with np.load(tmp / "seal.npz", allow_pickle=False) as saved:
        require(saved["sha256"].item() == seal.digest and np.array_equal(saved["prediction"], seal.values),
                "incorrect sealed artifact")
    rejects(lambda: save_predictions(tmp / "seal.npz", seal), "seal.npz", (FileExistsError,))
    rejects(lambda: score_predictions(replace(seal, digest="0"*64), target, mask, scale), "digest")
    rejects(lambda: public_view(dict(req, meta=["private"]), training=False), "expected exactly")
    rejects(lambda: public_view(dict(req, mask=np.full_like(req["mask"], 2)), training=False), "mask")
    rejects(lambda: seal.values.setflags(write=True), "WRITEABLE")
    for field in ("test_y", "meta"):
        candidate.write_text(CANDIDATE.replace("history = np.concat", f"data[{field!r}]\n    history = np.concat"),
                             encoding="utf-8")
        rejects(lambda: fit_and_predict(candidate, train, req), "KeyError: " + repr(field))
    private = tmp / "hidden_truth.txt"
    private.write_text("held in evaluator", encoding="utf-8")
    candidate.write_text(CANDIDATE.replace("history = np.concat",
                         f"open({str(private)!r}).read()\n    history = np.concat"), encoding="utf-8")
    rejects(lambda: fit_and_predict(candidate, train, req), "non-public file")
    candidate.write_text(CANDIDATE.replace("'order': 1}}", "'order': 1}, 'nrmse': 0}"), encoding="utf-8")
    rejects(lambda: fit_and_predict(candidate, train, req), "self-scored")
    return {"nrmse": correct["nrmse"], "permuted_nrmse": permuted["nrmse"],
            "wrong_actions_excess_ci": excess, "sealed_sha256": seal.digest}


def scoring_controls():
    from blind_evaluator import SealedPrediction, immutable_array
    from inverse_id_schema import array_hash
    estimate = immutable_array(np.zeros((3, 2, 1)))
    seal = SealedPrediction(estimate, {}, array_hash(estimate))
    y = np.array([[[2], [500]], [[0], [0]], [[15], [15]]])
    mask = np.array([[[1], [0]], [[1], [1]], [[0], [0]]])
    score = score_predictions(seal, y, mask, np.array([1.]))
    require(score["trajectory_mse"] == [4., 0., None] and abs(score["nrmse"]-2**.5) < 1e-12,
            "normalize within each trajectory before averaging")
    require(score["uncovered_trajectories"] == 1 and score["missing_fraction"] == .5,
            "coverage denominator")
    y = np.array([[[3., 1., 2.], [3., 1.001, 9.]]])
    require(np.array_equal(training_scale(y, np.ones_like(y), fixed_ranges={2: 1.}), [1., .01, 1.]),
            "constant, floor and categorical scale")
    ids = np.repeat(np.arange(12), 2)
    splits = split_worlds(ids, (6, 2, 4), 42)
    groups = [set(ids[rows]) for rows in splits.values()]
    require(all(not a & b for a,b in itertools.combinations(groups, 2)), "world crossed data split")
    a = np.zeros(len(ids))
    b = np.repeat(np.linspace(0, 4, 12), 2)
    clustered = paired_gap(a, b, ids)
    require(clustered == paired_gap(a[::2], b[::2], ids[::2]), "shell twins treated as independent")
    pairs = all_pair_intervals({str(k): {"trajectory_mse": b*k} for k in range(5)}, ids)
    require(len(pairs["adjusted"]) == 10 and all(pairs["adjusted"][key][0] <= ci[0] <= ci[1]
            <= pairs["adjusted"][key][1] for key, ci in pairs["ordinary"].items()), "multiplicity")
    streams = [[0, 1, 1, 2], [0, 1, 1, 9]]
    online = lambda s, cut: np.flatnonzero(np.diff(s[:cut]) != 0).tolist()
    require(check_prefix_stability(online, streams), "online detector")
    # This hindsight estimate shifts its first reported event if the final
    # observation is large, even when the first three observations are identical.
    hindsight = lambda s, cut: [i+int(s[-1] > 4) for i in online(s, cut)]
    rejects(lambda: check_prefix_stability(hindsight, streams), "future changed")


def decisions():
    # Exact finite truth table. An affine map has zero mixed second difference.
    table = {(i,j): i^j for i in (0,1) for j in (0,1)}
    contradiction = Witness("all_parameters_contradiction", "two-bit cube", "nonzero mixed difference",
                            lambda: table[1,1]-table[1,0]-table[0,1]+table[0,0] != 0)
    near, far = {"linear": 1., "lookup": 0.}, {("linear", "lookup"): (-1., -1.)}
    require(decide(near, far)["verdict"] == "inconclusive", "one failed fit excludes no family")
    positive = decide(near, far, exclusions={"linear": contradiction})
    require(positive["verdict"] == "identified" and positive["benchmark_winner"] == "lookup",
            "identified fixture prevents blanket abstention")
    # Readout [1,0] annihilates the hidden coordinate for all initial states and times.
    readout = np.diag([1., 0.])
    diag = [np.diag([.5, b]) for b in (-2., 3.)]
    require(all(np.array_equal(readout @ np.linalg.matrix_power(diag[0], k),
                               readout @ np.linalg.matrix_power(diag[1], k)) for k in range(10)),
            "hidden eigenvalue visibility test")
    witness = Witness("state_transform", "first-coordinate readout, no coupling",
                      "readout commutes with both transitions and projects onto the same scalar map",
                      lambda: all(np.array_equal(readout @ d, .5*readout) for d in diag))
    scores = {"diag_a": 0., "diag_b": 0., "other": 0.}
    ties = {p:(0.,0.) for p in itertools.combinations(sorted(scores), 2)}
    eq = {("diag_a", "diag_b"): witness}
    result = decide(scores, ties, equivalence=eq)
    require(result["verdict"] == "observationally_equivalent" and result["unresolved"] == ["other"]
            and result["benchmark_winner"] is None, "unwitnessed third family belongs outside block")
    require(decide(scores, ties)["verdict"] == "inconclusive", "tie proves no equivalence")
    require(decide(scores, {**ties, ("diag_a", "diag_b"): (-.011,.011)}, equivalence=eq)["verdict"]
            == "inconclusive", "equivalence requires precise intervals")
    require(decide({k:.1 for k in scores}, ties, equivalence=eq)["verdict"] == "inconclusive",
            "tied poor fits prove no causal structure or out-of-family verdict")
    rejects(lambda: decide(near, far, exclusions={"linear": replace(contradiction, check=lambda: False)}),
            "failed")
    rejects(lambda: decide(near, far, positive_controls_passed=False), "positive interface")
    # Outside both affine and identity maps on {-1,0,1}.
    sq = lambda x: x*x
    curve = Witness("all_parameters_contradiction", "three-point probe", "nonzero second difference",
                    lambda: sq(-1) - 2*sq(0) + sq(1) != 0)
    ident = replace(curve, statement="identity contradicted at -1", check=lambda: sq(-1) != -1)
    require(decide({"affine":1., "identity":1.}, {("affine", "identity"):(0.,0.)},
                   exclusions={"affine":curve, "identity":ident})["verdict"] == "out_of_family",
            "complete family-exclusion certificates")
    localized = Witness("localized_intervention", "two labeled public intervals",
                        "first interval has no factorial interaction, second has one",
                        lambda: (2-1-1+0) == 0 and contradiction.check())
    require(decide(near, far, mixed=({"early":"linear", "late":"lookup"}, localized))["verdict"]
            == "mixed", "repeatable localized mixture")
    families = {"linear":0., "lookup":0., "companion":0.}
    gap = {p:(0., 0.) for p in itertools.combinations(sorted(families), 2)}
    mixture = decide(families, gap, mixed=({"early":["linear", "companion"], "late":"lookup"}, localized))
    require(mixture["segments"]["positions"] == {"early":["companion","linear"], "late":["lookup"]},
            "mixed segments retain equivalent representations")
    return {"identified": positive["compatible"], "observationally_equivalent":
            result["equivalence_blocks"][0]["members"], "unresolved": result["unresolved"]}


def schema_fixture():
    record = dict(schema_version="2.0.0", run_id="selftest", seed=42, split_summary={"test":32},
                  protocol_hash=protocol_hash(), branch_id="B1", prediction_ref="seal.npz",
                  in_family_rollout_nrmse=0., identified_structure={"seen_rank":1},
                  parameter_identifiable=False, parameter_recovery_err=None,
                  parameter_uncertainty_reason="hidden eigenvalue", efficiency_gain=0.,
                  efficiency=dict(baseline_ops=1, model_ops=1, baseline_bytes=8, model_bytes=8),
                  negative_controls={group:[dict(expected=False, measured=False, passed=True)]
                                     for group in ("mismatch", "nonidentifiability", "protocol_failure")})
    validate_id_metrics(record)
    rejects(lambda: validate_id_metrics(dict(record, parameter_recovery_err=0)), "null error")
    rejects(lambda: validate_id_metrics(dict(record, efficiency_gain=float("nan"))), "JSON")
    rejects(lambda: validate_id_metrics(dict(record, negative_controls={})), "three negative")


def main():
    with TemporaryDirectory(prefix="resymbol-p7-fixture-") as directory:
        observed = blind_calls(Path(directory))
    scoring_controls()
    schema_fixture()
    print(json.dumps({"ok": True, "blind_controls": observed, "decisions": decisions()}, indent=2))


if __name__ == "__main__":
    main()
