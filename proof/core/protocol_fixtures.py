"""P7 development controls and reusable public-intervention certificates.

Reset vectors are exact actuator commands. Only the measured response has bounded
sensor error. Every row of a Probe is one transition, not a separate test world.
"""

from dataclasses import dataclass
import inspect
import itertools
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from blind_evaluator import Witness, decide, fit_and_predict, paired_gap, rng_streams, score_predictions, training_scale
from inverse_id_schema import protocol_hash


CORE = Path(__file__).resolve().parent
AFFINE_ON_PROBE = ("B1", "B2", "B4", "B5")


@dataclass(frozen=True)
class Probe:
    older: np.ndarray
    current: np.ndarray
    action: np.ndarray
    response: np.ndarray

    def __post_init__(self):
        rows = len(self.current)
        if (self.current.ndim != 2 or rows == 0 or self.current.shape != self.response.shape
                or self.older.shape != self.current.shape or self.action.shape != (rows,)
                or not all(np.isfinite(v).all() for v in (self.older, self.current, self.action, self.response))):
            raise ValueError("invalid public probe arrays")

    def take(self, index):
        return Probe(*(v[index] for v in (self.older, self.current, self.action, self.response)))


def matched_contrasts(probe, *, varied=(1, 2)):
    """Find complete rectangles (two varied axes) or equally spaced triples (one).

    Holding all remaining coordinates, all lag inputs and the action fixed makes
    the registered B1/B2/B5 affine. Fixing guard coordinate zero also makes B4
    affine. Duplicate observations at a setting retain the same absolute bound.
    """
    if len(varied) not in (1, 2) or len(set(varied)) != len(varied) or min(varied) < 1:
        raise ValueError("one or two distinct nonguard coordinates required")
    if max(varied) >= probe.current.shape[1]:
        return []
    fixed = [i for i in range(probe.current.shape[1]) if i not in varied]
    groups = {}
    for past, x, a, y in zip(probe.older, probe.current, probe.action, probe.response, strict=True):
        key = (tuple(past), tuple(x[fixed]), a)
        groups.setdefault(key, {}).setdefault(tuple(x[list(varied)]), []).append(y)
    values = []
    for cells in groups.values():
        mean = {p: np.mean(v, axis=0) for p, v in cells.items()}
        axes = [sorted({p[j] for p in mean}) for j in range(len(varied))]
        if len(varied) == 1:
            for lo, mid, hi in itertools.combinations(axes[0], 3):
                if mid-lo == hi-mid:
                    values.append(mean[(lo,)] - 2*mean[(mid,)] + mean[(hi,)])
        else:
            for (lo, hi), (bot, top) in itertools.product(*(itertools.combinations(axis, 2) for axis in axes)):
                keys = [(lo, bot), (lo, top), (hi, bot), (hi, top)]
                if all(key in mean for key in keys):
                    values.append(mean[keys[0]]-mean[keys[1]]-mean[keys[2]]+mean[keys[3]])
    return values


def summarize_probes(probe, sensor_bound):
    """Compute physical contradictions over the registered parameter domains."""
    if not np.isfinite(sensor_bound) or sensor_bound < 0:
        raise ValueError("sensor bound must be finite and nonnegative")
    rectangles = matched_contrasts(probe)
    triples = matched_contrasts(probe, varied=(1,))
    largest = lambda rows: max((float(np.max(np.abs(v))) for v in rows), default=0.)
    rect, second = largest(rectangles), largest(triples)
    # A copied coordinate must agree with its exact reset to within sensor_bound.
    changed = int(np.max(np.sum(np.abs(probe.response-probe.current) > sensor_bound, axis=1)))
    return {"rectangles": len(rectangles), "triples": len(triples), "max_mixed_difference": rect,
            "max_second_difference": second, "contrast_noise_bound": 4*sensor_bound,
            "affine_contradiction": max(rect, second) > 4*sensor_bound,
            "max_definite_writes": changed, "sparse_contradiction": changed > 2}


def exclusion_witnesses(probe, sensor_bound):
    """Only construct witnesses from complete, matched, measured intervention arms."""
    obs = summarize_probes(probe, sensor_bound)
    found = {}
    if obs["affine_contradiction"]:
        witness = Witness("all_parameters_contradiction", "matched fixed guard coordinate, lag and action",
                          "An affine restriction has zero rectangular or second difference. "
                          "Measured absolute contrast exceeds four sensor halfwidths.",
                          lambda: summarize_probes(probe, sensor_bound)["affine_contradiction"])
        found.update(dict.fromkeys(AFFINE_ON_PROBE, witness))
    if obs["sparse_contradiction"]:
        found["B3"] = Witness("all_parameters_contradiction", "one transition from a known reset",
                              "At least three distinct coordinates changed beyond the sensor bound.",
                              lambda: summarize_probes(probe, sensor_bound)["sparse_contradiction"])
    return found


def companion_witness(coefficients, matrix, projection, initialization):
    """Exact linear realization identity on every pair of initial scalar values.

    Both systems measure their output with the same additive sensor noise law.
    initial coordinate order is (newest, previous). The matrices are realizations
    to compare, not a choice of source or a statistical parameter estimate.
    """
    a, b = np.asarray(coefficients)
    canonical = np.array([[a, b], [1., 0.]])
    def check():
        transform = np.asarray(initialization)
        return (transform.shape == (2, 2) and np.linalg.matrix_rank(transform) == 2
                and np.array_equal(np.asarray(matrix) @ transform, transform @ canonical)
                and np.array_equal(np.asarray(projection) @ transform, [1., 0.]))
    return Witness("state_transform", "all scalar initial pairs, no forcing, common additive sensor law",
                   "The initialization intertwines transitions and preserves the scalar output; "
                   "induction couples every noiseless step and then every common-noise observation.", check)


def history_collision(current, actions, responses, sensor_bound):
    """Set of next responses and minimax absolute error bound at one public request."""
    if (not np.isfinite(sensor_bound) or sensor_bound < 0 or len(current) == 0
            or not (len(current) == len(actions) == len(responses))):
        raise ValueError("invalid collision probe")
    groups = {}
    for x, u, y in zip(current, actions, responses, strict=True):
        groups.setdefault((tuple(np.ravel(x)), tuple(np.ravel(u))), []).append(np.ravel(y))
    diameter = max(float(np.max(np.ptp(np.asarray(ys), axis=0))) for ys in groups.values())
    return {"public_request_groups": len(groups), "response_diameter": diameter,
            "worst_absolute_error_lower_bound": max(0., diameter/2-sensor_bound)}


def dense_affine_check(probe, sensor_bound, *, through_origin=False):
    """Exhibit a feasible affine map on basis and independently chosen inputs."""
    d = probe.current.shape[1]
    if len(np.unique(probe.action)) != 1 or len(np.unique(probe.older, axis=0)) != 1:
        return False
    basis = np.column_stack([probe.current, np.ones(len(probe.current))])
    if len(basis) <= d+1 or np.linalg.matrix_rank(basis[:d+1]) != d+1:
        return False
    design = probe.current if through_origin else basis
    if through_origin and np.any(np.abs(probe.response[np.all(probe.current == 0, axis=1)]) > sensor_bound):
        return False
    coef = np.linalg.lstsq(design, probe.response, rcond=None)[0]
    eps = 1e-10  # floating-point feasibility check in unit-scale coordinates
    residuals = np.max(np.abs(design @ coef-probe.response), axis=0)
    if np.all(residuals <= sensor_bound+eps):
        return True
    from scipy.optimize import linprog
    for j in np.flatnonzero(residuals > sensor_bound+eps):
        y = probe.response[:, j]
        solution = linprog(np.zeros(design.shape[1]), A_ub=np.vstack([design, -design]),
                           b_ub=np.r_[y+sensor_bound, sensor_bound-y], bounds=(None, None),
                           method="highs", options={"primal_feasibility_tolerance": eps})
        if not solution.success or np.any(np.abs(design @ solution.x-y) > sensor_bound+eps):
            return False
    return True


def binary_table_check(probe, bound):
    """Full three-bit cube, one fixed intervention context, two-level writes.

    The assignment is feasible at all eight registered points. Repeated cells
    must have a common code; support and table are computed from responses.
    """
    x, y = probe.current, probe.response
    if (x.shape[1] < 3 or len(np.unique(probe.older, axis=0)) != 1
            or len(np.unique(probe.action)) != 1 or len(np.unique(x[:, 3:], axis=0)) != 1
            or {tuple(row) for row in x[:, :3]} != set(itertools.product((0, 1), repeat=3))):
        return False
    writes = np.any(np.abs(x-y) > bound, axis=0)
    if writes.sum() > 2:
        return False
    for bits in np.unique(x[:, :3], axis=0):
        cell = y[np.all(x[:, :3] == bits, axis=1)][:, writes]
        if not np.all(np.any(np.all(np.abs(cell[:, :, None]-[0., 1.]) <= bound, axis=0), axis=1)):
            return False
    return True


def mixed_witness(segments, bound):
    """Localize disjoint incompatibilities, preserving dense-affine representational overlap."""
    nonlinear = [i for i, p in segments.items() if summarize_probes(p, bound)["affine_contradiction"]
                 and binary_table_check(p, bound)]
    dense = [i for i, p in segments.items() if summarize_probes(p, bound)["sparse_contradiction"]
             and dense_affine_check(p, bound)]
    if len(nonlinear) != 1 or len(dense) != 1 or nonlinear == dense:
        return None
    early, late = nonlinear[0], dense[0]
    affine_members = ["B1", "B4", "B5"]
    if dense_affine_check(segments[late], bound, through_origin=True):
        affine_members.insert(1, "B2")
    return ({early: ["B3"], late: affine_members},
            Witness("localized_intervention", "two separately reset, labelled intervention windows",
                    "One window excludes every affine restriction. The other excludes sparse rewriting "
                    "and agrees with a dense affine interpolant; B1 is one compatible realization.",
                    lambda: (set(exclusion_witnesses(segments[early], bound)) == set(AFFINE_ON_PROBE)
                             and binary_table_check(segments[early], bound)
                             and "B3" in exclusion_witnesses(segments[late], bound)
                             and dense_affine_check(segments[late], bound))))


def binary_probe(past, bound, rng):
    d = len(past)
    x = np.zeros((8, d))
    x[:, :3] = list(itertools.product((0, 1), repeat=3))
    y = x.copy()
    y[:, 3] = np.sum(x[:, :3], axis=1) % 2
    return Probe(np.tile(past, (len(x), 1)), x, np.zeros(len(x)), y+rng.uniform(-bound, bound, y.shape))


def square_probe(past, bound, rng):
    x = np.zeros((3, len(past)))
    x[:, 1] = [-1, 0, 1]
    y = np.broadcast_to(x[:, 1:2]**2, x.shape)
    return Probe(np.tile(past, (3, 1)), x, np.zeros(3), y+rng.uniform(-bound, bound, y.shape))


def dense_probe(past, bound, rng):
    d = len(past)
    x = np.vstack([np.zeros(d), np.eye(d), rng.uniform(-1, 1, (3, d))])
    y = x @ (np.eye(d)*.4+np.full((d, d), .2)) + .3
    return Probe(np.tile(past, (len(x), 1)), x, np.zeros(len(x)), y+rng.uniform(-bound, bound, y.shape))


# Only these small numerical functions are staged in the isolated candidate
# worker. It receives neither the generators below nor the structural certifier.
def dev_fit(train_data):
    x = train_data["obs"]
    action = train_data["ops"][:, 1:, 0]
    design = np.concatenate([x[:, 1:], x[:, :-1]], axis=-1)
    y = train_data["targets"][:, 1:]
    return {int(a): np.linalg.lstsq(design[action == a], y[action == a], rcond=None)[0]
            for a in np.unique(action)}


def dev_lag_predict(model, request):
    old, x = request["obs"][:, -2], request["obs"][:, -1]
    steps = []
    for actions in request["ops"][:, request["obs"].shape[1]:, 0].T:
        new = np.array([np.r_[state, past] @ model[int(a)]
                        for state, past, a in zip(x, old, actions)])
        steps.append(new)
        old, x = x, new
    return np.stack(steps, axis=1)


def dev_companion_predict(model, request):
    d = request["obs"].shape[-1]
    identity_lag = np.concatenate([np.eye(d), np.zeros((d, d))], axis=1)
    transitions = {a: np.vstack([coefficient.T, identity_lag]) for a, coefficient in model.items()}
    states = np.concatenate([request["obs"][:, -1], request["obs"][:, -2]], axis=-1)
    steps = []
    for actions in request["ops"][:, request["obs"].shape[1]:, 0].T:
        states = np.stack([transitions[int(a)] @ v for a, v in zip(actions, states)])
        steps.append(states[:, :d])
    return np.stack(steps, axis=1)


def dev_table_fit(train_data):
    codes = np.rint(train_data["obs"][:, :, :3]).astype(int) @ np.array([4, 2, 1])
    targets = train_data["targets"][:, :, 3]
    return {int(code): float(np.mean(targets[codes == code])) for code in np.unique(codes)}


def dev_table_predict(model, request):
    x = request["obs"][:, -1].copy()
    out = []
    for _ in range(request["ops"].shape[1]-request["obs"].shape[1]):
        codes = np.rint(x[:, :3]).astype(int) @ np.array([4, 2, 1])
        x[:, 3] = [model[int(code)] for code in codes]
        out.append(x.copy())
    return np.stack(out, axis=1)


def stage_candidate(folder, fit, predict):
    path = Path(folder) / (predict.__name__ + ".py")
    source = "import numpy as np\n\n" + inspect.getsource(fit) + "\n" + inspect.getsource(predict)
    path.write_text(source + "\nfit_identifier = " + fit.__name__ + "\npredict_rollout = " + predict.__name__,
                    encoding="utf-8")
    return path


def wire(obs, acts, targets=None):
    n, t = acts.shape
    data = {"obs": obs, "ops": acts[:, :, None], "times": np.tile(np.arange(t)[None, :, None], (n, 1, 1)),
            "mask": np.ones((n, t, 1), dtype=bool), "queries": np.zeros((n, t, 1))}
    if targets is not None:
        data["targets"] = targets
    return data


def scalar_twins(pair, t):
    n = len(pair)
    direct = np.empty((n, t))
    direct[:, :2] = pair
    for j in range(2, t):
        direct[:, j] = .8*direct[:, j-1] - .15*direct[:, j-2]
    transition = np.array([[.8, -.15], [1., 0.]])
    states = pair[:, ::-1].copy()
    projected = [pair[:, 0], states[:, 0]]
    for _ in range(2, t):
        states = states @ transition.T
        projected.append(states[:, 0])
    return direct[:, :, None], np.stack(projected, axis=1)[:, :, None]


def affine_trace(initial, actions):
    transforms = np.array([[[.8, .65], [0., .75]], [[.85, 0.], [-.7, .8]]])
    x, out = initial, [initial]
    for a in actions.T:
        x = np.einsum("wij,wj->wi", transforms[a], x)
        out.append(x)
    return np.stack(out, axis=1)


def roll_statistics(sealed, y, scale):
    return score_predictions(sealed, y, np.ones(y.shape, dtype=bool), scale)


def interval_record(first, second, ids, settings):
    opts = dict(seed=settings["bootstrap_seed"], resamples=settings["bootstrap_replicates"])
    conf = settings["confidence"]
    return {key: list(paired_gap(first["trajectory_mse"], second["trajectory_mse"], ids,
                                confidence=level, **opts))
            for key, level in (("ordinary", conf), ("adjusted_10_pairs", 1-(1-conf)/10))}


def twin_development(train_rng, dev_rng, files, n_train, n, h, bound, settings):
    size = h+2
    source, _ = scalar_twins(train_rng.normal(size=(n_train, 2)), size+1)
    measured = source + train_rng.uniform(-bound, bound, source.shape)
    train = wire(measured[:, :-1], np.zeros((n_train, size)), measured[:, 1:])
    scale = training_scale(train["targets"], train["mask"])
    direct, lifted = scalar_twins(dev_rng.normal(size=(n, 2)), size)
    noise = dev_rng.uniform(-bound, bound, direct.shape)
    direct, lifted = direct+noise, lifted+noise
    request = wire(direct[:, :2], np.zeros((n, size)))
    sealed = [fit_and_predict(file, train, request) for file in files]
    # Swapping the two source-labelled copies changes no request or predictions.
    left, right = [roll_statistics(s, direct[:, 2:], scale) for s in sealed]
    alternate = roll_statistics(sealed[0], lifted[:, 2:], scale)
    interval = interval_record(left, right, np.arange(n), settings)
    witness = companion_witness([.8, -.15], [[.8, -.15], [1., 0.]], [1., 0.], np.eye(2))
    structural = witness.verify({"state_transform"})
    decision = decide({"B1": right["nrmse"], "B5": left["nrmse"]},
                      {("B1", "B5"): tuple(-v for v in reversed(interval["adjusted_10_pairs"]))},
                      absolute_limit=settings["absolute_nrmse"], delta=settings["separation"],
                      epsilon=settings["equivalence"], equivalence={("B1", "B5"): witness})
    eligible = [bool(np.sqrt(a) < settings["absolute_nrmse"] and np.sqrt(b) < settings["absolute_nrmse"]
                     and abs(np.sqrt(a)-np.sqrt(b)) <= settings["equivalence"])
                for a, b in zip(left["trajectory_mse"], right["trajectory_mse"], strict=True)]
    bad = companion_witness([.8, -.15], [[.8, -.14], [1., 0.]], [1., 0.], np.eye(2))
    if (bad.check() or np.max(np.abs(direct-lifted)) > 1e-12
            or max(left["nrmse"], right["nrmse"]) >= settings["absolute_nrmse"]
            or max(abs(t) for t in interval["adjusted_10_pairs"]) > settings["equivalence"]
            or abs(left["nrmse"]-alternate["nrmse"]) > 1e-12
            or decision["verdict"] != "observationally_equivalent"
            or decision["equivalence_blocks"][0]["members"] != ["B1", "B5"]):
        raise AssertionError("failed twin control")
    return {"shared_noise_max_response_gap": float(np.max(np.abs(direct-lifted))),
            "nrmse_lag": left["nrmse"], "nrmse_companion": right["nrmse"], "gap": interval,
            "identity": structural, "source_swap_nrmse": alternate["nrmse"],
            "decision": decision, "both_members_precise_by_world": coverage_record(eligible),
            "perturbed_coefficient_rejected": True}


def wrong_control_development(train_rng, dev_rng, file, n_train, n, h, bound, settings):
    size = h+2
    train_ops = train_rng.integers(2, size=(n_train, size))
    series = affine_trace(train_rng.normal(size=(n_train, 2)), train_ops)
    series += train_rng.uniform(-bound, bound, series.shape)
    train = wire(series[:, :-1], train_ops, series[:, 1:])
    scale = training_scale(train["targets"], train["mask"])
    # Every schedule uses both actions, independently randomized per world.
    ops = np.stack([dev_rng.permutation(np.arange(h+1) % 2) for _ in range(n)])
    trace = affine_trace(dev_rng.normal(size=(n, 2)), ops)
    trace += dev_rng.uniform(-bound, bound, trace.shape)
    scheduled = np.column_stack([np.zeros(n, dtype=int), ops])
    wrong = scheduled.copy()
    wrong[:, 2:] = 1-wrong[:, 2:]
    results = [roll_statistics(fit_and_predict(file, train, wire(trace[:, :2], u)), trace[:, 2:], scale)
               for u in (scheduled, wrong)]
    interval = interval_record(*results, np.arange(n), settings)
    if results[0]["nrmse"] >= settings["absolute_nrmse"] or interval["adjusted_10_pairs"][0] <= settings["separation"]:
        raise AssertionError("failed mismatched-action control")
    return {"correct_nrmse": results[0]["nrmse"], "mismatched_nrmse": results[1]["nrmse"],
            "paired_gap": interval}


def parity_development(train_rng, dev_rng, file, n_train, probes, h, bound, settings):
    size, d = h+2, probes[0].current.shape[1]
    x = np.zeros((n_train, size+1, d))
    x[:, :, :3] = train_rng.integers(2, size=(n_train, 1, 3))
    x[:, 1:, 3] = np.sum(x[:, :1, :3], axis=2) % 2
    x += train_rng.uniform(-bound, bound, x.shape)
    train = wire(x[:, :-1], np.zeros((n_train, size)), x[:, 1:])
    prefix = np.concatenate([np.stack([p.older, p.current], axis=1) for p in probes])
    request = wire(prefix, np.zeros((len(prefix), size)))
    targets = np.repeat(prefix[:, -1:, :], h, axis=1)
    targets[:, :, 3] = np.sum(targets[:, :, :3], axis=2) % 2
    targets += dev_rng.uniform(-bound, bound, targets.shape)
    # The measured one-step intervention response is the same response scored.
    targets[:, 0] = np.concatenate([p.response for p in probes])
    sealed = fit_and_predict(file, train, request)
    score = roll_statistics(sealed, targets, np.ones(d))  # frozen binary-coordinate range
    ids = np.repeat(np.arange(len(probes)), 8)
    bounds = []
    for p in probes:
        contrasts = matched_contrasts(p)
        if len(contrasts) != 2:
            raise AssertionError("parity calibration needs both fixed-guard slices")
        # On a rectangle each output residual vector e has |I| <= 2 ||e||₂.
        # Count only the first of H steps, both disjoint four-cell slices, and
        # divide by 8 trajectories × H steps × D public coordinates.
        sse = sum(np.sum(np.maximum(np.abs(i)-4*bound, 0.)**2)/4 for i in contrasts)
        bounds.append(float(sse/(8*h*d)))
    positive = np.asarray(score["trajectory_mse"]).reshape(len(probes), 8).mean(axis=1)
    intervals = interval_record({"trajectory_mse": positive}, {"trajectory_mse": bounds},
                                np.unique(ids), settings)
    if score["nrmse"] >= settings["absolute_nrmse"] or intervals["adjusted_10_pairs"][0] <= settings["separation"]:
        raise AssertionError("parity family lower bound failed to separate")
    return {"b3_nrmse": score["nrmse"], "n_worlds": len(probes), "arms_per_world": 8,
            "horizon": h, "coordinates": d, "family_nrmse_lower_bound": float(np.sqrt(np.mean(bounds))),
            "family_lower_bound_minus_b3": intervals}


def coverage_record(hits):
    """Point rate and 95% Wilson interval across independently drawn worlds."""
    n, count = len(hits), int(np.sum(hits))
    p, z = count/n, 1.959963984540054
    denom = 1+z*z/n
    center = (p+z*z/(2*n))/denom
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return {"count": count, "worlds": n, "rate": p,
            "wilson95": [max(0., center-radius), min(1., center+radius)]}


def develop_geometry(probes, dev_rng, bound):
    outcomes = {name: [] for name in ("separable", "hidden_prefix_collision", "visible_lag_resolves",
                "rare_trigger_missing", "smooth_guard_ambiguous", "mixed_localized", "outside_excluded")}
    contrasts, writes = [], []
    slope, gap = 40., .5
    coarse_fine = [float(1/(1+np.exp(slope*gap/(2**k)))) for k in range(4)]
    for p in probes:
        past = p.older[0]
        measured = summarize_probes(p, bound)
        contrasts.append(measured["max_mixed_difference"])
        outcomes["separable"].append(set(exclusion_witnesses(p, bound)) == set(AFFINE_ON_PROBE)
                                     and binary_table_check(p, bound))
        dense = dense_probe(past, bound, dev_rng)
        mixed = mixed_witness({0: p, 4: dense}, bound)
        outcomes["mixed_localized"].append(mixed is not None and mixed[1].check()
                                           and mixed[0] == {0: ["B3"], 4: ["B1", "B4", "B5"]})
        outside = square_probe(past, bound, dev_rng)
        writes.append(summarize_probes(outside, bound)["max_definite_writes"])
        outcomes["outside_excluded"].append(set(exclusion_witnesses(outside, bound)) == {*AFFINE_ON_PROBE, "B3"})
        # Same current observation + future control, two prior signs. Revealing
        # the previous obs separates the requests. Uniform minimax bound is 1.
        current = dev_rng.normal()
        signs = np.array([[-1.], [1.]])
        actions = np.zeros(2)
        narrow = np.full((2, 1), current)
        rich = np.column_stack([signs, narrow])
        outcomes["hidden_prefix_collision"].append(history_collision(narrow, actions, signs, 0.)[
            "worst_absolute_error_lower_bound"] >= 1)
        outcomes["visible_lag_resolves"].append(history_collision(rich, actions, signs, 0.)[
            "worst_absolute_error_lower_bound"] == 0)
        # Explicit two truth tables on all bit assignments; compare only the
        # cells exposed in the initial design and reveal the held-out trigger.
        bits = np.array(list(itertools.product((0, 1), repeat=2)))
        copy = bits[:, 1]
        flip = np.bitwise_xor(bits[:, 0], bits[:, 1])
        observed = bits[:, 0] == 0
        outcomes["rare_trigger_missing"].append(np.array_equal(copy[observed], flip[observed])
                                                 and np.all(copy[~observed] != flip[~observed]))
        # Independent sensor error intervals ±bound around the two ideal
        # responses overlap iff their midpoint is feasible for both.
        offset = dev_rng.uniform(-1, 1)
        offsets = np.array([-1., 1.])*gap
        inputs = offset+offsets
        hard = (inputs >= offset).astype(float)
        soft = 1/(1+np.exp(-slope*(inputs-offset)))
        midpoint = (hard+soft)/2
        outcomes["smooth_guard_ambiguous"].append(np.max(np.abs(midpoint-hard)) <= bound
                                                  and np.max(np.abs(midpoint-soft)) <= bound
                                                  and coarse_fine[-1] > 2*bound)
    # Mutations remove the supporting intervention, never change a source ID.
    p = probes[0]
    three = p.take([0, 1, 2])
    if summarize_probes(three, bound)["affine_contradiction"] or binary_table_check(three, bound):
        raise AssertionError("missing rectangle/cube still excluded an affine family")
    altered = p.older.copy()
    altered[:, 0] += np.arange(len(altered))
    mispaired = Probe(altered, p.current, p.action, p.response)
    if exclusion_witnesses(mispaired, bound):
        raise AssertionError("unmatched histories still excluded an affine family")
    swapped_action = Probe(p.older, p.current, np.arange(len(p.action)), p.response)
    if exclusion_witnesses(swapped_action, bound):
        raise AssertionError("unmatched actions still excluded an affine family")
    dense = dense_probe(p.older[0], bound, dev_rng)
    linear = Probe(dense.older, dense.current, dense.action, dense.response-.3)
    linear_pair = mixed_witness({0: p, 4: linear}, bound)
    if not linear_pair or set(linear_pair[0][4]) != set(AFFINE_ON_PROBE):
        raise AssertionError("dense linear positive control should preserve B2")
    unsupported = Probe(dense.older, dense.current, dense.action, dense.current.copy())
    if mixed_witness({0: p, 4: unsupported}, bound) or mixed_witness({0: p}, bound):
        raise AssertionError("missing dense segment still passed")
    outside = square_probe(p.older[0], bound, dev_rng)
    copied = Probe(outside.older, outside.current, outside.action, outside.current.copy())
    if exclusion_witnesses(copied, bound):
        raise AssertionError("copied affine responses falsely excluded a family")
    return {"coverage": {k: coverage_record(v) for k, v in outcomes.items()},
            "min_world_parity_contrast": min(contrasts), "min_world_outside_writes": min(writes),
            "mixed_segments": mixed[0], "dense_linear_positive_control": linear_pair[0],
            "smooth_gap_sequence": [gap/2**k for k in range(4)], "smooth_ideal_discrepancy": coarse_fine,
            "mutations_rejected": ["missing arm", "unmatched lags", "unmatched actions",
                                   "absent segment", "identity substituted for dense segment",
                                   "identity substituted for square response"]}


def development():
    protocol = json.loads((CORE/"blind_protocol.json").read_text(encoding="utf-8"))
    settings, limits = protocol["statistics"], protocol["acceptance"]
    n_train, n = protocol["splits"]["train"], protocol["splits"]["calibration"]
    h = protocol["public_view"]["horizon"]
    bound = protocol["noise"]["low_uniform_halfwidth"]
    results = {}
    with TemporaryDirectory() as staging:
        lag, companion, table = [stage_candidate(staging, fit, pred) for fit, pred in
                                  ((dev_fit, dev_lag_predict), (dev_fit, dev_companion_predict),
                                   (dev_table_fit, dev_table_predict))]
        for seed in protocol["seeds"]:
            # Only children of the calibration stream enter this development run.
            stream = rng_streams(seed)["calibration"]
            generators = [np.random.default_rng(s) for s in
                          np.random.SeedSequence(stream.integers(2**32)).spawn(6)]
            t_train, t_dev, a_train, a_dev, p_train, p_dev = generators
            twins = twin_development(t_train, t_dev, (lag, companion), n_train, n, h, bound, settings)
            if twins["both_members_precise_by_world"]["rate"] < limits["min_equivalent_member_coverage"]:
                raise AssertionError("insufficient twin precision coverage")
            wrong = wrong_control_development(a_train, a_dev, lag, n_train, n, h, bound, settings)
            probes = [binary_probe(p_dev.normal(size=8), bound, p_dev) for _ in range(n)]
            parity = parity_development(p_train, p_dev, table, n_train, probes, h, bound, settings)
            geom = develop_geometry(probes, p_dev, bound)
            for name, rate in geom["coverage"].items():
                minimum = (limits["min_positive_identification_rate"] if name == "separable" else
                           limits["min_true_history_collision_recall"] if name == "hidden_prefix_collision" else
                           limits["min_inconclusive_rate_insufficient"])
                if rate["rate"] < minimum:
                    raise AssertionError(f"failed development control {name}: {rate}")
            results[str(seed)] = {"parity": parity, "twins": twins, "wrong_controls": wrong, **geom}
    return {"schema_version": protocol["schema_version"], "protocol_hash": protocol_hash(),
            "run_id": os.environ.get("RESYMBOL_RUN_ID", "standalone-development"),
            "split": "calibration only; disjoint draws for development fitting and probes",
            "unit": "one independent world, keeping all factorial arms together",
            "rate_acceptance": "frozen point rates; Wilson intervals report sampling uncertainty",
            "sensor_bound": bound, "settings": settings, "acceptance": limits, "seeds": results}


if __name__ == "__main__":
    report = development()
    output = Path(os.environ.get("RESYMBOL_PROTOCOL_DEV_OUTPUT", CORE.parent/"calibration_v2"/"protocol_dev.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for seed, row in report["seeds"].items():
        print(seed, "parity lower excess", row["parity"]["family_lower_bound_minus_b3"]["adjusted_10_pairs"],
              "twin gap", row["twins"]["gap"]["adjusted_10_pairs"],
              "wrong control excess", row["wrong_controls"]["paired_gap"]["adjusted_10_pairs"])
