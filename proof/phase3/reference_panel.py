"""Run the unchanged Phase II public diagnostics on a shared visible subsystem."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
import diagnostics as d
from benchmark_views import supervised_view, rollout_view
from blind_evaluator import fit_and_predict, score_predictions, training_scale, all_pair_intervals, decide


def traces(rng, n, horizon):
    start = rng.normal(size=(n, 8))
    ops = rng.integers(2, size=(n, horizon))
    x = start.copy()
    out = [x.copy()]
    for u in ops.T:
        x[:, 0] += np.where(u, .25, -.25)
        out.append(x.copy())
    return np.stack(out, axis=1), ops


def build(seed):
    rng = np.random.default_rng(seed)
    x, u = traces(rng, 256, 9)
    y, v = traces(rng, 64, 9)
    train = supervised_view(x, u)
    req, truth = rollout_view(y, v, 2)
    scale = training_scale(train["targets"], train["mask"])
    models = sorted((HERE.parent / "equations").glob("B*/inverse_id.py"))
    scores, trajectories, predictions = {}, {}, {}
    for model in models:
        key = model.parent.name[:2]
        forecast = fit_and_predict(model, train, req)
        score = score_predictions(forecast, truth, req["mask"][:, 2:], scale)
        scores[key] = score["nrmse"]
        trajectories[key] = score
        predictions[key] = forecast.values
    gaps = all_pair_intervals(trajectories, np.arange(len(y)))
    verdict = decide(scores, gaps["adjusted"])
    steps = np.linalg.norm(y[:, 1:] - y[:, :-1] -
                           np.eye(8)[0] * np.where(v, .25, -.25)[:, :, None], axis=-1)
    doses = np.linspace(-1, 1, 9)
    def advance(state, dose):
        return state + np.eye(8)[0] * dose
    changes = np.stack([advance(x[0, 0], t) - x[0, 0] for t in doses])
    # Revision changes the next signed dose and keeps the current state.
    base = y[:, 1]
    continued = advance(base, -.25)
    restarted = advance(np.zeros_like(base), -.25)
    match = lambda a, b: np.all(np.isclose(a, b), axis=-1)
    full_pred = advance(base, .25)
    truncated = advance(y[:, 1], .25)
    dims = [np.linalg.matrix_rank(np.cov(x[:, 0, :n].T)) for n in (4, 8)]
    axes = [d.eval_d1_closure(steps.mean(axis=0)), d.eval_d2_perturbation(doses, changes),
            d.eval_d3_dim_scaling([4, 8], dims), d.eval_d4_locality_spillover(changes, np.eye(8)[0].astype(bool)),
            d.eval_d5_rule_revision(match(continued, base - .25*np.eye(8)[0]),
                                    match(restarted, -.25*np.eye(8)[0]), np.max(abs(continued+.25*np.eye(8)[0]-base),axis=1)),
            d.eval_d6_history_conflict(1-match(truncated, full_pred), match(advance(base, .25),full_pred))]
    np.savez_compressed(HERE/"public_panel_forecasts.npz",**predictions)
    return {"domain":"independent preceding diagnostic rounds of the common eight-coordinate public subsystem",
            "D1_to_D6":axes, "P16_nrmse":scores, "P16_decision":verdict, "P16_forecasts":"public_panel_forecasts.npz",
            "P16_forecast_digests":{k:s["prediction_sha256"] for k,s in trajectories.items()}}


def numbers(panel):
    """Same frozen panel is broadcast to all worlds. It contains no per-world rule."""
    data = [v for axis in panel["D1_to_D6"] for v in axis.values() if isinstance(v,(int,float))]
    data.extend(panel["P16_nrmse"].values())
    with np.load(HERE/panel["P16_forecasts"],allow_pickle=False) as archive:
        for k in sorted(panel["P16_nrmse"]):
            data.extend(archive[k].ravel())
    verdict = panel["P16_decision"]
    outcomes = ("identified","observationally_equivalent","inconclusive","mixed","out_of_family")
    return np.array([*data, *(float(verdict["verdict"] == v) for v in outcomes),
                     *(float(k in verdict["compatible"]) for k in sorted(panel["P16_nrmse"]))])
