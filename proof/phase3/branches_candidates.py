"""Fitted public readers. This module has no dependency on target transitions."""
import importlib.util
from pathlib import Path

import numpy as np


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def source_rule_reader():
    path = Path(__file__).resolve().parents[1] / "equations/B3_attractor_rewrite/inverse_id.py"
    spec = importlib.util.spec_from_file_location("phase2_table_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def field_design(x, boundary):
    previous = np.roll(x, 1, axis=1)
    previous[boundary == 1, 0] = 0.
    return np.stack((x, previous), axis=-1)


def fit(family, trains):
    train = trains[0]
    x, y, ops = (train[k] for k in ("x", "y", "ops"))
    model = {"centroid": x.mean(axis=0), "scale": np.maximum(y.std(axis=0), 0.01)}
    if family == "B1":
        model["maps"] = np.stack([np.linalg.lstsq(design(x[ops == a]), y[ops == a], rcond=None)[0]
                                  for a in (0, 1)])
    elif family == "B2":
        model["centroid"] = np.array([np.mean([t["x"].mean() for t in trains])])
        model["scale"] = np.array([np.concatenate([t["y"].ravel() for t in trains]).std()])
        model["coeff"] = np.zeros((2, 2, 2))
        model["dense"] = {}
        for t in trains:
            d = t["x"].shape[1]
            mats = np.empty((2, 2, d, d))
            for a in (0, 1):
                for b in (0, 1):
                    rows = (t["ops"] == a) & (t["boundary"] == b)
                    mats[a,b] = np.linalg.lstsq(t["x"][rows], t["y"][rows], rcond=None)[0]
            model["dense"][d] = mats
        for a in (0, 1):
            for parity in (0, 1):
                predictors, targets = [], []
                for t in trains:
                    rows = t["ops"] == a
                    features = field_design(t["x"][rows], t["boundary"][rows])
                    predictors.append(features[:, parity::2].reshape(-1, 2))
                    targets.append(t["y"][rows, parity::2].ravel())
                model["coeff"][a, parity] = np.linalg.lstsq(
                    np.concatenate(predictors), np.concatenate(targets), rcond=None)[0]
    elif family == "B3":
        reader = source_rule_reader()
        model["scale"] = np.ones(x.shape[1])
        model["centroid"] = np.zeros(x.shape[1])
        model["tables"] = {}
        model["edges"] = {}
        for a in (0, 1):
            states, target = x[ops == a].astype(int), y[ops == a].astype(int)
            writes = np.flatnonzero(np.any(states != target, axis=0)).tolist()
            loss, indices, bits, counts = reader.best_table(states, target, writes)
            model["tables"][a] = writes, indices, bits
            model["edges"][a] = {"read_edges": sorted(reader.witnessed_reads(states, target, writes)),
                                 "writes": writes, "design_error": loss, "counts": counts.tolist()}
    elif family == "B4":
        # Learn a common threshold, refitting both lines at each candidate split.
        sorted_x = np.sort(x[:, 0])
        best = None
        for theta in (sorted_x[1:] + sorted_x[:-1])/2:
            lines = np.empty((2, 2, 2))
            residual = 0.
            for a in (0, 1):
                for side in (0, 1):
                    take = (ops == a) & ((x[:, 0] >= theta) == side)
                    if take.sum() < 3:
                        residual = np.inf
                        continue
                    xx, yy = design(x[take]), y[take, 0]
                    lines[a, side] = np.linalg.lstsq(xx, yy, rcond=None)[0]
                    residual += np.sum((xx @ lines[a, side] - yy)**2)
            if best is None or residual < best[0]:
                best = residual, theta, lines
        model["theta"], model["lines"] = best[1:]
    else:
        model["history"] = np.linalg.lstsq(design(x), y[:, 0], rcond=None)[0]
        model["order_one"] = np.linalg.lstsq(design(x[:, :1]), y[:, 0], rcond=None)[0]
        model["scale"] = model["scale"][:1]
    return model


def choose_guard_half(model, midpoint, observable):
    predictions = model["lines"][0] @ np.array([midpoint, 1.])
    return int(np.argmin(np.abs(predictions - observable)))


def field_step(model, x, u, boundary):
    parity = np.arange(x.shape[1]) % 2
    return (field_design(x, boundary)*model["coeff"][u[:, None], parity]).sum(axis=-1)


def calibrate_field_scan(model, size):
    states = np.eye(size)
    return np.stack([field_step(model, states, np.zeros(size, int), np.full(size, b)).T
                     for b in (0, 1)])


def predict(family, model, request, *, summary=None, alternative=None):
    public = request["x"] if summary is None else None
    if summary is not None:
        # The archived summaries constrain past fit quality; no per-world baseline
        # can be read from them. Use the training centroid under this fixed reader.
        if not all(k in summary for k in ("diagnostics", "matrix", "verdicts")):
            raise ValueError("incomplete frozen P7/P16 summary")
        public = request["offsets"] + (0 if family == "B4" else model["centroid"])
    n, arms, size = public.shape
    x = public.reshape(-1, size).copy()
    boundary = np.repeat(request["boundary"], arms)
    path = []
    for actions in request["ops"].transpose(2, 0, 1):
        u = actions.ravel()
        if family == "B1":
            if alternative == "wrong_basis":
                mats = model["maps"].copy()
                mats[1, :2] = mats[1, :2][::-1, ::-1]
                mats[1, 2] = mats[1, 2][::-1]
            else:
                mats = model["maps"]
            x = np.einsum("ni,nij->nj", design(x), mats[u])
        elif family == "B2":
            if alternative == "dense":
                mats = model["dense"][size][u, boundary]
                x = np.einsum("ni,nij->nj", x, mats)
            elif alternative == "wrong_labels":
                # Conjugate by the same coordinate reversal at each step.
                x = field_step(model, x[:, ::-1], u, boundary)[:, ::-1]
            else:
                x = field_step(model, x, u, boundary)
        elif family == "B3":
            nxt = x.copy()
            for a, (writes, indices, table) in model["tables"].items():
                rows = np.flatnonzero(u == a)
                code = (x[rows][:, indices].astype(int) @ (2**np.arange(len(indices))))
                nxt[np.ix_(rows, writes)] = table[code]
            x = nxt
        elif family == "B4":
            side = (x[:, 0] >= model["theta"]).astype(int)
            line = model["lines"][u, side]
            x = (line[:, 0]*x[:, 0] + line[:, 1])[:, None]
        else:
            if alternative == "order_one":
                successor = design(x[:, :1]) @ model["order_one"]
            else:
                successor = design(x) @ model["history"]
            x = np.column_stack((successor, x[:, 0]))
        observable = x[:, :1] if family == "B5" else x
        path.append(observable.reshape(n, arms, -1))
    return np.stack(path, axis=2)
