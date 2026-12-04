"""Fit a shared sampled guard and action-specific affine transition maps."""

import numpy as np


def affine_fit(x, y):
    weights = np.linalg.lstsq(x, y, rcond=1e-8)[0]
    return weights, float(np.sum((x @ weights - y)**2))


def fit_identifier(train_data):
    obs = np.asarray(train_data["obs"], dtype=float)
    ok = train_data["mask"].astype(bool).all(axis=-1)
    x = obs[ok]
    y = train_data["targets"][ok]
    actions = train_data["ops"][..., 0][ok]
    design = np.column_stack((x, np.ones(len(x))))
    keys = np.unique(actions)
    fallback = {float(k): affine_fit(design[actions == k], y[actions == k])[0] for k in keys}
    # Score action-conditioned fits jointly; a scalar threshold is shared.
    distinct = np.unique(x[:, 0])
    cuts = distinct[:-1] + np.diff(distinct)/2

    def fit_at(cut):
        heads, loss = {}, 0.
        for k in keys:
            arms = []
            for side in (x[:, 0] < cut, x[:, 0] >= cut):
                which = (actions == k) & side
                if which.any():
                    weights, sse = affine_fit(design[which], y[which])
                    loss += sse
                else:
                    weights = fallback[float(k)]
                arms.append(weights)
            heads[float(k)] = arms
        return loss, heads

    if len(cuts):
        grid = np.unique(np.linspace(0, len(cuts)-1, min(65, len(cuts)), dtype=int))
        anchor = int(np.argmin([fit_at(cuts[i])[0] for i in grid]))
        lo, hi = grid[max(0, anchor-1)], grid[min(len(grid)-1, anchor+1)]
        i = lo + int(np.argmin([fit_at(c)[0] for c in cuts[lo:hi+1]]))
        threshold = float(cuts[i])
        bracket = distinct[i:i+2].tolist()
        loss, heads = fit_at(threshold)
        simple_loss = sum(float(np.sum((design[actions==k] @ fallback[float(k)] - y[actions==k])**2))
                          for k in keys)
        if simple_loss-loss <= max(simple_loss*.01, len(y)*1e-8):
            bracket = None
            heads = {k:[w,w] for k,w in fallback.items()}
    else:
        threshold, bracket = float(distinct[0]), None
        heads = {k:[w,w] for k,w in fallback.items()}
    structure = dict(guard_coordinate=0, threshold=threshold if bracket is not None else None,
                     adjacent_training_inputs=bracket, guard_supported=bracket is not None,
                     actions=keys.tolist(), coefficients={str(k):np.array(v).tolist() for k,v in heads.items()},
                     fit="pooled threshold search with action-specific affine arms")
    return dict(heads=heads, threshold=threshold, identified_structure=structure)


def predict_rollout(model, request):
    x = np.asarray(request["obs"][:, -1], dtype=float).copy()
    prefix = request["obs"].shape[1]
    predictions = []
    for u in np.moveaxis(request["ops"][:, prefix:, 0], 1, 0):
        features = np.column_stack((x, np.ones(len(x))))
        next_x = np.empty_like(x)
        for k in np.unique(u):
            heads = model["heads"].get(float(k), next(iter(model["heads"].values())))
            for side, weights in enumerate(heads):
                rows = (u == k) & ((x[:, 0] >= model["threshold"]) == side)
                next_x[rows] = features[rows] @ weights
        x = next_x
        predictions.append(x)
    return np.stack(predictions, axis=1)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
    from branch_benchmark import run_identification
    run_identification(__file__, "B4")
