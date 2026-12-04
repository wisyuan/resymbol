"""Action-conditioned finite-memory dynamics in public observation coordinates."""

import numpy as np


def fit_identifier(train_data):
    x = np.asarray(train_data["obs"], dtype=float)
    y = train_data["targets"]
    valid = np.all(train_data["mask"].astype(bool), axis=-1)
    # Within-world lag only. Single-transition training has no identified lag.
    offset = int(x.shape[1] > 1)
    current = x[:, offset:]
    previous = x[:, :-1] if offset else np.zeros_like(current)
    valid = valid[:, 1:] & valid[:, :-1] if offset else valid
    features = np.concatenate((current, previous, np.ones_like(current[..., :1])), axis=-1)[valid]
    labels = y[:, offset:][valid]
    actions = train_data["ops"][:, offset:, 0][valid]
    heads, ranks = {}, {}
    for k in np.unique(actions):
        weights, _, rank, _ = np.linalg.lstsq(features[actions == k], labels[actions == k], rcond=1e-7)
        heads[float(k)] = weights
        ranks[str(float(k))] = int(rank)
    structure = dict(lag_count=2, initialization="last two public observations, oldest first",
                     full_column_rank=all(rank == features.shape[1] for rank in ranks.values()),
                     design_rank=ranks, actions=sorted(heads),
                     coefficients={str(k):w.tolist() for k,w in heads.items()})
    return dict(heads=heads, identified_structure=structure)


def predict_rollout(model, request):
    obs = np.asarray(request["obs"], dtype=float)
    previous, current = obs[:, max(0, obs.shape[1]-2)], obs[:, -1]
    predictions = []
    for u in np.moveaxis(request["ops"][:, obs.shape[1]:, 0], 1, 0):
        features = np.column_stack((current, previous, np.ones(len(current))))
        next_x = np.empty_like(current)
        for k in np.unique(u):
            rows = u == k
            weights = model["heads"].get(float(k), next(iter(model["heads"].values())))
            next_x[rows] = features[rows] @ weights
        previous, current = current, next_x
        predictions.append(current)
    result = np.stack(predictions, axis=1)
    if obs.shape[1] < 2:
        return dict(prediction=result, uncertainty_reason="The earlier public lag is unavailable.")
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
    from branch_benchmark import run_identification
    run_identification(__file__, "B5")
