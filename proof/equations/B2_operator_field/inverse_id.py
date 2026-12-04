"""Identify a local linear field in the public, labelled coordinate basis."""
import numpy as np


def fit_identifier(train_data):
    x, y = train_data["obs"], train_data["targets"]
    actions = train_data["ops"][:, :, 0]
    valid = np.all(train_data["mask"] != 0, axis=-1)
    ops, ranks = {}, {}
    for a in np.unique(actions[valid]):
        cells = (actions == a) & valid
        inputs, targets = x[cells], y[cells]
        raw, _, rank, _ = np.linalg.lstsq(inputs, targets, rcond=1e-6)
        # Per-output regression standard error sets the activity threshold.
        sigma = np.sqrt(np.mean((inputs @ raw-targets)**2, axis=0))
        variance = np.diag(np.linalg.pinv(inputs.T @ inputs, rcond=1e-12)).clip(min=0)
        active = np.abs(raw) > np.maximum(1e-8, 5*np.sqrt(variance[:, None])*sigma)
        sparse = np.zeros_like(raw)
        for j in range(y.shape[-1]):
            idx = np.flatnonzero(active[:, j])
            if len(idx):
                sparse[idx, j] = np.linalg.lstsq(inputs[:, idx], targets[:, j], rcond=1e-6)[0]
        ops[int(a)] = sparse
        ranks[str(int(a))] = int(rank)
    return {"ops": ops, "identified_structure": {"row_operators": {str(a): v.tolist() for a,v in ops.items()},
            "support": {str(a): np.argwhere(v != 0).tolist() for a,v in ops.items()},
            "training_rank": ranks, "scalar_count": sum(int(np.count_nonzero(v)) for v in ops.values())}}


def predict_rollout(model, request):
    x = request["obs"][:, -1].copy()
    out = []
    for actions in request["ops"][:, request["obs"].shape[1]:, 0].T:
        nxt = x.copy()
        for a in np.unique(actions):
            rows = actions == a
            if int(a) in model["ops"]:
                nxt[rows] = x[rows] @ model["ops"][int(a)]
        out.append(nxt)
        x = nxt
    return np.stack(out, axis=1)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"core"))
    from branch_benchmark import run_identification
    run_identification(__file__, "B2")
