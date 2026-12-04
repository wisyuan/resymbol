"""Action-indexed affine maps, with an observable companion lift selected on training worlds."""
import numpy as np


def _rows(data, order):
    x, y = data["obs"], data["targets"]
    begin = order-1
    blocks = [x[:, begin:]]
    if order == 2:
        blocks.append(x[:, :-1])
    blocks.append(np.ones((*blocks[0].shape[:2], 1)))
    valid = np.all(data["mask"][:, begin:] != 0, axis=-1)
    return np.concatenate(blocks, axis=-1), y[:, begin:], data["ops"][:, begin:, 0], valid


def _fit(data, order, limit):
    design, y, ops, valid = _rows(data, order)
    maps = {}
    for a in np.unique(ops[:limit][valid[:limit]]):
        rows = (ops[:limit] == a) & valid[:limit]
        maps[int(a)] = np.linalg.lstsq(design[:limit][rows], y[:limit][rows], rcond=1e-9)[0]
    return maps


def fit_identifier(train_data):
    n, t, d = train_data["obs"].shape
    order = 1
    # Compare the same one-step windows and held-out training worlds. Requiring
    # a factor-two improvement suppresses an unnecessary lag on noisy Markov data.
    if n >= 5 and t >= 2:
        cut = max(1, int(.8*n))
        errors = []
        for lag in (1, 2):
            maps = _fit(train_data, lag, cut)
            x, y, ops, valid = _rows(train_data, lag)
            start = 2-lag
            x,y,ops,valid = (v[cut:, start:] for v in (x,y,ops,valid))
            losses = []
            for a in np.unique(ops[valid]):
                cells = valid & (ops == a)
                if int(a) not in maps:
                    losses = []
                    break
                losses.extend(np.mean((x[cells] @ maps[int(a)]-y[cells])**2, axis=-1))
            errors.append(np.mean(losses) if losses else np.inf)
        if errors[1] < .5*errors[0] and errors[0] > 1e-16:
            order = 2
    maps = _fit(train_data, order, n)
    return {"maps": maps, "order": order, "identified_structure": {"order": order, "dimension": d,
            "row_maps": {str(a): v.tolist() for a,v in maps.items()},
            "scalar_count": sum(v.size for v in maps.values())}}


def predict_rollout(model, request):
    obs = request["obs"]
    x = obs[:, -1].copy()
    old = obs[:, -2] if obs.shape[1] >= 2 else x
    result = []
    for acts in request["ops"][:, obs.shape[1]:, 0].T:
        blocks = [x] + ([old] if model["order"] == 2 else []) + [np.ones((len(x), 1))]
        design = np.concatenate(blocks, axis=1)
        nxt = x.copy()
        for a in np.unique(acts):
            rows = acts == a
            if int(a) in model["maps"]:
                nxt[rows] = design[rows] @ model["maps"][int(a)]
        result.append(nxt)
        old, x = x, nxt
    return np.stack(result, axis=1)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"core"))
    from branch_benchmark import run_identification
    run_identification(__file__, "B1")
