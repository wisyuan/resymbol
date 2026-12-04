"""Identify bounded binary rewrite rules by interventions on public coordinates."""
from itertools import combinations
import numpy as np


def codebook(samples):
    low, high = np.quantile(samples, [0.1, 0.9], axis=0)
    for _ in range(12):
        side = samples > ((low+high)/2)
        count = side.sum(axis=0)
        high = np.divide(np.where(side, samples, 0).sum(axis=0), count,
                         out=high.copy(), where=count > 0)
        low = np.divide(np.where(side, 0, samples).sum(axis=0), len(side)-count,
                        out=low.copy(), where=count < len(side))
    return low, high


def encode(bits, indices):
    return bits[:, indices] @ (2**np.arange(len(indices), dtype=int))


def best_table(x, y, writes):
    best = None
    for size in range(min(3, x.shape[1]) + 1):
        for indices in combinations(range(x.shape[1]), size):
            code = encode(x, list(indices))
            counts = np.bincount(code, minlength=2**size)
            ones = np.stack([np.bincount(code, weights=y[:, j], minlength=2**size) for j in writes], axis=1)
            bits = ones*2 > counts[:, None]
            loss = int(np.minimum(ones, counts[:, None]-ones).sum())
            if best is None or loss < best[0]:
                best = loss, list(indices), bits, counts
            if loss == 0:
                return best
    return best


def witnessed_reads(x, y, writes):
    """Count only matched resets differing in exactly one public input coordinate."""
    values = {}
    for state, output in zip(x,y,strict=True):
        key = tuple(state)
        low, high = values.get(key,(output.copy(),output.copy()))
        values[key] = (np.minimum(low,output),np.maximum(high,output))
    edges = set()
    for key,(low,high) in values.items():
        for i,bit in enumerate(key):
            if bit:
                continue
            neighbour = key[:i]+(1,)+key[i+1:]
            if neighbour in values:
                other_low, other_high = values[neighbour]
                for j in writes:
                    if low[j] == high[j] and other_low[j] == other_high[j] and low[j] != other_low[j]:
                        edges.add((i,j))
    return [list(pair) for pair in sorted(edges)]


def fit_identifier(train_data):
    mask = train_data["mask"].all(axis=2)
    obs, targets = train_data["obs"][mask], train_data["targets"][mask]
    actions = train_data["ops"][mask, 0].astype(int)
    samples = np.vstack([obs, targets])
    low, high = codebook(samples)
    mid = (low+high)/2
    xb, yb = (obs > mid).astype(int), (targets > mid).astype(int)
    residual = samples - np.where(samples > mid, high, low)
    resolved = high-low > 4*np.sqrt(np.mean(residual**2,axis=0))
    xb[:,~resolved] = 0
    yb[:,~resolved] = 0
    tables, description = {}, {}
    for action in np.unique(actions):
        subset = actions == action
        x, y = xb[subset], yb[subset]
        changes = np.mean(x != y, axis=0)
        # The registered family permits at most two writes. Unwritten outputs are carried verbatim.
        writes = [int(j) for j in np.argsort(-changes, kind="stable")[:2] if changes[j] > 0]
        reads, bits, counts, loss = [], np.empty((1,0), bool), np.array([len(x)]), 0
        if writes:
            loss, reads, bits, counts = best_table(x, y, writes)
        edges = witnessed_reads(x,y,writes)
        unique = len(np.unique(x, axis=0))
        full = unique == 2**x.shape[1]
        tables[int(action)] = (writes, reads, bits)
        description[str(action)] = {"writes":writes, "joint_reads":reads, "read_edges":sorted(edges),
                                    "covered_inputs":unique, "possible_binary_inputs":2**x.shape[1],
                                    "table_observations":counts.tolist(), "training_bit_errors":loss,
                                    "support_status":"identified" if full and loss == 0 else "lower_bound"}
    return {"tables":tables, "low":low, "high":high,
            "identified_structure":{"rules":description,"code_low":low.tolist(),"code_high":high.tolist()}}


def predict_rollout(model, request):
    x = request["obs"][:,-1].copy()
    prefix = request["obs"].shape[1]
    low, high = model["low"], model["high"]
    predictions = []
    for u in request["ops"][:,prefix:,0].T:
        nxt = x.copy()
        for action in np.unique(u):
            rows = np.flatnonzero(u == action)
            writes, reads, table = model["tables"][int(action)]
            if writes:
                code = encode((x[rows] > (low+high)/2).astype(int), reads)
                nxt[np.ix_(rows,writes)] = np.where(table[code], high[writes], low[writes])
        x = nxt
        predictions.append(x)
    return np.stack(predictions, axis=1)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"core"))
    from branch_benchmark import run_identification
    run_identification(__file__, "B3")
