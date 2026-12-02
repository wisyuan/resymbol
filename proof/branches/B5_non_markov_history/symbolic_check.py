"""Indistinguishable projected histories and the cost of retaining an event index."""

from collections import Counter
from itertools import product

import sympy as sp


def delayed_motion():
    k = sp.symbols("k", integer=True, positive=True)
    j = sp.symbols("j", integer=True, positive=True)
    x, m = sp.symbols("x m", real=True)
    a = sp.symbols("a", positive=True)
    displacement = sp.summation(j * a, (j, 1, k))
    assert sp.simplify(displacement - a * k * (k + 1) / 2) == 0
    pair = (x - displacement, x + displacement)
    mse = sum((y - m) ** 2 for y in pair) / 2
    assert sp.simplify(mse - (m - x) ** 2 - displacement ** 2) == 0
    assert sp.solve(sp.diff(mse, m), m) == [x]
    # The lower bound assumes conflicting histories with nonzero separation.
    assert sp.simplify(mse.subs({a: 0, m: x})) == 0
    assert sp.simplify(mse.subs(m, x) - displacement ** 2) == 0
    return displacement


def logged_run(events, lazy):
    """Count record reads, appends and index writes; return all late query answers."""
    history, outputs, index, work = [], [], {}, Counter()
    for key, value in events:
        history.append((key, value))
        work["append"] += 1
        if lazy:
            # Incremental index construction; original records stay available for audit.
            index[key] = len(history) - 1
            work["index-write"] += 1
        else:
            work["read"] += len(history)
            work["index-write"] += len(history)
            current = dict(history)
    for key in sorted(set(key for key, _ in history)):
        if lazy:
            work["index-read"] += 1
            work["read"] += 1
            outputs.append(history[index[key]][1])
        else:
            work["index-read"] += 1
            outputs.append(current[key])
    return outputs, work


if __name__ == "__main__":
    print("Unavoidable RMS error for a common prediction:", delayed_motion())
    for n, versions in product((2, 8), (2, 4, 16)):
        events = [(entity, (-1) ** (entity + version))
                  for version in range(versions) for entity in range(n)]
        answers, incremental = logged_run(events, True)
        replay, eager = logged_run(events, False)
        assert answers == replay
        t = len(events)
        assert incremental["read"] == n and incremental["index-write"] == t
        assert eager["read"] == t * (t + 1) // 2
        assert sum(incremental.values()) < sum(eager.values())
    # If each query explicitly requests the entire trace, every record is relevant.
    trace = [(0, 1), (0, -1)]
    assert [value for _, value in trace] != [trace[-1][1]]
    print("Indexed latest-value queries and all-prefix replay agree in six cases.")
