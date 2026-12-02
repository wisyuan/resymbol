"""Check the finite-horizon error envelope and the hidden-bit obstruction."""

from itertools import product

import numpy as np
import sympy as sp


def check_symbolic_bound():
    n = sp.symbols("n", integer=True, nonnegative=True)
    i = sp.symbols("i", integer=True, nonnegative=True)
    gain = sp.symbols("L", positive=True)
    epsilon = sp.symbols("epsilon", nonnegative=True)
    finite = sp.summation(epsilon * gain**i, (i, 0, n - 1))
    closed = epsilon * (1 - gain**n) / (1 - gain)
    for expression, condition in sp.piecewise_fold(finite).args:
        if condition == sp.Eq(gain, 1):
            assert sp.simplify(expression - n * epsilon) == 0
        else:
            assert condition == sp.true
            assert sp.simplify(expression - closed) == 0
    # Establish the recurrence, including the removable singularity at L = 1.
    assert sp.simplify(closed.subs(n, 0)) == 0
    assert sp.simplify(closed.subs(n, n + 1) - gain * closed - epsilon) == 0
    assert sp.simplify(sp.limit(closed, gain, 1) - n * epsilon) == 0


def rollout(gain, actions, biases):
    """Identity readout; the concrete path adds a bounded disturbance after each input."""
    concrete = abstract = 0.25
    errors = []
    for action, bias in zip(actions, biases, strict=True):
        concrete = gain * concrete + action + bias
        abstract = gain * abstract + action
        errors.append(abs(concrete - abstract))
    return np.array(errors)


def check_numerical_bound():
    rng = np.random.default_rng(42)
    epsilon = 0.125
    steps = 30
    actions = rng.uniform(-0.5, 0.5, steps)
    for gain in (0.75, 1.0, 1.25):
        envelope = epsilon * np.cumsum(gain ** np.arange(steps))
        error = rollout(gain, actions, rng.uniform(-epsilon, epsilon, steps))
        assert np.all(error <= envelope + 1e-10)
        sharp = rollout(gain, actions, np.full(steps, epsilon))
        np.testing.assert_allclose(sharp, envelope)
        if gain < 1:
            assert np.all(sharp < epsilon / (1 - gain))
        elif gain == 1:
            np.testing.assert_allclose(sharp, epsilon * np.arange(1, steps + 1))
        else:
            # This expanding system violates the linear envelope already at step 2.
            assert sharp[1] > 2 * epsilon
            assert sharp[-1] > 10 * steps * epsilon
        print(f"L={gain:g}, k={steps}, measured maximum-bias error={sharp[-1]:.6g}")


def check_probe_counterexample():
    states = np.array(list(product((0, 1), repeat=2)))
    readout = 2 * states[:, 0]
    next_readout = 2 * states[:, 1]
    assert np.array_equal(readout != 0, states[:, 0])
    # Each observed value has two possible successors. Half of their diameter
    # bounds worst-case absolute prediction error below, for every prediction.
    bounds = [np.ptp(next_readout[readout == value]) / 2 for value in np.unique(readout)]
    assert min(bounds) == 1
    midpoint_errors = np.abs(next_readout - 1)
    assert midpoint_errors.max() == max(bounds)
    assert np.array_equal(2 * states[:, 1], next_readout)  # adding the hidden bit restores closure
    print(f"static decode accuracy=1, minimax one-step error={max(bounds):g}")


if __name__ == "__main__":
    check_symbolic_bound()
    check_numerical_bound()
    check_probe_counterexample()
