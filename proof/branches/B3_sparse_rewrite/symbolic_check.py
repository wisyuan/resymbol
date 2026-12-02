"""Euclidean code margins, isotropic noise and per-update operation counts."""

import numpy as np
import sympy as sp


def main():
    x, y, t = sp.symbols("x y t", real=True)
    d0 = (x - 1)**2 + y**2
    d1 = x**2 + (y - 1)**2
    assert sp.expand(d0 - d1) == 2 * (y - x)
    line = {x: 1 - t, y: t}
    assert sp.solve((d1 - d0).subs(line), t) == [sp.Rational(1, 2)]

    rng = np.random.default_rng(42)
    dimension, labels, trials = 128, 16, 6000
    code, _ = np.linalg.qr(rng.normal(size=(dimension, labels)))
    np.testing.assert_allclose(code.T @ code, np.eye(labels), atol=1e-12)
    source = rng.integers(labels, size=trials)
    direction = rng.normal(size=(trials, dimension))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = 0.99 / np.sqrt(2)
    noise = radius * direction
    observed = code.T[source] + noise
    assert np.all(np.argmax(observed @ code, axis=1) == source)
    # Uniform directions have covariance I/d: matched-filter SNR = d/r².
    expected_snr = dimension / radius**2
    measured_snr = 1 / np.mean((noise @ code)**2)
    assert abs(measured_snr / expected_snr - 1) < .04
    # A directed perturbation crosses the midpoint even with an orthogonal code.
    for fraction, expected in ((.49, 0), (.51, 1)):
        perturbed = (1 - fraction) * code[:, 0] + fraction * code[:, 1]
        assert np.argmax(perturbed @ code) == expected

    n = sp.symbols("n", positive=True, integer=True)
    dense = n * (2*n - 1)  # N inner products of length N
    local = 2              # one indexed source read and one destination write
    assert sp.limit(dense / (local * n**2), n, sp.oo) == 1
    print(f"code dimension {dimension}, labels {labels}, SNR {measured_snr:.2f} "
          f"(predicted {expected_snr:.2f}), dense/local = {dense}/{local}")


if __name__ == "__main__":
    main()
