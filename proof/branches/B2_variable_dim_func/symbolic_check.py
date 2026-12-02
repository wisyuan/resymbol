"""Exact finite-query L² distances, Parseval identity and unobserved contexts."""

import sympy as sp


def squared_norm(field, mass):
    return (field.T * sp.diag(*mass) * field)[0].expand()


def main():
    # Two fields on a nonuniform three-context query distribution.
    mass = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6)]
    f = sp.Matrix(sp.symbols("f0:3", real=True))
    g = sp.Matrix(sp.symbols("g0:3", real=True))
    difference = f - g
    distance_sq = squared_norm(difference, mass)
    whiten = sp.diag(*(sp.sqrt(p) for p in mass))
    rotation = sp.Matrix([[3, -4, 0], [4, 3, 0], [0, 0, 5]]) / 5
    basis = whiten.inv() * rotation
    assert basis.T * sp.diag(*mass) * basis == sp.eye(3)
    coefficients = basis.T * sp.diag(*mass) * difference
    assert sp.simplify(basis * coefficients - difference) == sp.zeros(3, 1)
    assert sp.expand(coefficients.dot(coefficients) - distance_sq) == 0

    # Ignoring query 3 makes distinct functions observationally equivalent.
    only_unsampled = sp.Matrix([0, 0, 3])
    assert squared_norm(only_unsampled, [sp.Rational(1, 2)] * 2 + [0]) == 0
    assert squared_norm(only_unsampled, mass) == sp.Rational(3, 2)
    # Non-isometric scaling changes coefficient distance.
    stretch = sp.diag(2, 1, 1)
    e1 = sp.Matrix([1, 0, 0])
    assert (stretch * e1).norm() != e1.norm()
    print("weighted Parseval verified; omitted-context squared distance 0 vs 3/2")


if __name__ == "__main__":
    main()
