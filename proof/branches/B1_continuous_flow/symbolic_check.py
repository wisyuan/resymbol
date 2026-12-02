"""Affine composition and spectral counterexamples in exact arithmetic."""

import sympy as sp


def check_composition():
    rot = sp.Matrix([[0, -1], [1, 0]])
    shear = sp.Matrix([[1, 1], [0, 1]])
    shift = sp.Matrix([2, -1])
    x = sp.Matrix(sp.symbols("x y"))
    scale = sp.Rational(3, 4)
    a, b = rot, scale * shear
    sequential = b * (a * x + shift) - shift
    assert sp.simplify(sequential - ((b * a) * x + b * shift - shift)) == sp.zeros(2, 1)
    assert a * b - b * a != sp.zeros(2)
    # Rotations and isotropic scalings do commute.
    assert rot * (scale * sp.eye(2)) == (scale * sp.eye(2)) * rot


def check_spectra():
    k = sp.symbols("k", integer=True, nonnegative=True)
    for rho in [sp.Rational(3, 4), sp.Rational(5, 4)]:
        a = sp.diag(rho, sp.Rational(1, 2))
        assert max(map(abs, a.eigenvals())) == rho
        # Unit repeated forcing in the leading eigendirection, zero initial error.
        err = (1 - rho**k) / (1 - rho)
        assert sp.simplify(err.subs(k, k + 1) - rho * err - 1) == 0
        assert sp.limit(err, k, sp.oo) == (4 if rho < 1 else sp.oo)
        # An initial error on the stable axis decays even when rho > 1.
        assert a**8 * sp.Matrix([0, 1]) == sp.Matrix([0, sp.Rational(1, 256)])
    # At rho=1, power boundedness and bounded accumulated forcing differ.
    rot = sp.Matrix([[0, -1], [1, 0]])
    assert rot.T * rot == sp.eye(2) and rot**4 == sp.eye(2)
    jordan = sp.Matrix([[1, 1], [0, 1]])
    assert jordan**k == sp.Matrix([[1, k], [0, 1]])
    assert sp.summation(1, (sp.Symbol("i"), 1, k)) == k


if __name__ == "__main__":
    check_composition()
    check_spectra()
    print("Affine closure, noncommutation, contractive/neutral/expanding controls passed")
