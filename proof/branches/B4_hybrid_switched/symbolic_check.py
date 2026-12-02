"""Two one-sided continuations of a guarded affine map and a prospective rule edit."""

import sympy as sp


def main():
    x, a, b, jump = sp.symbols("x a b J", real=True)
    left, right = a*x + b, a*x + b + jump
    field = sp.Piecewise((left, x < 0), (right, True))
    gap = sp.limit(right, x, 0, dir="+") - sp.limit(left, x, 0, dir="-")
    assert gap == jump
    assert field.diff(x).simplify() == a
    assert field.subs({x: 0, a: 1, b: 0, jump: 1}) == 1
    assert sp.simplify(field.subs(jump, 0) - left) == 0  # two modes can meet continuously
    assert sp.simplify((2*(x + 3) - 2*(x + 1))) == 4
    k = sp.Symbol("k", integer=True, positive=True)
    switch, one_step = sp.symbols("switch step", positive=True)
    replay = switch + sp.summation(one_step, (sp.Symbol("i"), 1, k))
    assert sp.simplify(replay - switch - k*one_step) == 0
    assert sp.limit(switch / replay, k, sp.oo) == 0
    print("One-sided jump J, within-mode Jacobian a, fork gap 4, constant rule switch verified")


if __name__ == "__main__":
    main()
