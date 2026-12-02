"""Re-derive the cost threshold and compare the formula to explicit step accounting."""

from fractions import Fraction

import sympy as sp


def symbolic_checks():
    k = sp.symbols("k", integer=True, positive=True)
    i = sp.symbols("i", integer=True, nonnegative=True)
    enc, step, dec, phi = sp.symbols("enc step dec phi", nonnegative=True)
    ctx = sp.symbols("ctx", positive=True)
    base = enc + step + dec
    remodel = k * base
    reused = enc + k * phi + dec
    difference = sp.expand(remodel - reused)
    threshold, = sp.solve(difference, k)
    assert sp.simplify(threshold - (enc + dec) / (base - phi)) == 0
    assert sp.simplify(difference - (k - threshold) * (base - phi)) == 0
    assert threshold.subs(phi, step).simplify() == 1

    growing = sp.summation(base + ctx * i, (i, 0, k - 1))
    assert sp.simplify(growing - remodel - ctx * k * (k - 1) / 2) == 0
    saved = 1 - reused / growing
    assert sp.limit(saved, k, sp.oo) == 1
    # Removing history growth genuinely changes the asymptote.
    assert sp.limit(saved.subs({ctx: 0, enc: 1, dec: 1, step: 2, phi: 2}), k, sp.oo) == sp.Rational(1, 2)
    return threshold


def sweep_costs():
    """Check actual step sums against closed forms, including equality and losses."""
    cases = 0
    for enc, step, dec in [(1, 4, 2), (2, 1, 0), (0, 3, 0)]:
        base = enc + step + dec
        for phi in [0, step, base - 1, base, base + 1]:
            for ctx in [0, 1, 4]:
                for k in [0, 1, 2, 3, 8, 64, 512]:
                    remodel, reused = count_costs(k, enc, step, dec, phi, ctx)
                    assert remodel == k * base + ctx * (k * (k - 1) // 2)
                    if ctx == 0:
                        if base > phi:
                            assert (reused < remodel) == (k > Fraction(enc + dec, base - phi))
                        else:
                            assert reused >= remodel
                    if k > 1 and enc + dec > 0 and phi <= step:
                        assert reused < remodel
                    if remodel > 0:
                        assert Fraction(remodel - reused, remodel) <= 1
                    cases += 1

    # Negative control at k=1 falsifies a uniform *strict* improvement from step one.
    remodel, reused = count_costs(1, enc=3, step=4, dec=1, phi=4, ctx=2)
    assert remodel == reused
    # With zero encode/decode overhead and identical updates, reuse saves nothing.
    for k in [1, 8, 64]:
        remodel, reused = count_costs(k, enc=0, step=3, dec=0, phi=3, ctx=0)
        assert remodel == reused
    return cases


def count_costs(k, enc, step, dec, phi, ctx):
    remodel = sum(enc + step + dec + ctx * i for i in range(k))
    reused = enc + sum(phi for _ in range(k)) + dec
    return remodel, reused


if __name__ == "__main__":
    print("Break-even threshold (positive per-step gap):", symbolic_checks())
    print("Cost comparisons checked:", sweep_costs())
    print("Savings fraction (encoding=3, update=4, decoding=1, phi=4):")
    for ctx in [0, 1, 4]:
        fractions = []
        for k in [2, 8, 64, 512]:
            remodel, reused = count_costs(k, enc=3, step=4, dec=1, phi=4, ctx=ctx)
            fractions.append(round(1 - reused / remodel, 6))
        print(f"  ctx={ctx}, k=(2,8,64,512): {fractions}")
