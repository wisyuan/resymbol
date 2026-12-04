"""Exact sensitivities of sampled maps on fixed itineraries, with a missing-guard witness."""

import sympy as sp


def main():
    x, theta, a, b, c, d, p, q = sp.symbols("x theta a b c d p q", real=True)
    left, right = a*x+b, c*x+d
    guard = sp.Piecewise((left, x<theta), (right,True))
    assert sp.diff(guard,x) == sp.Piecewise((a,x<theta),(c,True))
    # Fixed sampled itinerary flow -> reset. At equality the priority calls reset.
    flow, reset = a*x+b, p*x+q
    combined = reset.subs(x,flow)
    assert sp.diff(combined,x) == p*a
    assert sp.diff(combined,b) == p and sp.diff(combined,q) == 1
    assert guard.subs(x,theta) == c*theta+d
    probe = {a:0,b:0,c:0,d:1,theta:0}
    values = [guard.subs(probe).subs(x,v) for v in (-1,1)]
    assert values == [0,1] and abs(values[1]-values[0]) > 0
    # Without a slope bound, two measurements do not bracket an unseen boundary.
    steep = guard.subs({a:10,b:0,c:0,d:52,theta:2})
    assert [steep.subs(x,v) for v in (0,sp.Rational(1,10))] == [0,1]
    # Entirely unvisited guard: two distinct thresholds agree on the negative domain.
    witnesses = [guard.subs({a:1,b:0,c:1,d:1,theta:t}) for t in (1,3)]
    neg = sp.symbols("neg",negative=True)
    assert witnesses[0].subs(x,neg) == witnesses[1].subs(x,neg)
    assert witnesses[0].subs(x,2) != witnesses[1].subs(x,2)
    print("PASS sampled derivatives, boundary priority, reset composition and two guard counterexamples")


if __name__ == "__main__":
    main()
