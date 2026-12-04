"""Exact integer diamond and symbolic cost/parent-dependence controls."""
import sympy as sp


def main():
    e, delta, v = sp.symbols("e delta v")
    parent_u, parent_v = 0*e, e
    q = parent_u + parent_v
    assert sp.simplify(q.subs(e, e+delta)-q) == delta
    assert parent_u.subs(e, e+delta) == parent_u
    assert sp.expand((v*v+3*v).subs(v, e) - (v*v+3*v).subs(v, e)) == 0
    T, m, c, idx = sp.symbols("T m c idx", nonnegative=True)
    assert sp.expand(T*c-(m*c+idx) - ((T-m)*c-idx)) == 0
    assert ((T-m)*c-idx).subs({T:32,m:32,c:5,idx:7}) == -7
    print("diamond increases by delta; cost difference = (T-m)c - selector")


if __name__ == "__main__":
    main()
