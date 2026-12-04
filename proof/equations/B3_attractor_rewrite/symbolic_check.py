"""Verify the potential, radial basin constant and a hidden semantic edge exactly."""
from itertools import product
import sympy as s


def main():
    x, h = s.symbols("x h",real=True)
    potential = (x*x-1)**2/4
    grad = s.diff(potential,x)
    assert set(s.solve(grad,x)) == {-1,0,1}
    assert [s.diff(grad,x).subs(x,j) for j in (-1,0,1)] == [2,-1,2]
    for sign in (1,-1):
        assert s.expand(x-h*grad-sign-(x-sign)*(1-h*x*(x+sign))) == 0
    assert (x*(x+1)).subs(x,s.Rational(3,4)) == s.Rational(21,16)
    assert 1-s.Rational(1,4)*(x*(x+1)).subs(x,s.Rational(5,4)) > 0
    table = {(i,j):(i,j^i) for i,j in product((0,1),repeat=2)}
    assert all(table[x] == x for x in table if not x[0])
    assert table[1,0][1] != table[0,0][1]
    print("quartic gradient, Hessian, basin bound, outside stationary point and trigger collision verified")


if __name__ == "__main__":
    main()
