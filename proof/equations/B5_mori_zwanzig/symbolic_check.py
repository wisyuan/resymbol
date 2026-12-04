"""Exact projected recurrences over rational matrices, including the n=0 noise term."""

import sympy as sp


def verify_identity(t,p,h,n):
    q = sp.eye(t.rows)-p
    assert p*p == p
    x = lambda i: p*t**i*h
    kernel = lambda j: p*t*(q*t)**j*q*t*p
    residual = p*t*(q*t)**n*q*h
    convolution = sum((kernel(j)*x(n-1-j) for j in range(n)),sp.zeros(t.rows,1))
    assert x(n+1) == p*t*p*x(n) + convolution + residual
    return convolution,residual


def main():
    t = sp.Matrix([[1,2,3],[0,1,2],[2,0,1]]) / 4
    p = sp.diag(1,0,0)
    h = sp.Matrix([2,-1,3])
    for n in range(7):
        conv,res = verify_identity(t,p,h,n)
        if n == 0:
            assert conv == sp.zeros(3,1) and res != sp.zeros(3,1)
        if n == 4:
            assert conv != sp.zeros(3,1) and res != sp.zeros(3,1)
    # PTQ=0 makes all unresolved coordinates invisible at the output.
    closed = sp.Matrix([[2,0,0],[1,3,1],[0,1,2]])
    for n in range(7):
        assert verify_identity(closed,p,h,n) == (sp.zeros(3,1),sp.zeros(3,1))
    rate = sp.symbols("rate")
    hidden = sp.Matrix([[0,1],[0,rate]])
    p = sp.diag(1,0)
    q = sp.eye(2)-p
    assert q*hidden*p == sp.zeros(2)
    for n in range(7):
        assert p*hidden*(q*hidden)**n*q*hidden*p == sp.zeros(2)
    signs = [sp.Matrix([0,s]) for s in (-1,1)]
    assert p*signs[0] == p*signs[1] and [(p*hidden*s)[0] for s in signs] == [-1,1]
    # Rank two, two geometric modes, with explicit zero-initialized convolution state.
    A = sp.diag(sp.Rational(1,2),sp.Rational(1,3))
    B,C = sp.Matrix([1,1]),sp.Matrix([[1,2]])
    kernel = lambda j: (C*A**j*B)[0]
    assert sp.Matrix([[kernel(i+j) for j in range(3)] for i in range(3)]).rank() == 2
    inputs = [3,1,-2,5,2,-1]
    m = sp.zeros(2,1)
    for n in range(7):
        assert (C*m)[0] == sum(kernel(j)*inputs[n-1-j] for j in range(n))
        if n<len(inputs):
            m = A*m+B*inputs[n]
    print("PASS seven exact MZ identities, hidden residual split, PTQ=0 and rank-two realization")


if __name__ == "__main__":
    main()
