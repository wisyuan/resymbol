"""Exact finite polynomial and periodic flow checks."""
import sympy as s

A, B = s.Matrix([[0,1],[0,0]]), s.Matrix([[0,0],[1,0]])
t = s.symbols("t")
I = s.eye(2)
comm = A*B-B*A
X = t*(A+B)+t**2*comm/2
gap = (I+t*A)*(I+t*B)-(I+X+X**2/2)
assert all(s.expand(v).coeff(t,k) == 0 for v in gap for k in range(3))
assert comm != s.zeros(2)
P = s.Matrix([[1,2],[1,3]])
U, V = I+A, I+B
assert (P*V*P.inv())*(P*U*P.inv()) == P*(V*U)*P.inv()
G = s.Matrix([[0,-2*s.pi],[2*s.pi,0]])
assert G != s.zeros(2) and G.exp() == I
J, K = s.diag(2,3), s.diag(3,2)
assert J.charpoly().all_coeffs() == K.charpoly().all_coeffs()
assert (J*J).trace() == 13 and (J*K).trace() == 12
print("BCH second order; common gauge; periodic alias; single spectra versus mixed traces 13,12")
