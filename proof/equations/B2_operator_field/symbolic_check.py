import sympy as s

U = s.Matrix([[0,-1],[1,0]])
F = s.Matrix([[1,0],[0,2]])
assert (U*F).T*(U*F) == F.T*F == s.diag(1,4)
permuted = s.diag(4,1)
assert permuted.charpoly().all_coeffs() == (F.T*F).charpoly().all_coeffs() and permuted != F.T*F
K = s.Matrix([[0,0],[1,0]])
P = s.diag(1,0)
x = s.Matrix([1,0])
assert ((s.eye(2)-P)*K*x).norm() == 1
assert P*K*x == s.zeros(2,1) and s.eye(2)*K*x == s.Matrix([0,1])
assert K*x == U[:,0]
C = s.Matrix([[1,1],[0,1]])
metric = C.inv().T*C.inv()
assert (C*F).T*metric*(C*F) == F.T*F and (C*F).T*C*F != F.T*F
print("Labelled Gram, change of metric, isospectral permutation, and dynamic support defect verified")
