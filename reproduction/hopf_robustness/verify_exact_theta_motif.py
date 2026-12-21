"""Exact SymPy check of the D=1, a=3, X=8 resource-clock interpolation."""
from __future__ import annotations

import sympy as sp

R, I, z, theta = sp.symbols("R I z theta", real=True)
a = sp.Integer(3)
X = sp.Integer(8)
w = sp.sqrt(X)
eta = R/a - z - R*z
F_native = sp.Matrix([
    -R - a*(X+1)*I + a*(a+1)*eta,
    -I + eta,
    -z + (a-1)*eta,
])
# In physical resource coordinates b=b_star-z with b_star=1/a, so
# 1 + theta*(a*b-1) = 1-theta*a*z.
F_theta = sp.Matrix([F_native[0], F_native[1], (1-theta*a*z)*F_native[2]])
variables = (R, I, z)
origin = {R: 0, I: 0, z: 0}
A = F_native.jacobian(variables).subs(origin)

# Exact right eigenvector at +i*sqrt(X), normalized below to unit Euclidean norm.
q0 = sp.Matrix([1,
    (a-sp.I*w)/(a*(X+a**2)),
    (a-1)*(a-sp.I*w)/(a*(X+a**2))])
qnorm2 = sp.factor(sum(sp.conjugate(v)*v for v in q0))
q = q0/sp.sqrt(qnorm2)
left = (A.T-sp.I*w*sp.eye(3)).nullspace()[0].T
left = sp.simplify(left/(left*q)[0])
qbar = sp.conjugate(q)


def tensors(field: sp.Matrix):
    H = [[[sp.diff(field[o], variables[i], variables[j]).subs(origin)
           for j in range(3)] for i in range(3)] for o in range(3)]
    T = [[[[sp.diff(field[o], variables[i], variables[j], variables[k]).subs(origin)
            for k in range(3)] for j in range(3)] for i in range(3)] for o in range(3)]
    return H, T


def B(H, u, v):
    return sp.Matrix([sum(H[o][i][j]*u[i]*v[j] for i in range(3) for j in range(3))
                      for o in range(3)])


def C(T, u, v, r):
    return sp.Matrix([sum(T[o][i][j][k]*u[i]*v[j]*r[k]
                          for i in range(3) for j in range(3) for k in range(3))
                      for o in range(3)])


def l1(field: sp.Matrix):
    H,T=tensors(field)
    b20=B(H,q,q)
    b11=B(H,q,qbar)
    h11=A.inv()*b11
    h20=(2*sp.I*w*sp.eye(3)-A).inv()*b20
    g21=C(T,q,q,qbar)-2*B(H,q,h11)+B(H,qbar,h20)
    return sp.factor(sp.cancel(sp.re((left*g21)[0])/(2*w)))


l1_theta = l1(F_theta)
l1_native = sp.factor(l1_theta.subs(theta, 0))
l1_fixed = sp.factor(l1_theta.subs(theta, 1))
ratio = sp.factor(sp.cancel(l1_theta/(-l1_native)))
expected_ratio = (272*theta**2-110*theta-99)/99
assert sp.simplify(ratio-expected_ratio) == 0, (ratio, expected_ratio)
theta_star = sp.solve(sp.Eq(ratio, 0), theta)
positive_root = sp.simplify((55+sp.sqrt(29953))/272)
assert sp.simplify(ratio.subs(theta, positive_root)) == 0
Nnorm = a**4+a**2*X+a**2-2*a+2
expected_native = a**3*(a-1)**2*(2*a+1-X)/(2*X**sp.Rational(3,2)*Nnorm)
Pfixed = -(2*a+1)*X**2+(4*a**2+9*a-1)*X+a*(a+2)
expected_fixed = a**2*(a-1)**2*Pfixed/(2*X**sp.Rational(3,2)*(4*X+1)*Nnorm)
assert sp.simplify(l1_native-expected_native) == 0
assert sp.simplify(l1_fixed-expected_fixed) == 0

print("l1_native =", l1_native)
print("l1_fixed =", l1_fixed)
print("l1(theta)/(-l1_native) =", ratio)
print("theta roots =", [sp.simplify(r) for r in theta_star])
print("theta_star in [0,1] =", positive_root)
