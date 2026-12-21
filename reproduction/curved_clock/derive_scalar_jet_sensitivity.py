"""Derive which activation derivatives move the two scalar-clock l1 values."""
from __future__ import annotations

import json
from pathlib import Path
import sympy as sp

OUT = Path(__file__).resolve().parent
p, c2, c3 = sp.symbols("p c2 c3", positive=True, real=True)
u, v, mu = sp.symbols("u v mu", real=True)
R, b = p + u, sp.Rational(1, 2) + v
J = sp.Rational(10, 3) / (p * (1 - p))
x = J * (R * b - p / 2)
# Arbitrary local activation 3-jet: value p and slope p(1-p) are fixed.
f = p + p * (1 - p) * x + c2 * x**2 / 2 + c3 * x**3 / 6
rate = 3 * (f - R)
Nres = (1 - (1 + R / p) * b) / mu
Rres = 2 * b * (1 - (1 + R / p) * b) / mu
Ares = 2 * (1 - (1 + R / p) * b) / ((1 + R / p) * mu)
fields = (sp.Matrix([rate, Nres]), sp.Matrix([rate, Rres]), sp.Matrix([rate, Ares]))
vars_ = (u, v)
origin = {u: 0, v: 0, mu: 1}


def l1(field):
    A = field.jacobian(vars_).subs(origin)
    B = [[[sp.diff(field[o], vars_[i], vars_[j]).subs(origin)
           for j in range(2)] for i in range(2)] for o in range(2)]
    C = [[[[sp.diff(field[o], vars_[i], vars_[j], vars_[k]).subs(origin)
            for k in range(2)] for j in range(2)] for i in range(2)] for o in range(2)]
    q0 = (A - sp.I * sp.eye(2)).nullspace()[0]
    q = sp.simplify(q0 / sp.sqrt(sum(sp.conjugate(t) * t for t in q0)))
    ell = (A.T - sp.I * sp.eye(2)).nullspace()[0].T
    ell = sp.simplify(ell / (ell * q)[0])
    qb = sp.conjugate(q)
    def Bop(a, b):
        return sp.Matrix([sum(B[o][i][j] * a[i] * b[j]
                               for i in range(2) for j in range(2)) for o in range(2)])
    def Cop(a, b, c):
        return sp.Matrix([sum(C[o][i][j][k] * a[i] * b[j] * c[k]
                               for i in range(2) for j in range(2) for k in range(2))
                          for o in range(2)])
    h0 = A.inv() * Bop(q, qb)
    h2 = (2 * sp.I * sp.eye(2) - A).inv() * Bop(q, q)
    G = Cop(q, q, qb) - 2 * Bop(q, h0) + Bop(qb, h2)
    return sp.factor(sp.re((ell * G)[0]) / 2)


native_l1, reciprocal_l1, availability_l1 = (l1(field) for field in fields)
delta_reciprocal = sp.factor(reciprocal_l1 - native_l1)
delta_availability = sp.factor(availability_l1 - native_l1)
# The cubic activation derivative contributes equally to all matched-J clocks.
assert sp.simplify(sp.diff(delta_reciprocal, c3)) == 0
assert sp.simplify(sp.diff(delta_availability, c3)) == 0

# Logistic probability-link derivatives for the model family.
logistic_c2 = p * (1 - p) * (1 - 2 * p)
logistic_c3 = p * (1 - p) * (1 - 6 * p * (1 - p))
assert sp.simplify(native_l1.subs({c2: logistic_c2, c3: logistic_c3}) -
                   20 * (151 * p**2 - 82 * p + 6) / (9 * (1-p)**2 * (1+20*p**2))) == 0
assert sp.simplify(reciprocal_l1.subs({c2: logistic_c2, c3: logistic_c3}) -
                   20 * (172 * p**2 - 109 * p + 12) / (9 * (1-p)**2 * (1+20*p**2))) == 0
assert sp.simplify(availability_l1.subs({c2: logistic_c2, c3: logistic_c3}) -
                   25 * (152 * p**2 - 107 * p + 15) / (9 * (1-p)**2 * (1+20*p**2))) == 0

result = {
    "status": "symbolic sensitivity identities verified",
    "activation_jet": "f(0)=p, f'(0)=p(1-p), f''(0)=c2, f'''(0)=c3",
    "gain": "J=10/(3p(1-p)) held fixed so A is independent of c2,c3",
    "native_l1_general_jet": str(native_l1),
    "reciprocal_fixed_l1_general_jet": str(reciprocal_l1),
    "availability_fixed_l1_general_jet": str(availability_l1),
    "reciprocal_fixed_minus_native_general_jet": str(delta_reciprocal),
    "availability_fixed_minus_native_general_jet": str(delta_availability),
    "third_derivative_sensitivity_native": str(sp.factor(sp.diff(native_l1, c3))),
    "third_derivative_sensitivity_reciprocal_fixed": str(sp.factor(sp.diff(reciprocal_l1, c3))),
    "third_derivative_sensitivity_availability_fixed": str(sp.factor(sp.diff(availability_l1, c3))),
    "third_derivative_sensitivity_reciprocal_difference": str(sp.factor(sp.diff(delta_reciprocal, c3))),
    "third_derivative_sensitivity_availability_difference": str(sp.factor(sp.diff(delta_availability, c3))),
    "second_derivative_sensitivity_native": str(sp.factor(sp.diff(native_l1, c2))),
    "second_derivative_sensitivity_reciprocal_fixed": str(sp.factor(sp.diff(reciprocal_l1, c2))),
    "second_derivative_sensitivity_availability_fixed": str(sp.factor(sp.diff(availability_l1, c2))),
    "second_derivative_sensitivity_reciprocal_difference": str(sp.factor(sp.diff(delta_reciprocal, c2))),
    "second_derivative_sensitivity_availability_difference": str(sp.factor(sp.diff(delta_availability, c2))),
    "logistic_substitution": {
        "c2": str(logistic_c2), "c3": str(logistic_c3),
        "l1_native": str(sp.factor(native_l1.subs({c2: logistic_c2, c3: logistic_c3}))),
        "l1_reciprocal_fixed": str(sp.factor(reciprocal_l1.subs({c2: logistic_c2, c3: logistic_c3}))),
        "l1_availability_fixed": str(sp.factor(availability_l1.subs({c2: logistic_c2, c3: logistic_c3}))),
    },
    "scope": "The common c3 term cancels in each matched-clock l1 difference. It shifts all absolute coefficients; clock-dependent separation is governed by lower-order tensors, including f''.",
}
(OUT / "scalar_jet_sensitivity_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
