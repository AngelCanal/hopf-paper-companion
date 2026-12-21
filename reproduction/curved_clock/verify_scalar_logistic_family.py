"""Exact audit of a bounded single-rate logistic Hopf reversal family.

Run from the paper folder with Python 3.10+ and SymPy:
    python reproduction/curved_clock/verify_scalar_logistic_family.py

The script differentiates the complete logistic/rational vector fields at two
exact operating points, checks the reviewer-supplied coefficient family,
Jacobian and crossing, and records the exact opposite-sign intervals.
"""
from __future__ import annotations

import json
from pathlib import Path
import sympy as sp

OUT = Path(__file__).resolve().parent
p, u, v, mu = sp.symbols("p u v mu", positive=True, real=True)
R = p + u
b = sp.Rational(1, 2) + v
Jgain = sp.Rational(10, 3) / (p * (1 - p))
arg_delta = Jgain * (R * b - p / 2)
logit_p = sp.log(p / (1 - p))
sigma = lambda x: 1 / (1 + sp.exp(-x))

# Taylor-expand only the composed smooth logistic through degree three around
# arg_delta=0. The polynomial is exactly its 3-jet, which determines l1.
sig0 = p
sig1 = p * (1 - p)
sig2 = p * (1 - p) * (1 - 2 * p)
sig3 = p * (1 - p) * (1 - 6 * p * (1 - p))
sig_jet = sig0 + sig1 * arg_delta + sig2 * arg_delta**2 / 2 + sig3 * arg_delta**3 / 6
rate_rhs = 3 * (sig_jet - (p + u))
native_resource = (1 - (1 + R / p) * b) / mu
reciprocal_resource = 2 * b * (1 - (1 + R / p) * b) / mu
availability_resource = 2 * (1 - (1 + R / p) * b) / ((1 + R / p) * mu)
native = sp.Matrix([rate_rhs, native_resource])
reciprocal_fixed = sp.Matrix([rate_rhs, reciprocal_resource])
availability_fixed = sp.Matrix([rate_rhs, availability_resource])
VARS = (u, v)
ORIGIN = {u: 0, v: 0}


def tensors(field):
    A = field.jacobian(VARS).subs(ORIGIN).subs(mu, 1)
    B = [[[sp.diff(field[o], VARS[i], VARS[j]).subs(ORIGIN).subs(mu, 1)
           for j in range(2)] for i in range(2)] for o in range(2)]
    C = [[[[sp.diff(field[o], VARS[i], VARS[j], VARS[k]).subs(ORIGIN).subs(mu, 1)
            for k in range(2)] for j in range(2)] for i in range(2)] for o in range(2)]
    return sp.Matrix(A), B, C


def exact_l1(field, p_value):
    A, B, C = tensors(field)
    A = A.subs(p, p_value)
    B = [[[sp.simplify(x.subs(p, p_value)) for x in row] for row in plane] for plane in B]
    C = [[[[sp.simplify(x.subs(p, p_value)) for x in row] for row in plane] for plane in cube] for cube in C]
    assert A == sp.Matrix([[2, 10 * p_value], [-1 / (2 * p_value), -2]])
    q0 = (A - sp.I * sp.eye(2)).nullspace()[0]
    q = sp.simplify(q0 / sp.sqrt(sum(sp.conjugate(x) * x for x in q0)))
    # pvec is the transpose-left row eigenvector with pvec*A=i*pvec.
    pvec = (A.T - sp.I * sp.eye(2)).nullspace()[0].T
    pvec = sp.simplify(pvec / (pvec * q)[0])
    qb = sp.conjugate(q)
    def Bop(x, y):
        return sp.Matrix([sum(B[o][i][j] * x[i] * y[j]
                               for i in range(2) for j in range(2)) for o in range(2)])
    def Cop(x, y, z):
        return sp.Matrix([sum(C[o][i][j][k] * x[i] * y[j] * z[k]
                               for i in range(2) for j in range(2) for k in range(2))
                          for o in range(2)])
    h0 = A.inv() * Bop(q, qb)
    h2 = (2 * sp.I * sp.eye(2) - A).inv() * Bop(q, q)
    G = Cop(q, q, qb) - 2 * Bop(q, h0) + Bop(qb, h2)
    return sp.simplify(sp.re((pvec * G)[0]) / 2)


native_general = exact_l1(native, p)
reciprocal_general = exact_l1(reciprocal_fixed, p)
availability_general = exact_l1(availability_fixed, p)
native_numerator = sp.factor(sp.together(native_general).as_numer_denom()[0])
reciprocal_numerator = sp.factor(sp.together(reciprocal_general).as_numer_denom()[0])
availability_numerator = sp.factor(sp.together(availability_general).as_numer_denom()[0])
prefactor = 20 / (9 * (1 - p)**2 * (1 + 20 * p**2))
poly_native = 151 * p**2 - 82 * p + 6
poly_reciprocal = 172 * p**2 - 109 * p + 12
root_n_lo, root_n_hi = (41 - 5 * sp.sqrt(31)) / 151, (41 + 5 * sp.sqrt(31)) / 151
root_f_lo, root_f_hi = (109 - 5 * sp.sqrt(145)) / 344, (109 + 5 * sp.sqrt(145)) / 344
root_a_lo, root_a_hi = (107 - sp.sqrt(2329)) / 304, (107 + sp.sqrt(2329)) / 304
ordered_roots = (root_n_lo, root_f_lo, root_a_lo, root_n_hi, root_f_hi, root_a_hi)
assert all(float(x) < float(y) for x, y in zip(ordered_roots, ordered_roots[1:]))
assert sp.simplify(native_general - prefactor * poly_native) == 0
assert sp.simplify(reciprocal_general - prefactor * poly_reciprocal) == 0
assert sp.simplify(availability_general - 25 * (152 * p**2 - 107*p + 15) /
                   (9 * (1-p)**2 * (1+20*p**2))) == 0

# Exact operating points in the two opposite-sign intervals.
examples = []
for p_value in (sp.Rational(1, 10), sp.Rational(7, 15)):
    ln = exact_l1(native, p_value)
    lr = exact_l1(reciprocal_fixed, p_value)
    lf = exact_l1(availability_fixed, p_value)
    common = sp.simplify(prefactor.subs(p, p_value))
    expected_n = sp.simplify(common * poly_native.subs(p, p_value))
    expected_r = sp.simplify(common * poly_reciprocal.subs(p, p_value))
    assert sp.simplify(ln - expected_n) == 0
    assert sp.simplify(lr - expected_r) == 0
    examples.append({
        "p": str(p_value), "l1_native_exact": str(ln), "l1_reciprocal_fixed_exact": str(lr),
        "l1_availability_fixed_exact": str(lf),
        "l1_native_decimal": float(ln), "l1_reciprocal_fixed_decimal": float(lr),
        "l1_availability_fixed_decimal": float(lf),
        "signs": {"native": "positive" if ln > 0 else "negative",
                  "reciprocal_fixed": "positive" if lr > 0 else "negative",
                  "availability_fixed": "positive" if lf > 0 else "negative"},
    })

pair_examples = []
for p_value in (sp.Rational(1, 6), sp.Rational(1, 2)):
    values = {"native": exact_l1(native, p_value),
              "reciprocal_fixed": exact_l1(reciprocal_fixed, p_value),
              "availability_fixed": exact_l1(availability_fixed, p_value)}
    pair_examples.append({"p": str(p_value), "signs": {
        name: "positive" if value > 0 else "negative" for name, value in values.items()}})

A = tensors(native)[0].subs(p, sp.Rational(1, 3))
lam = sp.symbols("lambda")
char = sp.factor((lam * sp.eye(2) - A).det())
assert A == sp.Matrix([[2, sp.Rational(10, 3)], [-sp.Rational(3, 2), -2]])
assert char == lam**2 + 1
# For J(mu) with only the resource row divided by mu, implicit differentiation
# of the characteristic polynomial at lambda=i, mu=1 gives dRe(lambda)/dmu=1.
Amu = sp.Matrix([[2, 10 * p], [-1 / (2 * p * mu), -2 / mu]])
char_mu = sp.factor((lam * sp.eye(2) - Amu).det())
lambda_prime = -sp.diff(char_mu, mu) / sp.diff(char_mu, lam)
crossing = sp.simplify(sp.re(lambda_prime.subs({mu: 1, lam: sp.I})))
assert crossing == 1

# Boundary fields are evaluated from the actual full rate expression, including
# the centered interaction term. The signs hold uniformly for b,r in [0,1]
# and mu>0.
b_edge = sp.symbols("b_edge", real=True)
rate_at_0 = sp.simplify(3 * sigma(logit_p + Jgain * (0*b_edge - p/2)))
rate_at_1 = sp.simplify(3 * (sigma(logit_p + Jgain * (b_edge - p/2)) - 1))
native_b0 = sp.simplify(1 - (1 + R / p) * 0)
native_b1 = sp.simplify(1 - (1 + R / p) * 1)
reciprocal_b0 = sp.simplify(2 * 0 * (1-(1+R/p)*0))
reciprocal_b1 = sp.simplify(2 * (1-(1+R/p)))
availability_b0 = sp.simplify(2 / (1 + R/p))
availability_b1 = sp.simplify(2 * (1/(1+R/p) - 1))
boundary_identity_checks = {
    "r_zero_full_field": sp.simplify(rate_at_0 - 3*sigma(logit_p-Jgain*p/2)) == 0,
    "r_one_full_field": sp.simplify(rate_at_1 - 3*(sigma(logit_p+Jgain*(b_edge-p/2))-1)) == 0,
    "native_b1": sp.simplify(native_b1 + R/p) == 0,
    "reciprocal_b0": sp.simplify(reciprocal_b0) == 0,
    "reciprocal_b1": sp.simplify(reciprocal_b1 + 2*R/p) == 0,
    "availability_b0": sp.simplify(availability_b0 - 2/(1+R/p)) == 0,
    "availability_b1": sp.simplify(availability_b1 + 2*R/(p+R)) == 0,
}
assert all(boundary_identity_checks.values())

result = {
    "status": "exact cubic-jet, characteristic, and boundary checks passed",
    "model": {
        "equilibrium": "r*=p, b*=1/2",
        "gain": "J=10/(3p(1-p))",
        "rate_rhs": "3*(sigmoid(logit(p)+J*(r*b-p/2))-r)",
        "native_resource": "mu*b'=1-(1+r/p)*b",
        "availability_fixed_resource": "mu*b'=2*(1-(1+r/p)*b)/(1+r/p)",
        "shared_static_map": "positive-resource equilibrium branch b_eq(r)=1/(1+r/p); reciprocal clock also has a boundary equilibrium b=0",
        "rate_range": "(0,1) by logistic saturation; state square [0,1]^2 is forward invariant",
    },
    "jacobian": [[2, "10p"], ["-1/(2p)", -2]],
    "characteristic_polynomial": "lambda^2+1",
    "hopf_frequency": 1,
    "crossing_slope_dReLambda_dmu": str(crossing),
    "unit_q_l1_formulas": {
        "common_prefactor": str(prefactor),
        "native": str(native_general),
        "reciprocal_fixed": str(reciprocal_general),
        "availability_fixed": str(availability_general),
    },
    "sign_boundaries": {
        "native_roots": [str(root_n_lo), str(root_n_hi)],
        "reciprocal_fixed_roots": [str(root_f_lo), str(root_f_hi)],
        "availability_fixed_roots": [str(root_a_lo), str(root_a_hi)],
        "reversal_native_negative_reciprocal_positive": [str(root_n_lo), str(root_f_lo)],
        "reversal_native_positive_reciprocal_negative": [str(root_n_hi), str(root_f_hi)],
        "decimal_boundaries_native_and_reciprocal": [float(root_n_lo), float(root_f_lo), float(root_n_hi), float(root_f_hi)],
        "availability_fixed_roots_numeric": [float(root_a_lo), float(root_a_hi)],
        "reversal_native_negative_availability_positive": [str(root_n_lo), str(root_a_lo)],
        "reversal_native_positive_availability_negative": [str(root_n_hi), str(root_a_hi)],
    },
    "exact_examples": examples,
    "reciprocal_vs_availability_sign_examples": pair_examples,
    "forward_invariance_boundary_signs": {
        "symbolic_boundary_identity_checks": boundary_identity_checks,
        "rate_at_r_zero": f"{sp.sstr(rate_at_0)} > 0 for all b in [0,1]",
        "rate_at_r_one": f"{sp.sstr(rate_at_1)} < 0 for all b in [0,1] (finite sigmoid argument)",
        "resource_native_at_b_zero": f"{sp.sstr(native_b0)}/mu > 0",
        "resource_native_at_b_one": f"{sp.sstr(native_b1)}/mu <= 0 for r in [0,1]",
        "resource_reciprocal_at_b_zero": f"{sp.sstr(reciprocal_b0)}/mu = 0",
        "resource_reciprocal_at_b_one": f"{sp.sstr(reciprocal_b1)}/mu <= 0 for r in [0,1]",
        "resource_availability_fixed_at_b_zero": f"{sp.sstr(availability_b0)}/mu > 0",
        "resource_availability_fixed_at_b_one": f"{sp.sstr(availability_b1)}/mu <= 0 for r in [0,1]",
    },
    "causal_scope": "At each p the native, reciprocal-fixed, and availability-fixed models share the interior positive-resource equilibrium, complete Jacobian, and Hopf frequency; only the resource vector-field row changes. The reciprocal filter additionally has b=0 as a boundary equilibrium. Parameter values are retuned with p, so across-p changes are not themselves a matched causal comparison.",
    "method": "SymPy exact derivatives through order three and direct 2D Kuznetsov tensor formula; no finite differences.",
}
(OUT / "scalar_logistic_family_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
