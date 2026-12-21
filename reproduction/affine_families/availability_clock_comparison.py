"""Independent exact-jet comparison of three matched resource clocks.

Run from the paper folder with Python, SymPy, and NumPy installed:
    python reproduction/affine_families/availability_clock_comparison.py

The three vector fields are native release-dependent dynamics, the reciprocal
coordinate filter (multiplier 1-a*z), and the physically normalized
availability filter (multiplier a/(a+(a-1)*R)).  All share the same static map
and Jacobian at the calibrated equilibrium.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eig

OUT = Path(__file__).resolve().parent
R, I, z = sp.symbols("R I z", real=True)
VARS = (R, I, z)
ORIGIN = {R: 0, I: 0, z: 0}


def family(a: sp.Expr, D: sp.Expr, X: sp.Expr):
    h = 1 + (a - 1) * (D - 1) ** 2 / (1 + X)
    p = a + 2 * D - h
    Q = (X + D**2) * (X + a - (a - 1) * D) / (1 + X)
    w, g = a * p / D, a * Q / D**2
    eta = R / a - z - R * z
    native = sp.Matrix([
        -D * R - D * g * I + D * w * eta,
        -D * I + D * eta,
        -z + (a - 1) * eta,
    ])
    reciprocal = sp.Matrix([native[0], native[1], (1 - a * z) * native[2]])
    availability = sp.Matrix([
        native[0], native[1], a * native[2] / (a + (a - 1) * R)
    ])
    return native, reciprocal, availability, {"a": a, "D": D, "X": X, "h": h, "w": w, "g": g}


def numeric_l1(field: sp.Matrix):
    A_sp = field.jacobian(VARS).subs(ORIGIN)
    B_sp = [[[sp.diff(field[o], VARS[i], VARS[j]).subs(ORIGIN)
              for j in range(3)] for i in range(3)] for o in range(3)]
    C_sp = [[[[sp.diff(field[o], VARS[i], VARS[j], VARS[k]).subs(ORIGIN)
               for k in range(3)] for j in range(3)] for i in range(3)] for o in range(3)]
    A = np.asarray(A_sp, dtype=float)
    B = np.asarray(B_sp, dtype=float)
    C = np.asarray(C_sp, dtype=float)
    values, right = eig(A.astype(complex))
    k = int(np.argmax(values.imag))
    lam = values[k]
    q = right[:, k] / np.linalg.norm(right[:, k])
    left_values, left = eig(A.T.astype(complex))
    ell = left[:, int(np.argmin(np.abs(left_values - lam)))]
    ell = ell / np.dot(ell, q)
    w = float(lam.imag)

    def b(x, y): return np.einsum("oij,i,j->o", B, x, y)
    def c(x, y, z_): return np.einsum("oijk,i,j,k->o", C, x, y, z_)

    h0 = np.linalg.solve(A.astype(complex), b(q, np.conjugate(q)))
    h2 = np.linalg.solve(2j * w * np.eye(3) - A, b(q, q))
    G = c(q, q, np.conjugate(q)) - 2 * b(q, h0) + b(np.conjugate(q), h2)
    value = float(np.real(np.dot(ell, G)) / (2 * w))
    return A, value, float(np.linalg.norm(q)), w


def logistic_values():
    # Exact cubic jet from the centered logistic witness p=0.1, s=10/9.
    p, s = sp.Rational(1, 10), sp.Rational(10, 9)
    c2, c3 = s * (1 - 2 * p), s**2 * (1 - 6 * p * (1 - p))
    eta = R / 2 - z - R * z
    def phi(x): return x + c2 * x**2 / 2 + c3 * x**3 / 6
    native = sp.Matrix([-R + phi(6 * eta - 4 * I), -I + phi(eta), -z + eta])
    reciprocal = sp.Matrix([native[0], native[1], (1 - 2*z) * native[2]])
    # Here a=2 and normalized rate deviation has physical multiplier 2/(2+R).
    availability = sp.Matrix([native[0], native[1], 2 * native[2] / (2 + R)])
    result = {}
    A0 = None
    exact_targets = {"native": -sp.Rational(194, 1485),
                     "reciprocal_fixed": sp.Rational(14, 135),
                     "availability_fixed": sp.Rational(2371, 5940)}
    for name, f in (("native", native), ("reciprocal_fixed", reciprocal), ("availability_fixed", availability)):
        A, value, qnorm, omega = numeric_l1(f)
        assert abs(value - float(exact_targets[name])) < 2e-12
        if A0 is None: A0 = A
        else: assert np.array_equal(A, A0)
        result[name] = {"l1_exact_target": str(exact_targets[name]), "l1_tensor_evaluation": value,
                        "q_norm": qnorm, "omega": omega,
                        "jacobian_max_abs_difference": float(np.max(np.abs(A - A0)))}
    return result


def main():
    cases = []
    for D, X in ((sp.Integer(20), sp.Integer(8000)), (sp.Integer(1), sp.Integer(8))):
        fields = family(sp.Integer(3), D, X)
        names = ("native", "reciprocal_fixed", "availability_fixed")
        A0 = None
        coeff = {}
        for name, field in zip(names, fields[:3]):
            A, value, qnorm, omega = numeric_l1(field)
            if A0 is None: A0 = A
            else: assert np.array_equal(A, A0)
            coeff[name] = {"l1": value, "q_norm": qnorm, "omega": omega,
                           "jacobian_max_abs_difference": float(np.max(np.abs(A - A0)))}
        cases.append({"a": 3, "D": int(D), "X": int(X), "frequency_squared": float(X), "clocks": coeff})

    expected = (
        (2.1747322009738525e-05, -2.8464143456265598e-05, 0.5696709802824456),
        (-0.015104337889269598, 0.009611851384080468, 0.8626424715726859),
    )
    for case, targets in zip(cases, expected):
        observed = tuple(case["clocks"][k]["l1"] for k in ("native", "reciprocal_fixed", "availability_fixed"))
        assert all(abs(x-y) < 2e-12 * max(1.0, abs(y)) for x, y in zip(observed, targets))

    # Same static availability map and same local Jacobian follow directly from
    # the row multiplier being one at R=0, b=b*; record exact symbolic checks.
    a, r = sp.symbols("a r", positive=True)
    b_eq = 1 / (1 + (a - 1) * (1 + r))
    denominator = sp.factor(1 + (a - 1) * (1 + r))
    assert sp.simplify(denominator - (a + (a - 1) * r)) == 0
    b_eq_general = 1 / (1 + (a - 1) * (1 + r))
    assert sp.simplify((1 + (a - 1) * (1 + r)) * b_eq_general - 1) == 0
    # The normalized filter field is a/(1+kappa*r) times native b dynamics.
    # In affine rate deviations r=R, its multiplier is exactly the denominator above.
    logistic = logistic_values()

    # Canonical radial coefficients from the exact invariant-plane reduction.
    av, xv = sp.Integer(3), sp.Integer(8)
    L_native = av * (av - 1)**2 * (2*av + 1 - xv) / (8*xv*(xv+av**2))
    P = -(2*av+1)*xv**2 + (4*av**2+9*av-1)*xv + av*(av+2)
    L_reciprocal = (av-1)**2 * P / (8*xv*(xv+av**2)*(4*xv+1))
    L_both = av * (av - 1)**2 * (av + 1) / (8*xv*(xv+av**2))
    result = {
        "status": "exact symbolic field construction and unit-q tensor calculations completed",
        "availability_filter": "tau_rec * b_dot = a_star * (b_eq(r)-b)",
        "equivalent_native_row_multiplier": "a_star/(1+kappa*r)",
        "affine_family_rate_denominator": "1+kappa*r = a+(a-1)*R when r=r_star*(1+R), a=1+kappa*r_star",
        "static_map": "b_eq(r)=1/(1+kappa*r), shared by all three clocks",
        "common_jacobian_max_difference": "each arm's directly differentiated Jacobian is asserted exactly equal as a floating-point matrix at the stated rational operating point; all recorded differences are zero",
        "affine_cases": cases,
        "logistic_case_a2_D1_X1": {"a": 2, "D": 1, "X": 1, "clocks": logistic},
        "invariant_plane_control_at_a3_D1_X8": {
            "native_radial_cubic": str(sp.factor(L_native)),
            "reciprocal_fixed_radial_cubic": str(sp.factor(L_reciprocal)),
            "both_row_invariant_preserving_control": str(sp.factor(L_both)),
            "control_multiplier": "1-a*z applied to both I and resource rows",
            "normalization": "shared canonical center-plane coordinates from D=1 audit",
        },
        "method": "SymPy differentiates the complete rational or cubic-jet vector fields through order three; NumPy evaluates the standard Kuznetsov tensor formula with unit-Euclidean q and p^T q=1.",
    }
    path = OUT / "availability_clock_comparison.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
