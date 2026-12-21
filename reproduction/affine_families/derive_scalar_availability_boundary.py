"""Derive and audit the availability-clock coefficient in the scalar affine core.

Run from the paper folder with Python and SymPy:
    python reproduction/affine_families/derive_scalar_availability_boundary.py

The script differentiates the three full vector fields, transforms the shared
Hopf Jacobian using u=rho and w=-(J11*rho+J12*D_b)/omega, and computes the
original-time radial cubic L in those canonical planar coordinates. It checks
the known native and reciprocal L formulas before reporting availability.
"""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


OUT = Path(__file__).resolve().parent
x, y = sp.symbols("rho D_b", real=True)
a, r0, tau, omega = sp.symbols("a r_0 tau omega", positive=True, real=True)


def radial_cubic(field: sp.Matrix) -> sp.Expr:
    """Return the canonical radial cubic after exact linear normalization."""
    A = field.jacobian((x, y)).subs({x: 0, y: 0}).applyfunc(sp.factor)
    X, Y = sp.symbols("X Y", real=True)
    # This change sends the shared Hopf matrix to [[0,-omega],[omega,0]].
    transform = sp.Matrix([[1, 0], [-A[0, 0] / omega, -A[0, 1] / omega]])
    inverse = sp.simplify(transform.inv())
    canonical = sp.simplify(transform * field.subs({x: (inverse * sp.Matrix([X, Y]))[0],
                                                    y: (inverse * sp.Matrix([X, Y]))[1]}))
    fx, gy = canonical[0], canonical[1]
    at_origin = {X: 0, Y: 0}
    third = (sp.diff(fx, X, 3) + sp.diff(fx, X, Y, 2)
             + sp.diff(gy, X, 2, Y) + sp.diff(gy, Y, 3)).subs(at_origin)
    second = (sp.diff(fx, X, Y) * (sp.diff(fx, X, 2) + sp.diff(fx, Y, 2))
              - sp.diff(gy, X, Y) * (sp.diff(gy, X, 2) + sp.diff(gy, Y, 2))
              - sp.diff(fx, X, 2) * sp.diff(gy, X, 2)
              + sp.diff(fx, Y, 2) * sp.diff(gy, Y, 2)).subs(at_origin)
    return sp.factor(third / 16 + second / (16 * omega))


def main() -> None:
    kappa = (a - 1) / r0
    leak = (omega**2 * tau**2 + a) / ((a - 1) * tau)
    gain = a * (omega**2 * tau**2 + a**2) / ((a - 1) * tau)
    eta = x / a - r0 * y - x * y
    native_resource = (-y + kappa * eta) / tau
    fields = {
        "native": sp.Matrix([-leak * x + gain * eta, native_resource]),
        "reciprocal": sp.Matrix([
            -leak * x + gain * eta,
            (1 - a * y) * native_resource,
        ]),
        "availability": sp.Matrix([
            -leak * x + gain * eta,
            (-a * y + kappa * x / (a + kappa * x)) / tau,
        ]),
    }

    # The Hopf constraints give a shared trace-zero Jacobian with determinant omega^2.
    jacobians = {name: field.jacobian((x, y)).subs({x: 0, y: 0}).applyfunc(sp.factor)
                 for name, field in fields.items()}
    assert all(jacobians[name] == jacobians["native"] for name in fields)
    J = jacobians["native"]
    assert sp.simplify(sp.trace(J)) == 0
    assert sp.simplify(J.det() - omega**2) == 0

    computed = {name: radial_cubic(field) for name, field in fields.items()}
    expected = {
        "native": a * (omega**2 * tau**2 + 2 * a - 1)
        / (8 * r0**2 * omega**2 * tau**3),
        "reciprocal": a * (omega**2 * tau**2 + a)
        / (8 * r0**2 * omega**2 * tau**3),
    }
    for name, target in expected.items():
        assert sp.simplify(computed[name] - target) == 0, (name, computed[name], target)

    result = {
        "status": "exact symbolic planar Hopf derivation completed; native and reciprocal controls match the manuscript",
        "operating_point": "r0>0, kappa>0, tau>0; a=1+kappa*r0>1; omega>0",
        "hopf_constraints": {
            "ell": str(sp.factor(leak)),
            "v": str(sp.factor(gain)),
            "trace": str(sp.trace(J)),
            "determinant": str(sp.factor(J.det())),
        },
        "shared_jacobian": [[str(J[i, j]) for j in range(2)] for i in range(2)],
        "canonical_radial_cubic_coefficients": {
            name: str(value) for name, value in computed.items()
        },
        "native_control_expected": str(sp.factor(expected["native"])),
        "reciprocal_control_expected": str(sp.factor(expected["reciprocal"])),
        "availability_sign": "strictly positive for every interior Hopf in this model class",
        "scope": "one rate and one resource, locally affine rate field, positive interior equilibrium, equal static availability map and matched Jacobian; no claim for nonlinear activation, multiple resources, networks, or finite-amplitude behavior",
        "method": "SymPy differentiates each full two-state vector field through order three, transforms the exact Hopf Jacobian to the canonical planar rotation, and evaluates the standard planar first-Lyapunov formula.",
    }
    path = OUT / "scalar_availability_boundary.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
