"""Bounded 2x2 reciprocal-clock calculation at the two Cortes et al. (2013) Hopfs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eig
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

# Cortes et al. (2013), Table S1/Fig. 2. Time is represented in t_hat=t/tau,
# so the E row has unit time scale and resource rows carry tau in seconds.
alpha, tau, J, tauD, U, tauF = 1.5, 0.013, 3.07, 0.2, 0.3, 1.5
arms = {
    "native": (False, False),
    "depression_fixed": (True, False),
    "facilitation_fixed": (False, True),
    "both_fixed": (True, True),
}

E, x, u = sp.symbols("E x u", real=True)
es, xs, us = (E, x, u)
sig = lambda z: 1 / (1 + sp.exp(-z))
softplus = lambda z: alpha * sp.log(1 + sp.exp(z / alpha))


def resources(e):
    uu = U * (1 + tauF * e) / (1 + U * tauF * e)
    xx = 1 / (1 + tauD * uu * e)
    return xx, uu


def input_at(e):
    xx, uu = resources(e)
    # Inverse of E=alpha*log(1+exp((JuxE+I0)/alpha)).
    return alpha * np.log(np.expm1(e / alpha)) - J * uu * xx * e


def point_at(e, i0):
    xx, uu = resources(e)
    return np.array([e, xx, uu], float)


def arm_field(clock_d, clock_f, e0, x0, u0, i0):
    kd = 1 / x0
    kf = (1 - U) / (1 - u0)
    base_x = (1 - x) / tauD - u * E * x
    base_u = U * E * (1 - u) - (u - U) / tauF
    row_x = (x / x0) * base_x if clock_d else base_x
    row_u = ((1 - u) / (1 - u0)) * base_u if clock_f else base_u
    return sp.Matrix([
        -E + softplus((J * u * x * E + i0) / 1),
        tau * row_x,
        tau * row_u,
    ]), kd, kf


def tensors(field, point):
    vs = (E, x, u)
    sub = dict(zip(vs, point))
    fs = list(field)
    jac = sp.Matrix(fs).jacobian(vs)
    hess = [[ [sp.diff(fs[i], vs[j], vs[k]) for k in range(3)]
              for j in range(3)] for i in range(3)]
    third = [[[[sp.diff(fs[i], vs[j], vs[k], vs[l]) for l in range(3)]
               for k in range(3)] for j in range(3)] for i in range(3)]
    Jf = np.asarray(sp.lambdify((), jac.subs(sub), "numpy")(), float)
    B = np.asarray(sp.lambdify((), sp.Array(hess).subs(sub), "numpy")(), float)
    C = np.asarray(sp.lambdify((), sp.Array(third).subs(sub), "numpy")(), float)
    f = np.asarray(sp.lambdify((), sp.Matrix(fs).subs(sub), "numpy")(), float).reshape(3)
    return Jf, B, C, f


def Bact(T, a, b): return np.einsum("ijk,j,k->i", T, a, b)
def Cact(T, a, b, c): return np.einsum("ijkl,j,k,l->i", T, a, b, c)


def modes(A):
    vals, vecs = eig(A)
    positive = [i for i, z in enumerate(vals) if z.imag > 0]
    ix = min(positive, key=lambda i: abs(vals[i].real) + abs(vals[i].imag - min(abs(z.imag) for z in vals if z.imag > 0)))
    lam = vals[ix]
    q = vecs[:, ix]
    q *= np.exp(-1j * np.angle(q[np.argmax(np.abs(q))]))
    q /= np.linalg.norm(q)
    pvals, pvecs = eig(A.T)
    ip = int(np.argmin(np.abs(pvals + lam)))
    p = pvecs[:, ip]
    p *= np.conj(1 / np.vdot(p, q))
    return float(lam.imag), q, p, vals


def cubic(A, B, C, omega, q, p):
    r20 = np.linalg.solve(A, Bact(B, q, np.conj(q)))
    r21 = np.linalg.solve(2j * omega * np.eye(3) - A, Bact(B, q, q))
    G = np.vdot(p, Cact(C, q, q, np.conj(q))
                - 2 * Bact(B, q, r20)
                + Bact(B, np.conj(q), r21))
    return float(G.real / (2 * omega)), complex(G)


def directional_derivative_checks(field, point, B, C):
    vs = (E, x, u)
    subkeys = vs
    fs = list(field)
    Jexpr = sp.Matrix(fs).jacobian(vs)
    Hex = [[[sp.diff(fs[i], vs[j], vs[k]) for k in range(3)]
            for j in range(3)] for i in range(3)]
    ff = sp.lambdify(vs, sp.Matrix(fs), "numpy")
    jf = sp.lambdify(vs, Jexpr, "numpy")
    hf = sp.lambdify(vs, sp.Array(Hex), "numpy")
    p0 = np.asarray(point, float)
    Jfd = np.column_stack([(np.asarray(ff(*(p0+1e-6*np.eye(3)[j])),float).reshape(3)
                            - np.asarray(ff(*(p0-1e-6*np.eye(3)[j])),float).reshape(3))/(2e-6)
                           for j in range(3)])
    J0 = np.asarray(jf(*p0), float)
    v, w, z = (np.array(t, float) for t in ((0.31,-0.47,0.82),(-0.22,0.71,0.38),(0.63,0.17,-0.29)))
    h = 2e-5
    Bfd = (np.asarray(jf(*(p0+h*v)),float)@w-np.asarray(jf(*(p0-h*v)),float)@w)/(2*h)
    Cfd = (Bact(np.asarray(hf(*(p0+h*z)),float),v,w)-Bact(np.asarray(hf(*(p0-h*z)),float),v,w))/(2*h)
    return {"jacobian_centered_fd_max_abs": float(np.max(np.abs(Jfd-J0))),
            "B_directional_relative_error": float(np.linalg.norm(Bact(B,v,w)-Bfd)/max(1,np.linalg.norm(Bfd))),
            "C_directional_relative_error": float(np.linalg.norm(Cact(C,v,w,z)-Cfd)/max(1,np.linalg.norm(Cfd)))}


def locate_all_equilibria(i0):
    grid = np.geomspace(1e-7, 120.0, 5000)
    vals = [input_at(e) - i0 for e in grid]
    roots = []
    for lo, hi, flo, fhi in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if flo * fhi < 0:
            root = brentq(lambda z: input_at(z) - i0, lo, hi, xtol=1e-13)
            if not roots or abs(root - roots[-1]) > 1e-8:
                roots.append(root)
    return roots


def root_for_hopf(e_lo, e_hi):
    I0sym = sp.symbols("I0", real=True)
    A_native = sp.Matrix(arm_field(False, False, 1.0, 1.0, U, I0sym)[0]).jacobian((E, x, u))
    Afun = sp.lambdify((E, x, u, I0sym), A_native, "numpy")
    def h2(e):
        i0 = input_at(e)
        P = point_at(e, i0)
        A = np.asarray(Afun(*P, i0), float)
        a2 = -np.trace(A)
        a1 = sum(np.linalg.det(A[np.ix_(ix, ix)]) for ix in ((0, 1), (0, 2), (1, 2)))
        a0 = -np.linalg.det(A)
        return a2 * a1 - a0
    er = brentq(h2, e_lo, e_hi, xtol=1e-13)
    return er, input_at(er)


def point_result(name, e, i0, expected):
    pt = point_at(e, i0)
    x0, u0 = pt[1], pt[2]
    fields = {}
    derivs = {}
    for arm, (cd, cf) in arms.items():
        f, kd, kf = arm_field(cd, cf, e, x0, u0, i0)
        A, B, C, fv = tensors(f, pt)
        fields[arm] = (f, A, B, C, fv)
        derivs[arm] = {"A": A, "B": B, "C": C, "equilibrium_rhs": fv,
                       "depression_clock_k": kd, "facilitation_clock_k": kf}
    fd_checks = {arm: directional_derivative_checks(item[0], pt, item[2], item[3])
                 for arm, item in fields.items()}
    A0 = derivs["native"]["A"]
    jac_diff = max(float(np.max(np.abs(v["A"] - A0))) for v in derivs.values())
    omega, q, p, eigvals = modes(A0)
    mode_checks = {"right_residual": float(np.linalg.norm(A0@q-1j*omega*q)),
                   "left_residual": float(np.linalg.norm(A0.T@p+1j*omega*p)),
                   "p_conjugate_q_minus_1": [float(np.vdot(p,q).real-1), float(np.vdot(p,q).imag)]}
    arm_rows = {}
    cubics = {}
    for arm, (f, A, B, C, _) in fields.items():
        l1, G = cubic(A, B, C, omega, q, p)
        cubics[arm] = (l1, G, B, C)
        # Crossing slope under the source I0 continuation, using a centered
        # derivative of the analytic Jacobian along the equilibrium branch.
        def lambda_at_E(ee):
            # Parameterize equilibria directly by E; I0(E) may be multivalued.
            i1 = input_at(ee)
            p1 = point_at(ee, i1)
            ff, _, _ = arm_field(*arms[arm], e, x0, u0, i1)
            Aj, _, _, _ = tensors(ff, p1)
            ev = np.linalg.eigvals(Aj)
            return min((z for z in ev if z.imag > 0), key=lambda z: abs(z.imag - omega))
        def crossing_slope(h):
            dlam_dE = (lambda_at_E(e+h).real - lambda_at_E(e-h).real)/(2*h)
            dI_dE = (input_at(e+h) - input_at(e-h))/(2*h)
            return dlam_dE/dI_dE, dI_dE
        alphaI, dI_dE = crossing_slope(2e-4)
        alphaI_coarse, _ = crossing_slope(4e-4)
        arm_rows[arm] = {"l1_per_dimensionless_time_norm": l1,
                         "ReG": G.real, "ImG": G.imag,
                         "crossing_slope_dReLambda_dI0_per_t_hat_per_Hz": float(alphaI),
                         "crossing_slope_dReLambda_dI0_per_second_per_Hz": float(alphaI/tau),
                         "crossing_slope_refinement_abs_difference": float(abs(alphaI-alphaI_coarse)),
                         "dI0_dE_Hz_per_Hz": float(dI_dE),
                         "third_eigenvalue": float(min(eigvals, key=lambda z: abs(z.imag)).real)}

    # Verify the clock correction tensors independently from direct symbolic tensors.
    # Use direct differences, then compare with explicit row-product formulas.
    nativeB, nativeC = cubics["native"][2:]
    deltas = {}
    for dimension, fixed_arm, row, scale in (
        ("depression", "depression_fixed", 1, tau),
        ("facilitation", "facilitation_fixed", 2, tau),
    ):
        dB_direct = cubics[fixed_arm][2] - nativeB
        dC_direct = cubics[fixed_arm][3] - nativeC
        # Multiplier derivatives m'(x)=1/xH and m'(u)=-1/(1-uH).
        dm = 1 / x0 if dimension == "depression" else -1 / (1 - u0)
        rowA = A0[row].copy()
        dB_analytic = np.zeros_like(dB_direct)
        dC_analytic = np.zeros_like(dC_direct)
        for j in range(3):
            dB_analytic[row, j, row] += dm * rowA[j]
            dB_analytic[row, row, j] += dm * rowA[j]
        for j in range(3):
            for k in range(3):
                dC_analytic[row, j, k, row] += dm * nativeB[row, j, k]
                dC_analytic[row, j, row, k] += dm * nativeB[row, j, k]
                dC_analytic[row, row, j, k] += dm * nativeB[row, j, k]
        deltas[dimension] = {"direct_vs_formula_B_max_abs": float(np.max(np.abs(dB_direct-dB_analytic))),
                             "direct_vs_formula_C_max_abs": float(np.max(np.abs(dC_direct-dC_analytic))),
                             "deltaB_q_qbar_norm": float(np.linalg.norm(Bact(dB_direct, q, np.conj(q)))),
                             "delta_B": dB_direct, "delta_C": dC_direct}

    dBD, dCD = deltas["depression"]["delta_B"], deltas["depression"]["delta_C"]
    dBF, dCF = deltas["facilitation"]["delta_B"], deltas["facilitation"]["delta_C"]
    R2 = np.linalg.inv(2j * omega * np.eye(3) - A0)
    interaction_rhs = np.vdot(p, Bact(dBD, np.conj(q), R2 @ Bact(dBF, q, q))
                              + Bact(dBF, np.conj(q), R2 @ Bact(dBD, q, q))).real / (2 * omega)
    interaction_lhs = (arm_rows["both_fixed"]["l1_per_dimensionless_time_norm"]
                       - arm_rows["depression_fixed"]["l1_per_dimensionless_time_norm"]
                       - arm_rows["facilitation_fixed"]["l1_per_dimensionless_time_norm"]
                       + arm_rows["native"]["l1_per_dimensionless_time_norm"])

    # An alternative common orbit unfolding: tau_E -> mu*tau_E at fixed I0.
    # In t_hat=t/tau units only the E row is divided by mu; dA/dmu=-A_Erow.
    A_mu = np.zeros_like(A0)
    A_mu[0, :] = -A0[0, :]
    alpha_mu = float(np.vdot(p, A_mu @ q).real)
    roots = locate_all_equilibria(i0)
    positive = []
    for eroot in roots:
        proot = point_at(eroot, i0)
        froot, _, _ = arm_field(False, False, *proot, i0)
        Aroot, _, _, _ = tensors(froot, proot)
        positive.append({"E": eroot, "x": float(proot[1]), "u": float(proot[2]),
                         "eigenvalues_t_hat": [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(Aroot)]})

    all_eigs = np.linalg.eigvals(A0)
    return {
        "name": name, "source_reported_I0_Hz": expected,
        "refined_I0_Hz": float(i0), "difference_from_reported_Hz": float(i0-expected),
        "equilibrium": {"E_Hz": float(e), "x": float(x0), "u": float(u0), "interior_x_gt0_u_lt1": bool(x0 > 0 and u0 < 1)},
        "detected_positive_equilibrium_roots_at_I0": positive,
        "hopf_eigenvalues_per_t_hat": [[float(z.real), float(z.imag)] for z in all_eigs],
        "omega_per_t_hat": omega, "omega_rad_per_s": omega / tau,
        "period_seconds": float(2 * np.pi * tau / omega),
        "third_eigenvalue_per_t_hat": float(min(all_eigs, key=lambda z: abs(z.imag)).real),
        "jacobian_max_abs_difference_arms": jac_diff,
        "equilibrium_rhs_max_abs": max(float(np.max(np.abs(v["equilibrium_rhs"]))) for v in derivs.values()),
        "mode_checks": mode_checks,
        "finite_difference_derivative_checks": fd_checks,
        "clock_calibrations": {a: {"kD": float(d["depression_clock_k"]), "kF": float(d["facilitation_clock_k"])} for a,d in derivs.items()},
        "arms": arm_rows,
        "interaction_l1_factorial": {"direct": float(interaction_lhs), "resolvent_identity": float(interaction_rhs),
                                     "absolute_error": float(abs(interaction_lhs-interaction_rhs))},
        "tensor_correction_checks": {k: {kk: vv for kk,vv in v.items() if not kk.startswith("delta_")} for k,v in deltas.items()},
        "tauE_unfolding_fixed_I0": {"dReLambda_dmu_per_t_hat": alpha_mu, "per_second": alpha_mu/tau,
                                    "derivative_A_per_mu": A_mu.tolist()},
        "normal_form_rate_conversion": {"l1_invariant_under_time_rescaling": True,
                                        "omega_l1_per_second_equals_omega_l1_per_t_hat_over_tau": True},
    }


def main():
    # Root intervals identify the named source Hopf branches only.
    cases = [("higher_rate_Hopf", 7.18, 7.43, -1.15),
             ("lower_rate_Hopf", 3.5, 4.0, -1.84)]
    results = []
    for name, lo, hi, expected in cases:
        e, i0 = root_for_hopf(lo, hi)
        results.append(point_result(name, e, i0, expected))
    out = {"source": "Cortes et al. 2013 PNAS, Fig. 2/Table S1; primary full text and SI links in report.",
           "parameters": {"alpha": alpha, "tau_s": tau, "J": J, "tauD_s": tauD, "U": U, "tauF_s": tauF},
           "time_convention": "t_hat=t_physical/tau; E row is -E+g, resource rows multiplied by tau. Eigenvalues/frequencies in 1/t_hat; divide by tau for per-second units.",
           "equilibrium_root_note": "Detected roots are from a finite logarithmic-grid sign-change scan; this is not a certificate that tangencies or every positive root were found.",
           "arms": {k: {"depression_fixed": v[0], "facilitation_fixed": v[1]} for k,v in arms.items()},
           "hopfs": results}
    (OUT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(OUT / "results.json")


if __name__ == "__main__":
    main()
