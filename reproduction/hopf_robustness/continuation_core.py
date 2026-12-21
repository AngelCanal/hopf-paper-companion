"""Continue one frozen heterogeneous 24+24 EI/STD Hopf realization."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


OUT = Path(__file__).resolve().parent
# The ensemble driver supplies a frozen draw before calling construct().
REALIZATION = None
N = 24
ES = np.array([0.0, .025, .05, .075, .10, .125, .15, .175, .20])
MU_BOUNDS = (0.5, 2.0)
R0 = 0.25


def construct(e: float) -> dict[str, np.ndarray | float]:
    P = REALIZATION["P"]
    W = 12.0 * P * (1.0 + e * REALIZATION["xi_EE"])
    G = 27.0 * P * (1.0 + e * REALIZATION["xi_IE"])
    V = P * (1.0 + e * REALIZATION["xi_EI"])
    dE = 1.0 / (1.0 + e * REALIZATION["h_E"])
    dI = 1.0 / (1.0 + e * REALIZATION["h_I"])
    tau = 1.0 + e * REALIZATION["h_rec"]
    kappa = 8.0 * (1.0 + e * REALIZATION["h_kappa"])
    a = 1.0 + R0 * kappa
    b0 = 1.0 / a
    biasE = -0.05 - R0 * (W @ b0) + R0 * (G @ np.ones(N))
    biasI = -0.05 - R0 * (V @ b0)
    return {"e": e, "P": P, "W": W, "G": G, "V": V, "dE": dE,
            "dI": dI, "tau": tau, "kappa": kappa, "a": a, "b0": b0,
            "biasE": biasE, "biasI": biasI}


def rhs(x: np.ndarray, p: dict, mu: float, arm: str) -> np.ndarray:
    R, I, z = x[:N], x[N:2*N], x[2*N:]
    eta = R / p["a"] - z - R * z
    zdot_n = (-z + (p["a"] - 1.0) * eta) / (mu * p["tau"])
    zdot = zdot_n if arm == "native" else (1.0 - p["a"] * z) * zdot_n
    return np.concatenate([
        p["dE"] * (-R - p["G"] @ I + p["W"] @ eta),
        p["dI"] * (-I + p["V"] @ eta),
        zdot,
    ])


def jacobian(p: dict, mu: float) -> np.ndarray:
    a = p["a"]
    J = np.zeros((3*N, 3*N), dtype=float)
    sR, sI, sz = slice(0, N), slice(N, 2*N), slice(2*N, 3*N)
    J[sR, sR] = np.diag(p["dE"] * -1.0) + p["dE"][:, None] * p["W"] / a[None, :]
    J[sR, sI] = -p["dE"][:, None] * p["G"]
    J[sR, sz] = -p["dE"][:, None] * p["W"]
    J[sI, sR] = p["dI"][:, None] * p["V"] / a[None, :]
    J[sI, sI] = -np.diag(p["dI"])
    J[sI, sz] = -p["dI"][:, None] * p["V"]
    J[sz, sR] = ((a - 1.0) / (mu * p["tau"] * a))[:, None] * np.eye(N)
    J[sz, sz] = -np.diag(a / (mu * p["tau"]))
    return J


def tensor_actions(p: dict, mu: float, J: np.ndarray):
    a = p["a"]
    def split(x):
        return x[:N], x[N:2*N], x[2*N:]
    def bn(x, y):
        rx, _, zx = split(x)
        ry, _, zy = split(y)
        eta2 = -(rx * zy + ry * zx)
        return np.concatenate([
            p["dE"] * (p["W"] @ eta2),
            p["dI"] * (p["V"] @ eta2),
            (a - 1.0) * eta2 / (mu * p["tau"]),
        ])
    def bf(x, y):
        out = bn(x, y)
        _, _, zx = split(x)
        _, _, zy = split(y)
        out[2*N:] += -a * (zx * (J @ y)[2*N:] + zy * (J @ x)[2*N:])
        return out
    def cf_delta(x, y, z):
        _, _, zx = split(x)
        _, _, zy = split(y)
        _, _, zz = split(z)
        return np.concatenate([
            np.zeros(2*N, dtype=np.result_type(x, y, z)),
            -a * (zx * bn(y, z)[2*N:] + zy * bn(x, z)[2*N:]
                  + zz * bn(x, y)[2*N:]),
        ])
    return bn, bf, cf_delta


def direct_tensor_validation(p: dict, mu: float, J: np.ndarray,
                             q: np.ndarray, label: str) -> dict:
    """Mixed finite differences of the actual polynomial native/fixed RHS."""
    rng = np.random.default_rng(9017 if label == "base" else 19017)
    raw = rng.normal(size=(3, 3*N)) + 1j * rng.normal(size=(3, 3*N))
    x, y, z = raw / np.linalg.norm(raw, axis=1)[:, None]
    # Include the actual critical eigendirections in B validation as well.
    q1, q2 = q, np.conj(q)
    bn, bf, cf = tensor_actions(p, mu, J)
    h = 0.02
    def mixed2(arm, u, v):
        acc = np.zeros(3*N, dtype=complex)
        for su in (-1, 1):
            for sv in (-1, 1):
                acc += su*sv*rhs(h*(su*u+sv*v), p, mu, arm)
        return acc/(4*h*h)
    def mixed3(u, v, w):
        acc = np.zeros(3*N, dtype=complex)
        for su in (-1, 1):
            for sv in (-1, 1):
                for sw in (-1, 1):
                    acc += su*sv*sw*rhs(h*(su*u+sv*v+sw*w), p, mu, "fixed")
        return acc/(8*h**3)
    errors = {}
    for arm, analytic in (("native", bn), ("fixed", bf)):
        direct = mixed2(arm, x, y)
        errors[f"B_{arm}_random_relative"] = float(
            np.linalg.norm(direct-analytic(x,y))/max(1.0,np.linalg.norm(direct)))
    errors["B_native_critical_relative"] = float(
        np.linalg.norm(mixed2("native", q1, q2)-bn(q1,q2))
        / max(1.0,np.linalg.norm(mixed2("native", q1,q2))))
    errors["B_fixed_critical_relative"] = float(
        np.linalg.norm(mixed2("fixed", q1, q2)-bf(q1,q2))
        / max(1.0,np.linalg.norm(mixed2("fixed", q1,q2))))
    direct3 = mixed3(x,y,z)
    analytic3 = cf(x,y,z)
    errors["C_fixed_delta_random_relative"] = float(
        np.linalg.norm(direct3-analytic3)/max(1.0,np.linalg.norm(direct3)))
    if max(errors.values()) > 2e-8:
        raise AssertionError(f"{label} direct B/C finite-polynomial check failed: {errors}")
    return {"directions": "three deterministic complex unit directions; critical q/qbar additionally checked for B",
            "finite_difference_step": h, "relative_errors": errors}


def eigpair(J: np.ndarray, anchor_q: np.ndarray | None = None,
            anchor_lam: complex | None = None) -> tuple[complex, np.ndarray, float]:
    vals, vecs = np.linalg.eig(J)
    candidates = np.where(np.imag(vals) > 1e-8)[0]
    if not candidates.size:
        raise RuntimeError("No positive-imaginary eigenpair candidate")
    if anchor_q is None:
        ix = candidates[np.argmax(np.imag(vals[candidates]))]
        overlap = 1.0
    else:
        qn = vecs[:, candidates] / np.linalg.norm(vecs[:, candidates], axis=0)
        overlaps = np.abs(np.conj(anchor_q) @ qn)
        # The eigenvalue-distance term only resolves near-ties; overlap is primary.
        if anchor_lam is not None:
            distances = np.abs(vals[candidates] - anchor_lam)
            overlaps = overlaps - 1e-3 * distances / max(1.0, abs(anchor_lam))
        j = int(np.argmax(overlaps))
        ix = candidates[j]
        overlap = float(np.abs(np.vdot(anchor_q, vecs[:, ix] / np.linalg.norm(vecs[:, ix]))))
    lam = complex(vals[ix])
    q = vecs[:, ix]
    q = q / np.linalg.norm(q)
    return lam, q, overlap


def l1_coefficients(J: np.ndarray, lam: complex, q: np.ndarray,
                    bn, bf, cf) -> dict:
    omega = float(lam.imag)
    lv, lvec = np.linalg.eig(J.T.astype(complex))
    lp = lvec[:, int(np.argmin(np.abs(lv - lam)))]
    pair = np.dot(lp, q)
    lp = lp / pair
    if abs(np.dot(lp, q)-1) > 1e-9:
        raise AssertionError("left/right Hopf eigenvectors not normalized")
    eye = np.eye(J.shape[0], dtype=complex)
    def g21(B, C):
        h11 = np.linalg.solve(J.astype(complex), B(q, np.conj(q)))
        h20 = np.linalg.solve(2j*omega*eye-J, B(q,q))
        terms = C(q,q,np.conj(q))-2*B(q,h11)+B(np.conj(q),h20)
        return np.dot(lp, terms)
    gn = g21(bn, lambda *_: np.zeros(J.shape[0], dtype=complex))
    gf = g21(bf, cf)
    return {"omega": omega, "q_norm": float(np.linalg.norm(q)),
            "p_q_real": float(np.real(np.dot(lp,q))),
            "p_q_imag": float(np.imag(np.dot(lp,q))),
            "p_euclidean_norm": float(np.linalg.norm(lp)),
            "Re_G21_native": float(np.real(gn)), "Re_G21_fixed": float(np.real(gf)),
            "l1_native": float(np.real(gn)/(2*omega)),
            "l1_fixed": float(np.real(gf)/(2*omega)),
            "Re_G21_delta": float(np.real(gf-gn))}


def complex_step_jac(p: dict, mu: float, arm: str) -> np.ndarray:
    n = 3*N
    J = np.empty((n,n), dtype=float)
    h = 1e-30
    zero = np.zeros(n)
    for j in range(n):
        x = zero.astype(complex)
        x[j] = 1j*h
        J[:,j] = np.imag(rhs(x,p,mu,arm))/h
    return J


def checkpoint_metrics(p: dict, mu: float, previous_q: np.ndarray | None,
                       previous_lam: complex | None) -> tuple[dict, np.ndarray, complex]:
    J = jacobian(p,mu)
    lam,q,overlap = eigpair(J,previous_q,previous_lam)
    vals = np.linalg.eigvals(J)
    # Remove the tracked conjugate pair by nearest eigenvalue assignment.
    inds = set(np.argsort(np.abs(vals-lam))[:1].tolist())
    inds |= set(np.argsort(np.abs(vals-np.conj(lam)))[:1].tolist())
    others = np.array([v for j,v in enumerate(vals) if j not in inds])
    noncritical_max = float(np.max(np.real(others)))
    Jmu = (jacobian(p,mu+1e-6)-jacobian(p,mu-1e-6))/(2e-6)
    lv, lvec = np.linalg.eig(J.T.astype(complex))
    lp = lvec[:, int(np.argmin(np.abs(lv-lam)))]
    lp /= np.dot(lp,q)
    alpha = float(np.real(np.dot(lp,Jmu@q)))
    evec_resid = float(np.linalg.norm(J@q-lam*q))
    def component(u):
        mag2=float(np.vdot(u,u).real)
        mean=complex(np.mean(u))
        centered=u-mean
        return {"abs_mean_q":float(abs(mean)),
                "abs_mean_physical_rate_projection":float(R0*abs(mean)),
                "centered_energy_fraction":float(np.vdot(centered,centered).real/max(mag2,1e-300))}
    qE,qI=q[:N],q[N:2*N]
    bn,bf,cf=tensor_actions(p,mu,J)
    l1=l1_coefficients(J,lam,q,bn,bf,cf)
    data={"epsilon":float(p["e"]),"mu_H":float(mu),"omega":float(lam.imag),
          "lambda_H_real":float(lam.real),"crossing_slope_dRe_lambda_dmu":alpha,
          "tracked_overlap_from_previous":overlap,"eigenpair_residual":evec_resid,
          "max_noncritical_realpart":noncritical_max,
          "noncritical_eigenvalues_real_imag":sorted(
              [[float(np.real(v)),float(np.imag(v))] for v in others],
              key=lambda pair:(pair[0],pair[1])),
          "critical_pair_nearest_other_eigenvalue_distance":float(np.min(np.abs(others-lam))),
          "noncritical_spectral_gap_if_stable":float(-noncritical_max),
          "critical_q_E":component(qE),"critical_q_I":component(qI),
          "l1":l1}
    return data,q,lam


def structural_data(p: dict) -> dict:
    W,G,V = p["W"],p["G"],p["V"]
    # Actual neural Dale matrix, including the inhibitory sign on I->E.
    Wr = np.block([[W,-G],[V,np.zeros_like(V)]])
    mask = REALIZATION["P"] != 0
    return {"r_E_star_minmax":[R0,R0],"r_I_star_minmax":[R0,R0],
            "b0_minmax":[float(np.min(p["b0"])),float(np.max(p["b0"]))],
            "kappa_minmax":[float(np.min(p["kappa"])),float(np.max(p["kappa"]))],
            "tau_rec_minmax":[float(np.min(p["tau"])),float(np.max(p["tau"]))],
            "dE_minmax":[float(np.min(p["dE"])),float(np.max(p["dE"]))],
            "dI_minmax":[float(np.min(p["dI"])),float(np.max(p["dI"]))],
            "bias_E_minmax":[float(np.min(p["biasE"])),float(np.max(p["biasE"]))],
            "bias_I_minmax":[float(np.min(p["biasI"])),float(np.max(p["biasI"]))],
            "physical_recurrent_dale_signs":{
                "EE_min_on_edges":float(np.min(W[mask])),"IE_max_on_edges":float(np.max(-G[mask])),
                "EI_min_on_edges":float(np.min(V[mask])),"II_nonzeros":int(np.count_nonzero(Wr[N:,N:]))},
            "recurrent_nonzero_synapses":int(np.count_nonzero(Wr)),
            "recurrent_possible_synapses":int(Wr.size),
            "recurrent_density":float(np.count_nonzero(Wr)/Wr.size),
            "nonzero_row_sum_sd":{
                "EE":float(np.std(np.sum(W,axis=1))),
                "IE_magnitude":float(np.std(np.sum(G,axis=1))),
                "EI":float(np.std(np.sum(V,axis=1)))},
            "nonzero_row_sum_variance":{
                "EE":float(np.var(np.sum(W,axis=1))),
                "IE_magnitude":float(np.var(np.sum(G,axis=1))),
                "EI":float(np.var(np.sum(V,axis=1)))},
            "uniform_subspace_test":{
                "row_sum_spread_W":float(np.ptp(np.sum(W,axis=1))),
                "row_sum_spread_G":float(np.ptp(np.sum(G,axis=1))),
                "row_sum_spread_V":float(np.ptp(np.sum(V,axis=1))),
                "dE_spread":float(np.ptp(p["dE"])),"dI_spread":float(np.ptp(p["dI"])),
                "tau_spread":float(np.ptp(p["tau"])),"kappa_spread":float(np.ptp(p["kappa"]))}}


def main():
    started=time.perf_counter()
    records=[]
    prev_q=None;prev_lam=None;prev_mu=1.0
    for e in ES:
        p=construct(float(e))
        if e==0:
            mu=1.0
            root_overlap=1.0
        else:
            def branch_real(mu_try):
                lam_try,_,_=eigpair(jacobian(p,float(mu_try)),prev_q,prev_lam)
                return float(lam_try.real)
            lo,hi=MU_BOUNDS
            flo,fhi=branch_real(lo),branch_real(hi)
            if flo==0:
                mu=lo
            elif fhi==0:
                mu=hi
            elif flo*fhi>0:
                records.append({"epsilon":float(e),"status":"branch_not_bracketed_in_frozen_mu_interval",
                                "mu_bounds":list(MU_BOUNDS),"endpoint_realparts":[flo,fhi]})
                break
            else:
                mu=float(brentq(branch_real,lo,hi,xtol=2e-12,rtol=2e-12,maxiter=100))
            root_overlap=None
        J=jacobian(p,mu)
        Jncs=complex_step_jac(p,mu,"native")
        Jfcs=complex_step_jac(p,mu,"fixed")
        analytic_native_err=float(np.max(np.abs(Jncs-J)))
        analytic_fixed_err=float(np.max(np.abs(Jfcs-J)))
        sharedJ_err=float(np.max(np.abs(Jncs-Jfcs)))
        if max(analytic_native_err,analytic_fixed_err,sharedJ_err)>2e-11:
            raise AssertionError(f"full Jacobian check failed at e={e}: {analytic_native_err}, {analytic_fixed_err}, {sharedJ_err}")
        rec,q,lam=checkpoint_metrics(p,mu,prev_q,prev_lam)
        rec["status"]="continued"
        rec["mu_interval"]=[float(x) for x in MU_BOUNDS]
        rec["actual_rhs_complex_step_Jacobian_max_errors"]={"native":analytic_native_err,"fixed":analytic_fixed_err,"native_minus_fixed":sharedJ_err}
        rec["structure"]=structural_data(p)
        rec["resource_positivity_at_equilibrium"]=bool(np.all(p["b0"]>0) and np.all(p["b0"]<1))
        rec["source_activation_branch"]="rate deviations use the specified affine local branch; physical equilibrium x*=-0.05"
        rec["hopf_slope_sign_positive"] = rec["crossing_slope_dRe_lambda_dmu"] > 0
        if e==0 or np.isclose(e,.20):
            rec["direct_actual_polynomial_BC_validation"]=direct_tensor_validation(p,mu,J,q,"base" if e==0 else "endpoint")
        records.append(rec)
        prev_q,prev_lam,prev_mu=q,lam,mu

    complete=len([r for r in records if r.get("status")=="continued"])==len(ES)
    endpoint=records[-1] if records else {}
    result={"status":"complete" if complete else "stopped_on_frozen_branch_condition",
            "design":"design.md","realization":"frozen_realization.npz",
            "checkpoints":records,"completed_checkpoints":sum(r.get("status")=="continued" for r in records),
            "endpoint_primary_criterion":{
                "epsilon":.20,
                "reached":bool(complete),
                "opposing_native_negative_fixed_positive":bool(complete and endpoint["l1"]["l1_native"]<0<endpoint["l1"]["l1_fixed"]),
                "all_noncritical_eigenvalues_stable":bool(complete and endpoint["max_noncritical_realpart"]<0),
                "isolated_simple_pair_approx":bool(complete and abs(endpoint["omega"])>0 and endpoint["eigenpair_residual"]<1e-8
                    and endpoint["critical_pair_nearest_other_eigenvalue_distance"]>1e-6),
            },
            "runtime_seconds":float(time.perf_counter()-started),
            "limits":["One prescribed heterogeneity realization only.",
                      "Checkpoint values do not prove the full continuous epsilon path or a population effect.",
                      "No trajectories or finite-amplitude conclusions."]}
    (OUT/"continuation_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
