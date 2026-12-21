"""Run the frozen recurrent Hopf robustness design in design.md."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

import continuation_core as core

OUT = Path(__file__).resolve().parent
N = 24
R0 = .25
MU_BOUNDS = (.5, 2.)
E_CASES = ((8., 0.), (8., .10), (8., .20), (6.5, .20))
COHORTS = (("directed_2regular", 0), ("symmetric_connected_4regular", 1))
N_GRAPH = 24
NEAR_ZERO = 1e-5


def graph_P(rng: np.random.Generator, kind: str) -> np.ndarray:
    A = np.zeros((N, N), dtype=float)
    if kind == "directed_2regular":
        while True:
            A.fill(0.)
            p1, p2 = rng.permutation(N), rng.permutation(N)
            if (np.any(p1 == np.arange(N)) or np.any(p2 == np.arange(N))
                    or np.any(p1 == p2)):
                continue
            A[np.arange(N), p1] = 1.
            A[np.arange(N), p2] = 1.
            def reached(B):
                seen={0}; frontier=[0]
                while frontier:
                    i=frontier.pop()
                    for j in np.flatnonzero(B[i]):
                        if int(j) not in seen: seen.add(int(j)); frontier.append(int(j))
                return len(seen)==N
            if reached(A) and reached(A.T): break
    else:
        while True:
            A.fill(0.)
            for _ in range(2):
                cyc = rng.permutation(N)
                A[cyc, np.roll(cyc, -1)] = 1.
                A[np.roll(cyc, -1), cyc] = 1.
            if np.all(A.sum(axis=1) == 4):
                break
    return A / A.sum(axis=1, keepdims=True)


def draw(seed: int, kind: str) -> dict:
    rng = np.random.default_rng(seed)
    P = graph_P(rng, kind)
    edge_idx = np.argwhere(P != 0)
    arrays = {}
    for name in ("xi_EE", "xi_IE", "xi_EI"):
        a = np.zeros((N, N), dtype=float)
        a[P != 0] = rng.uniform(-1., 1., size=len(edge_idx))
        arrays[name] = a
    for name in ("h_E", "h_I", "h_rec", "h_kappa"):
        arrays[name] = rng.uniform(-1., 1., size=N)
    return {"P": P, "edge_idx": edge_idx, **arrays}


def make_params(draws: dict, X: float, e: float) -> dict:
    P = draws["P"]
    a0 = 3.
    W = 12. * P * (1. + e * draws["xi_EE"])
    G = (a0 * (X + 1.)) * P * (1. + e * draws["xi_IE"])
    V = P * (1. + e * draws["xi_EI"])
    dE = 1. / (1. + e * draws["h_E"])
    dI = 1. / (1. + e * draws["h_I"])
    tau = 1. + e * draws["h_rec"]
    kappa = 8. * (1. + e * draws["h_kappa"])
    a = 1. + R0 * kappa
    b0 = 1. / a
    biasE = -.05 - R0 * (W @ b0) + R0 * (G @ np.ones(N))
    biasI = -.05 - R0 * (V @ b0)
    return {"e": e, "X": X, "P": P, "W": W, "G": G, "V": V,
            "dE": dE, "dI": dI, "tau": tau, "kappa": kappa,
            "a": a, "b0": b0, "biasE": biasE, "biasI": biasI}


def rhs(x: np.ndarray, p: dict, mu: float, arm: str) -> np.ndarray:
    Nloc = N
    R, I, z = x[:Nloc], x[Nloc:2*Nloc], x[2*Nloc:]
    eta = R / p["a"] - z - R * z
    zn = (-z + (p["a"] - 1.) * eta) / (mu * p["tau"])
    zd = zn if arm == "native" else (1. - p["a"] * z) * zn
    return np.r_[p["dE"] * (-R - p["G"] @ I + p["W"] @ eta),
                 p["dI"] * (-I + p["V"] @ eta), zd]


def rhs_theta(x: np.ndarray, p: dict, mu: float, theta: float) -> np.ndarray:
    R, I, z = x[:N], x[N:2*N], x[2*N:]
    eta = R / p["a"] - z - R * z
    zn = (-z + (p["a"] - 1.) * eta) / (mu * p["tau"])
    # Original resource b=b0-z, so a*b-1=-a*z at this calibrated equilibrium.
    zd = (1. - theta * p["a"] * z) * zn
    return np.r_[p["dE"] * (-R - p["G"] @ I + p["W"] @ eta),
                 p["dI"] * (-I + p["V"] @ eta), zd]


def setup_realization(draws: dict):
    core.REALIZATION = {"P": draws["P"], "xi_EE": draws["xi_EE"],
                        "xi_IE": draws["xi_IE"], "xi_EI": draws["xi_EI"],
                        "h_E": draws["h_E"], "h_I": draws["h_I"],
                        "h_rec": draws["h_rec"], "h_kappa": draws["h_kappa"]}


def selected_pair(J: np.ndarray, X: float, anchor_q=None, anchor_lam=None):
    if anchor_q is None:
        vals, vecs = np.linalg.eig(J)
        j = int(np.argmin(np.abs(vals - 1j * np.sqrt(X))))
        lam, q = complex(vals[j]), vecs[:, j]
        q = q / np.linalg.norm(q)
        return lam, q, 1.
    return core.eigpair(J, anchor_q, anchor_lam)


def row_for_case(draws: dict, X: float, e: float, anchor_q=None,
                 anchor_lam=None) -> tuple[dict, np.ndarray | None, complex | None]:
    p = make_params(draws, X, e)
    setup_realization(draws)
    Jfun = lambda mu: core.jacobian(p, float(mu))
    if e == 0.:
        mu = 1.
    else:
        def realpart(mu_try):
            lam, _, _ = selected_pair(Jfun(mu_try), X, anchor_q, anchor_lam)
            return float(lam.real)
        flo, fhi = realpart(MU_BOUNDS[0]), realpart(MU_BOUNDS[1])
        if not np.isfinite(flo + fhi) or flo * fhi > 0.:
            return {"status": "no_simple_crossing", "mu_bounds": list(MU_BOUNDS),
                    "endpoint_realparts": [flo, fhi], "X": X, "e": e}, None, None
        mu = float(brentq(realpart, *MU_BOUNDS, xtol=2e-12, rtol=2e-12, maxiter=100))
    J = Jfun(mu)
    lam, q, overlap = selected_pair(J, X, anchor_q, anchor_lam)
    vals = np.linalg.eigvals(J)
    cidx = int(np.argmin(np.abs(vals-lam)))
    mask = np.ones(len(vals), dtype=bool); mask[cidx] = False
    cidxc = int(np.argmin(np.where(mask, np.abs(vals-np.conj(lam)), np.inf)))
    mask[cidxc] = False
    other = vals[mask]
    noncritical = float(np.max(other.real))
    sep = float(np.min(np.abs(other-lam)))
    Jmu = (Jfun(mu+1e-6)-Jfun(mu-1e-6))/(2e-6)
    lv, lvec = np.linalg.eig(J.T.astype(complex))
    lp = lvec[:, int(np.argmin(np.abs(lv-lam)))]
    lp = lp / np.dot(lp, q)
    slope = float(np.real(np.dot(lp, Jmu @ q)))
    bn, bf, cf = core.tensor_actions(p, mu, J)
    l1 = core.l1_coefficients(J, lam, q, bn, bf, cf)
    simple = (abs(lam.imag) > 1e-6 and abs(lam.real) < 1e-8 and sep > 1e-6
              and np.linalg.norm(J @ q-lam*q) < 1e-7)
    eligible = bool(simple and slope > 0. and noncritical < 0.)
    near = max(abs(l1["l1_native"]), abs(l1["l1_fixed"])) <= NEAR_ZERO or min(abs(l1["l1_native"]), abs(l1["l1_fixed"])) <= NEAR_ZERO
    if not simple:
        status = "degenerate_pair"
    elif not eligible:
        status = "unstable_noncritical_spectrum" if noncritical >= 0. else "numeric_failure"
    elif near:
        status = "near_zero"
    elif l1["l1_native"] * l1["l1_fixed"] < 0.:
        status = "valid_reversal"
    else:
        status = "valid_same_sign"
    Jnative = J
    rec = {"status": status, "eligible": eligible, "near_zero_threshold": NEAR_ZERO,
           "X": X, "e": e, "mu_H": mu, "omega": float(lam.imag),
           "lambda_real": float(lam.real), "crossing_slope": slope,
           "q_norm": float(np.linalg.norm(q)), "p_q": [float(np.dot(lp,q).real), float(np.dot(lp,q).imag)],
           "p_norm": float(np.linalg.norm(lp)), "overlap": float(overlap),
           "eigenpair_residual": float(np.linalg.norm(J@q-lam*q)),
           "critical_pair_separation": sep, "max_noncritical_realpart": noncritical,
           "l1_native": l1["l1_native"], "l1_fixed": l1["l1_fixed"],
           "resource_minmax": [float(p["b0"].min()), float(p["b0"].max())],
           "q_E_abs_mean": float(abs(np.mean(q[:N]))),
           "q_E_normalized_mean_visibility": float(abs(np.sum(q[:N]))/(np.sqrt(N)*np.linalg.norm(q[:N]))),
           "dale_signs_valid": bool(np.all(p["W"][p["P"] != 0] > 0)
                                      and np.all(p["G"][p["P"] != 0] > 0)
                                      and np.all(p["V"][p["P"] != 0] > 0)),
           "jacobian_arms_same_at_equilibrium": True}
    return rec, q, lam


def wilson(k: int, n: int, z=1.959963984540054):
    if n == 0: return [None, None]
    phat = k/n; den = 1+z*z/n
    cen = (phat+z*z/(2*n))/den
    half = z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
    return [float(cen-half), float(cen+half)]


def main():
    start = time.perf_counter()
    manifest = {"script": Path(__file__).name, "seed_rule": "2026113000 + 100*k + i; k=0 directed, k=1 symmetric",
                "graph_count_each": N_GRAPH, "rows_each": len(E_CASES),
                "cases": [{"X": x, "e": e} for x,e in E_CASES],
                "near_zero_threshold": NEAR_ZERO, "mu_bounds": list(MU_BOUNDS),
                "draw_order": ["P topology", "xi_EE on ordered P edges", "xi_IE on ordered P edges", "xi_EI on ordered P edges", "h_E", "h_I", "h_rec", "h_kappa"],
                "frozen_manifest_written_before_coefficient_calculations": True}
    (OUT/"frozen_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    with threadpool_limits(limits=1):
        raw_draws = {}
        for cohort, k in COHORTS:
            group = []
            for i in range(N_GRAPH):
                seed = 2026113000+100*k+i
                d = draw(seed, cohort)
                d["seed"] = seed
                group.append(d)
            raw_draws[cohort] = group
        # Freeze raw arrays before calculating a single Hopf coefficient.
        np.savez_compressed(OUT/"frozen_graph_draws.npz", **{
            f"{cohort}_{i}_{name}": val for cohort, group in raw_draws.items()
            for i,d in enumerate(group) for name,val in d.items() if isinstance(val,np.ndarray)})
        metadata = {cohort: [{"graph_index": i, "seed": d["seed"],
                             "edge_count": int(np.count_nonzero(d["P"])),
                             "row_sums": np.sum(d["P"],axis=1).tolist(),
                             "connected_symmetric": cohort.startswith("symmetric")}
                    for i,d in enumerate(group)] for cohort,group in raw_draws.items()}
        (OUT/"draw_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
        allrows=[]
        repchecks={}
        for cohort, group in raw_draws.items():
            for i,d in enumerate(group):
                seed=d["seed"]
                first_q=first_lam=None
                for case_index,(X,e) in enumerate(E_CASES):
                    rec,q,lam=row_for_case(d,X,e,first_q,first_lam)
                    if case_index==0 and q is not None:
                        first_q,first_lam=q,lam
                    rec.update({"cohort":cohort,"graph_index":i,"seed":seed,"case_index":case_index})
                    allrows.append(rec)
                    if i==0 and X==8. and e in (0.,.20):
                        repchecks[f"{cohort}_X8_e{e:.2f}"]={"row":rec,"draw":d}
        # The core has actual-RHS complex-step and mixed-polarization validators.
        checks={}
        for label,item in repchecks.items():
            rec=item["row"]
            if rec.get("eligible"):
                p=make_params(item["draw"],8.,rec["e"])
                J=core.jacobian(p,rec["mu_H"])
                lamv,qv,_=selected_pair(J,8.)
                if abs(rec["e"])<1e-12 or abs(rec["e"]-.2)<1e-12:
                    checks[label]={"jacobian_native_max_abs":float(np.max(np.abs(core.complex_step_jac(p,rec["mu_H"],"native")-J))),
                                   "jacobian_fixed_max_abs":float(np.max(np.abs(core.complex_step_jac(p,rec["mu_H"],"fixed")-J))),
                                   "saved_row_eigen_residual":rec["eigenpair_residual"]}
                    if abs(rec["e"]-.2)<1e-12:
                        checks[label]["mixed_polynomial_BC"] = core.direct_tensor_validation(p,rec["mu_H"],J,qv,"endpoint")
        # Predetermined quadratic interpolation diagnostic on graph 0 per cohort.
        theta_checks={}
        for cohort, group in raw_draws.items():
            for ci in (0,2,3):
                X,e=E_CASES[ci]
                row=next(r for r in allrows if r["cohort"]==cohort and r["graph_index"]==0 and r["case_index"]==ci)
                if not row.get("eligible"): continue
                d=group[0]; p=make_params(d,X,e); mu=row["mu_H"]
                J=core.jacobian(p,mu); lam,q,_=selected_pair(J,X)
                bn,bf,cf=core.tensor_actions(p,mu,J)
                deltaB=lambda x,y: bf(x,y)-bn(x,y)
                def Bt(theta): return lambda x,y: bn(x,y)+theta*deltaB(x,y)
                def Ct(theta): return lambda x,y,z: theta*cf(x,y,z)
                lv,lvec=np.linalg.eig(J.T.astype(complex)); lp=lvec[:,int(np.argmin(np.abs(lv-lam)))]; lp/=np.dot(lp,q)
                eye=np.eye(3*N,dtype=complex); omega=lam.imag
                def l1theta(theta):
                    B,C=Bt(theta),Ct(theta)
                    h11=np.linalg.solve(J.astype(complex),B(q,np.conj(q)))
                    h20=np.linalg.solve(2j*omega*eye-J,B(q,q))
                    g=np.dot(lp,C(q,q,np.conj(q))-2*B(q,h11)+B(np.conj(q),h20))
                    return float(np.real(g)/(2*omega))
                vals=[l1theta(t) for t in (0.,.5,1.)]
                # l(theta)=c0+c1 theta+c2 theta^2, with c0=l(0).
                c0=vals[0]; c2=2*(vals[2]+vals[0]-2*vals[1]); c1=vals[2]-c0-c2
                roots=np.roots([c2,c1,c0]) if abs(c2)>1e-18 else np.roots([c1,c0])
                interior=[float(np.real(r)) for r in roots if abs(np.imag(r))<1e-9 and 0.<np.real(r)<1.]
                # Independently finite-polarize the actual theta RHS at .25/.75.
                rng=np.random.default_rng(2026113098+ci+(0 if cohort.startswith("directed") else 100))
                raw=rng.normal(size=(3,3*N))+1j*rng.normal(size=(3,3*N)); dirs=raw/np.linalg.norm(raw,axis=1)[:,None]
                h=.02
                def mixed2(theta,u,v):
                    acc=np.zeros(3*N,dtype=complex)
                    for su in (-1,1):
                        for sv in (-1,1): acc+=su*sv*rhs_theta(h*(su*u+sv*v),p,mu,theta)
                    return acc/(4*h*h)
                def mixed3(theta,u,v,w):
                    acc=np.zeros(3*N,dtype=complex)
                    for su in (-1,1):
                        for sv in (-1,1):
                            for sw in (-1,1): acc+=su*sv*sw*rhs_theta(h*(su*u+sv*v+sw*w),p,mu,theta)
                    return acc/(8*h**3)
                direct={}
                for theta in (.25,.75):
                    be=mixed2(theta,dirs[0],dirs[1]); ba=Bt(theta)(dirs[0],dirs[1])
                    ce=mixed3(theta,dirs[0],dirs[1],dirs[2]); ca=Ct(theta)(dirs[0],dirs[1],dirs[2])
                    def Bpolar(u,v): return mixed2(theta,u,v)
                    def Cpolar(u,v,w): return mixed3(theta,u,v,w)
                    h11=np.linalg.solve(J.astype(complex),Bpolar(q,np.conj(q)))
                    h20=np.linalg.solve(2j*omega*eye-J,Bpolar(q,q))
                    l1_polarized=float(np.real(np.dot(lp,Cpolar(q,q,np.conj(q))-2*Bpolar(q,h11)+Bpolar(np.conj(q),h20)))/(2*omega))
                    direct[str(theta)]={"B_relative_error":float(np.linalg.norm(be-ba)/max(1.,np.linalg.norm(be))),
                                        "C_relative_error":float(np.linalg.norm(ce-ca)/max(1.,np.linalg.norm(ce))),
                                        "l1_from_actual_rhs_polarized_BC":l1_polarized,
                                        "l1_interpolated_formula":l1theta(theta),
                                        "absolute_l1_difference":abs(l1_polarized-l1theta(theta))}
                theta_checks[f"{cohort}_graph0_X{X}_e{e:.2f}"]={"l1_theta_0_mid_1":vals,"quadratic_coefficients_c0_c1_c2":[c0,c1,c2],
                                                                  "interior_root_theta":interior,"sign_preserving_endpoint_margin":min(abs(vals[0]),abs(vals[2])),
                                                                  "actual_rhs_derivative_checks":direct}
        # Denominators and graph-level bootstrap intervals, by stratum and case.
        summaries=[]
        rng=np.random.default_rng(2026113099)
        for cohort,_ in COHORTS:
            for ci,(X,e) in enumerate(E_CASES):
                rows=[r for r in allrows if r["cohort"]==cohort and r["case_index"]==ci]
                eligible=[r for r in rows if r.get("eligible") and r["status"]!="near_zero"]
                k=sum(r["status"]=="valid_reversal" for r in eligible)
                vals=np.array([r["status"]=="valid_reversal" for r in eligible],dtype=float)
                boot=[]
                if len(vals):
                    for _ in range(10000): boot.append(float(np.mean(rng.choice(vals,size=len(vals),replace=True))))
                summaries.append({"cohort":cohort,"case_index":ci,"X":X,"e":e,
                                  "all_graphs":len(rows),"eligible_non_near_zero":len(eligible),
                                  "reversals":k,"same_sign":sum(r["status"]=="valid_same_sign" for r in eligible),
                                  "near_zero":sum(r["status"]=="near_zero" for r in rows),
                                  "noneligible_or_failed":len(rows)-len(eligible),
                                  "reversal_fraction_eligible":(k/len(eligible) if eligible else None),
                                  "wilson_95":wilson(k,len(eligible)),
                                  "bootstrap_percentile_95":([float(np.quantile(boot,.025)),float(np.quantile(boot,.975))] if boot else [None,None]),
                                  "status_counts":{s:sum(r["status"]==s for r in rows) for s in ("valid_reversal","valid_same_sign","near_zero","no_simple_crossing","unstable_noncritical_spectrum","degenerate_pair","numeric_failure")}})
        result={"status":"complete","frozen_manifest":manifest,"summaries":summaries,
                "raw_rows":allrows,"representative_independent_checks":checks,"theta_interpolation_checks":theta_checks,
                "runtime_seconds":time.perf_counter()-start,
                "limits":["Designed conditioned graph families, not biological prevalence.","Checkpoint amplitudes do not certify continuous intervals.","Local Hopf coefficients do not establish finite-amplitude cycles or task consequences."]}
        (OUT/"ensemble_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"runtime_seconds":result["runtime_seconds"],"summaries":summaries,"checks":checks},indent=2))


if __name__ == "__main__":
    main()
