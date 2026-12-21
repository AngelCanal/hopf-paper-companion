"""Verify the homogeneous row-stochastic graph spectrum over all frozen draws."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

import run_ensemble as study

OUT = Path(__file__).resolve().parent
DRAW_ARCHIVE = np.load(OUT / "frozen_graph_draws.npz")


def one_graph(cohort: str, i: int) -> dict:
    names=("P","xi_EE","xi_IE","xi_EI","h_E","h_I","h_rec","h_kappa")
    draw={name:DRAW_ARCHIVE[f"{cohort}_{i}_{name}"] for name in names}
    study.setup_realization(draw)
    p=study.make_params(draw,8.,0.)
    J=study.core.jacobian(p,1.)
    direct=np.linalg.eigvals(J)
    rho=np.linalg.eigvals(draw["P"])
    predicted=[]
    transverse=[]
    one_idx=int(np.argmin(np.abs(rho-1.)))
    for j,r in enumerate(rho):
        A=(p["a"][0]+1.)*(1.-r)
        C=p["a"][0]-(p["a"][0]+1.)*r+9.*r*r
        D=complex(A*A-4.*C)
        roots=np.array([(-A+np.sqrt(D+0j))/2.,(-A-np.sqrt(D+0j))/2.])
        predicted.extend([-1.+0j,*roots])
        if j!=one_idx:
            transverse.extend(roots.tolist())
    predicted=np.asarray(predicted,dtype=complex)
    rr,cc=linear_sum_assignment(np.abs(direct[:,None]-predicted[None,:]))
    max_match=float(np.max(np.abs(direct[rr]-predicted[cc])))
    critical=np.array([1j*np.sqrt(8.),-1j*np.sqrt(8.)])
    used=[]
    for val in critical:
        used.append(int(np.argmin(np.abs(direct-val))))
    keep=np.ones(len(direct),dtype=bool); keep[used]=False
    direct_noncrit=float(np.max(direct[keep].real))
    predicted_noncrit=float(max([-1.]+[float(v.real) for v in transverse]))
    row=next(x for x in study.json.loads((OUT/"ensemble_results.json").read_text(encoding="utf-8"))["raw_rows"]
             if x["cohort"]==cohort and x["graph_index"]==i and x["case_index"]==0)
    pi=np.linalg.solve(np.eye(study.N)-draw["P"].T+np.ones((study.N,study.N))/study.N,
                       np.ones(study.N)/study.N)
    pi=pi/pi.sum()
    return {"cohort":cohort,"graph_index":i,"seed":int(2026113000+(0 if cohort=="directed_2regular" else 100)+i),
            "P_eigenvalue_nearest_one": [float(rho[one_idx].real),float(rho[one_idx].imag)],
            "predicted_spectral_abscissa_transverse":predicted_noncrit,
            "direct_spectral_abscissa_transverse":direct_noncrit,
            "max_full_spectrum_assignment_residual":max_match,
            "stable_transverse_predicted":bool(predicted_noncrit < -1e-8),
            "stable_transverse_direct":bool(direct_noncrit < -1e-8),
            "stationary_distribution_minmax":[float(pi.min()),float(pi.max())],
            "l1_native":row["l1_native"],"l1_fixed":row["l1_fixed"]}


def main():
    with threadpool_limits(limits=1):
        rows=[one_graph(cohort,i) for cohort in ("directed_2regular","symmetric_connected_4regular") for i in range(24)]
    out={"scope":"Homogeneous e=0, X=8, all 48 previously frozen graph draws; no new graphs or perturbation outcomes.",
         "formula":"For each rho in eig(P), include one -1 and roots of lambda^2+A lambda+C=0, A=(a+1)(1-rho), C=a-(a+1)rho+(X+1)rho^2.",
         "counts":{},"max_full_spectrum_assignment_residual":max(r["max_full_spectrum_assignment_residual"] for r in rows),
         "max_direct_vs_predicted_transverse_abscissa_error":max(abs(r["direct_spectral_abscissa_transverse"]-r["predicted_spectral_abscissa_transverse"]) for r in rows),
         "synchronous_l1_scaling_check":{"motif_l1_native":-0.0151043378893,"motif_l1_fixed":0.00961185138408,
            "n":24,"max_abs_graph_l1_minus_motif_over_n_native":max(abs(r["l1_native"]-(-0.0151043378893/24.)) for r in rows),
            "max_abs_graph_l1_minus_motif_over_n_fixed":max(abs(r["l1_fixed"]-(0.00961185138408/24.)) for r in rows)},
         "rows":rows}
    for cohort in ("directed_2regular","symmetric_connected_4regular"):
        s=[r for r in rows if r["cohort"]==cohort]
        out["counts"][cohort]={"graphs":len(s),
            "stable_transverse_predicted":sum(r["stable_transverse_predicted"] for r in s),
            "stable_transverse_direct":sum(r["stable_transverse_direct"] for r in s),
            "max_assignment_residual":max(r["max_full_spectrum_assignment_residual"] for r in s),
            "max_transverse_abscissa_error":max(abs(r["direct_spectral_abscissa_transverse"]-r["predicted_spectral_abscissa_transverse"]) for r in s)}
    (OUT/"homogeneous_spectral_verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))


if __name__=="__main__": main()
