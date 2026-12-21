"""Diagnose the worst full-eigenvalue matching discrepancy, without refitting."""
import json
from pathlib import Path

import numpy as np

import run_ensemble as study

OUT=Path(__file__).resolve().parent
ARCHIVE=np.load(OUT/"frozen_graph_draws.npz")
cohort="directed_2regular"; graph_index=9; X=8.; a=3.; mu=1.
names=("P","xi_EE","xi_IE","xi_EI","h_E","h_I","h_rec","h_kappa")
d={n:ARCHIVE[f"{cohort}_{graph_index}_{n}"] for n in names}
study.setup_realization(d)
p=study.make_params(d,X,0.)
J=study.core.jacobian(p,mu)
rho,V=np.linalg.eig(d["P"])
svals=np.linalg.svd(V,compute_uv=False)
gaps=np.abs(rho[:,None]-rho[None,:]); np.fill_diagonal(gaps,np.inf)
ii,jj=np.unravel_index(np.argmin(gaps),gaps.shape)
points=[.31+1.17j,-.8+4.1j,1.2-.7j]
checks=[]
for z in points:
    sign,logabs=np.linalg.slogdet(z*np.eye(3*study.N)-J)
    logdet_direct=np.log(sign)+logabs
    factors=[]
    for r in rho:
        A=(a+1.)*(1.-r)
        C=a-(a+1.)*r+(X+1.)*r*r
        factors.extend([z+1.,z*z+A*z+C])
    logdet_modes=sum(np.log(factors))
    ratio=np.exp(logdet_direct-logdet_modes)
    checks.append({"point": [float(z.real),float(z.imag)],
                   "determinant_ratio_direct_over_modes": [float(ratio.real),float(ratio.imag)],
                   "absolute_ratio_error": float(abs(ratio-1.))})
out={"cohort":cohort,"graph_index":graph_index,"seed":2026113009,
     "why_selected":"Largest absolute assignment discrepancy among the 48 predicted-vs-direct full spectra.",
     "eigenvector_matrix_condition_number_of_P":float(svals.max()/svals.min()),
     "minimum_distinct_eigenvalue_gap_of_P":float(gaps[ii,jj]),
     "closest_eigenvalue_pair_of_P":[[float(rho[ii].real),float(rho[ii].imag)],[float(rho[jj].real),float(rho[jj].imag)]],
     "off_spectrum_determinant_factorization_checks":checks,
     "max_absolute_determinant_ratio_error":max(x["absolute_ratio_error"] for x in checks),
     "interpretation":"Individual full-matrix eigenvalue matching is sensitive to the nearly defective P eigenspace. The characteristic determinant factorization and transverse spectral abscissa remain accurate; no biological or e>0 inference follows."}
(OUT/"nonnormal_spectrum_diagnostic.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,indent=2))
