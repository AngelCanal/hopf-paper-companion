"""Archive modes for all conditions in the existing frozen 48-graph cohort."""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'hopf_robustness'
sys.path.insert(0,str(OLD))
import run_ensemble as old
import continuation_core as core

def main():
    frozen=np.load(OLD/'frozen_graph_draws.npz',allow_pickle=False)
    result=json.loads((OLD/'ensemble_results.json').read_text(encoding='utf-8'))
    rows=result['raw_rows']; cases=[(8.,0.),(8.,.1),(8.,.2),(6.5,.2)]
    ids=[]; eigs=[]; qs=[]; ps=[]; mus=[]; lams=[]; roots=[]; residuals=[]
    with threadpool_limits(limits=1):
        for cohort,ci in (("directed_2regular",0),("symmetric_connected_4regular",1)):
            for gi in range(24):
                d={k:frozen[f'{cohort}_{gi}_{k}'] for k in ("P","xi_EE","xi_IE","xi_EI","h_E","h_I","h_rec","h_kappa")}
                first_q=first_lam=None
                for case_index,(X,e) in enumerate(cases):
                    rec=next(r for r in rows if r['cohort']==cohort and r['graph_index']==gi and r['case_index']==case_index)
                    p=old.make_params(d,X,e); core.REALIZATION={k:d[k] for k in ("P","xi_EE","xi_IE","xi_EI","h_E","h_I","h_rec","h_kappa")}
                    mu=rec.get('mu_H') if rec.get('mu_H') is not None else 1.0
                    J=core.jacobian(p,float(mu))
                    if first_q is None:
                        lam,q,_=old.selected_pair(J,X)
                        first_q,first_lam=q,lam
                    else: lam,q,_=old.selected_pair(J,X,first_q,first_lam)
                    ev,V=np.linalg.eig(J); lv,L=np.linalg.eig(J.T.astype(complex)); lp=L[:,int(np.argmin(abs(lv-lam)))]; lp=lp/np.dot(lp,q)
                    ids.append([ci,gi,int(rec['seed']),X,e,mu,case_index]); eigs.append(ev);qs.append(q);ps.append(lp);mus.append(mu);lams.append([lam.real,lam.imag]);roots.append(rec.get('mu_H') is not None);residuals.append(float(np.linalg.norm(J@q-lam*q)))
    np.savez_compressed(HERE/'prior_48_modal_archive.npz',condition_ids=np.asarray(ids,float),eigenvalues=np.asarray(eigs,complex),right_q=np.asarray(qs,complex),left_p=np.asarray(ps,complex),mu=np.asarray(mus,float),tracked_lambda=np.asarray(lams,float),root_found=np.asarray(roots,bool),eigenpair_residual=np.asarray(residuals,float))
    # Keep an immutable local copy of the source draws beside the mode archive.
    np.savez_compressed(HERE/'prior_48_frozen_graph_draws.npz',**{k:frozen[k] for k in frozen.files})
    manifest={"source_cohort":"hopf_robustness/frozen_graph_draws.npz and ensemble_results.json","graphs":48,"conditions_per_graph":4,"archive_rows":len(ids),"condition_order":[{"X":X,"e":e} for X,e in cases],"right_vector":"Euclidean norm 1, tracked by overlap from e=0,X=8 within each graph","left_vector":"transpose-left, scaled to p^T q=1","full_spectrum":"complex eigenvalues at matched mu_H; mu=1 fallback for saved no-root rows","max_eigenpair_residual":max(residuals),"note":"Modal archive reconstructed from unchanged frozen draws and locked saved conditions; no coefficient outcomes refit."}
    (HERE/'prior_48_modal_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8'); print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
