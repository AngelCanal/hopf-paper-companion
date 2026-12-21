"""Locked 2x2 graph-topology predictor study and modal archive."""
from __future__ import annotations
import json, os, time, sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
import continuation_core as core

OUT=Path(__file__).resolve().parent; N=24; R0=.25; X=8.; ES=(0.,.05,.10,.20); MU=(.5,2.); N_PER_CELL=12; THRESH=1e-5
CELLS=((2,"symmetric"),(2,"directed"),(4,"symmetric"),(4,"directed"))
SEED0=2026120100

def topology(rng,degree,kind):
    A=np.zeros((N,N),float)
    if kind=="symmetric":
        while True:
            A.fill(0.)
            for _ in range(degree//2):
                cyc=rng.permutation(N); A[cyc,np.roll(cyc,-1)]=1.; A[np.roll(cyc,-1),cyc]=1.
            if np.all(A.sum(1)==degree): break
    else:
        while True:
            A.fill(0.)
            perms=[]; occupied=set()
            for _ in range(degree):
                while True:
                    p=rng.permutation(N)
                    edges={(int(i),int(p[i])) for i in range(N)}
                    if np.all(p!=np.arange(N)) and not any(np.array_equal(p,q) for q in perms) and not (edges&occupied): break
                perms.append(p); occupied |= edges
            for p in perms: A[np.arange(N),p]=1.
            # Require a strongly connected support, checked in both directions.
            def connected(B):
                seen={0}; stack=[0]
                while stack:
                    i=stack.pop()
                    for j in np.flatnonzero(B[i]):
                        if int(j) not in seen: seen.add(int(j)); stack.append(int(j))
                return len(seen)==N
            if connected(A) and connected(A.T): break
    return A/A.sum(axis=1,keepdims=True)

def draw(seed,degree,kind):
    rng=np.random.default_rng(seed); P=topology(rng,degree,kind); arrays={"P":P}
    for name in ("xi_EE","xi_IE","xi_EI"):
        arr=np.zeros((N,N)); arr[P!=0]=rng.uniform(-1.,1.,size=np.count_nonzero(P)); arrays[name]=arr
    for name in ("h_E","h_I","h_rec","h_kappa"): arrays[name]=rng.uniform(-1.,1.,size=N)
    return arrays

def parameters(d,e):
    P=d['P']; W=12*P*(1+e*d['xi_EE']); G=27*P*(1+e*d['xi_IE']); V=P*(1+e*d['xi_EI'])
    dE=1/(1+e*d['h_E']); dI=1/(1+e*d['h_I']); tau=1+e*d['h_rec']; kappa=8*(1+e*d['h_kappa'])
    a=1+R0*kappa; b0=1/a; biasE=-.05-R0*(W@b0)+R0*(G@np.ones(N)); biasI=-.05-R0*(V@b0)
    return {"e":e,"X":X,"P":P,"W":W,"G":G,"V":V,"dE":dE,"dI":dI,"tau":tau,"kappa":kappa,"a":a,"b0":b0,"biasE":biasE,"biasI":biasI}

def pair_near_target(J):
    ev,V=np.linalg.eig(J); ix=int(np.argmin(abs(ev-1j*np.sqrt(X)))); q=V[:,ix]; return complex(ev[ix]),q/np.linalg.norm(q),1.

def stats(d,e,anchor_q=None,anchor_lam=None):
    p=parameters(d,e); Jf=lambda mu:core.jacobian(p,float(mu))
    if anchor_q is None:
        lam0,q0,_=pair_near_target(Jf(1.)); anchor_q=q0; anchor_lam=lam0
    else: lam0,q0,_=core.eigpair(Jf(1.),anchor_q,anchor_lam)
    mu=1.; status="valid_candidate"; root_found=(e==0)
    if e:
        def re(mu0): return core.eigpair(Jf(mu0),anchor_q,anchor_lam)[0].real
        f0,f1=re(MU[0]),re(MU[1])
        if np.isfinite(f0+f1) and f0*f1<=0:
            mu=float(brentq(re,*MU,xtol=2e-12,rtol=2e-12,maxiter=100)); root_found=True
        else:
            status="no_simple_crossing"; mu=1.
    J=Jf(mu); lam,q,overlap=core.eigpair(J,anchor_q,anchor_lam)
    eigs,V=np.linalg.eig(J); ci=int(np.argmin(abs(eigs-lam))); mask=np.ones(len(eigs),bool);mask[ci]=False
    cj=int(np.argmin(np.where(mask,abs(eigs-np.conj(lam)),np.inf)));mask[cj]=False; non=eigs[mask]
    lv,L=np.linalg.eig(J.T.astype(complex)); lp=L[:,int(np.argmin(abs(lv-lam)))];lp=lp/np.dot(lp,q)
    Jmu=(Jf(mu+1e-6)-Jf(mu-1e-6))/(2e-6); slope=float(np.real(np.dot(lp,Jmu@q)))
    bn,bf,cf=core.tensor_actions(p,mu,J); l1=core.l1_coefficients(J,lam,q,bn,bf,cf)
    stable=float(np.max(non.real))<0; simple=abs(lam.imag)>1e-6 and abs(lam.real)<1e-7 and np.min(abs(non-lam))>1e-6
    eligible=bool(root_found and simple and slope>0 and stable)
    if not root_found: status="no_simple_crossing"
    elif not simple: status="degenerate_pair"
    elif not stable: status="unstable_noncritical_spectrum"
    elif slope<=0: status="nonpositive_crossing_slope"
    elif min(abs(l1['l1_native']),abs(l1['l1_fixed']))<=THRESH: status="near_zero"
    elif l1['l1_native']*l1['l1_fixed']<0: status="valid_reversal"
    else: status="valid_same_sign"
    row={"degree":int(np.count_nonzero(d['P'][0])),"topology":"symmetric" if np.allclose(d['P'],d['P'].T) else "directed","e":e,"X":X,"mu_H":mu if root_found else None,"mu_spectrum":mu,
         "status":status,"eligible":eligible,"root_found":root_found,"omega":float(lam.imag),"crossing_slope":slope,
         "max_noncritical_realpart":float(np.max(non.real)),"transverse_stability_margin":float(-np.max(non.real)),
         "l1_native":l1['l1_native'],"l1_fixed":l1['l1_fixed'],"native_margin":abs(l1['l1_native']),"fixed_margin":abs(l1['l1_fixed']),
         "reversal_margin_product":float(abs(l1['l1_native']*l1['l1_fixed'])),"left_condition_norm":float(np.linalg.norm(lp)),
         "q_E_normalized_mean_visibility":float(abs(np.sum(q[:N]))/(np.sqrt(N)*np.linalg.norm(q[:N]))),
         "critical_pair_separation":float(np.min(abs(non-lam))),"eigenpair_residual":float(np.linalg.norm(J@q-lam*q)),
         "right_q":q,"left_p":lp,"eigenvalues":eigs,"overlap":overlap,"resource_minmax":[float(p['b0'].min()),float(p['b0'].max())],"resource_b_range":float(p['b0'].max()-p['b0'].min())}
    return row,q,lam

def class_confusion(rows,pred_key):
    labels=('preempted','eligible_same_sign','eligible_reversal','unresolved')
    tab={p:{y:0 for y in labels} for p in labels}
    for r in rows: tab[r[pred_key]][r['target_class']]+=1
    n=len(rows); correct=sum(tab[x][x] for x in labels)
    return {"n":n,"labels":list(labels),"rows_prediction_cols_truth":tab,"accuracy":correct/n if n else None}

def main():
    start=time.perf_counter(); manifest={"script":"run_graph_prediction.py","scope":"designed graph stress test; no biological prevalence claim",
      "n_per_cell":N_PER_CELL,"cells":[{"degree":d,"topology":k} for d,k in CELLS],"n_nodes":N,
      "seed_rule":"2026120100 + 100*(cell_index*12+graph_index) + graph_index (fixed unique seeds)","e_values":list(ES),"X":X,"a_base":3.,"mu_bounds":list(MU),"near_zero":THRESH,
      "predictors":{"spectral_secant":"marginhat(.20)=2*margin(.10)-margin(0); <=0 predicts preempted","spectral_last":"margin(.10)<=0 predicts preempted","l1_secant":"l1hat(.20)=2*l1(.10)-l1(0), per arm","l1_last":"use reversal label at .10","combine":"if either support root/pair/slope unresolved or predicted min(abs(l1))<=1e-5 => unresolved; else spectral preemption first, then l1 same/reversal"},
      "analysis_timing_note":"The spectral-margin two-level classifier was specified after the first descriptive .20 status summary had been viewed. It is a fixed algebraic rule with no fitted thresholds, but predictive metrics are exploratory, not a blinded holdout estimate.",
      "archive":"all full eigenvalues and normalized critical p/q for all four conditions, plus frozen topology/perturbation arrays",
      "symmetric_degree2_note":"connected 2-regular simple graphs are cycles and are isomorphic; random labels do not create distinct unlabeled topology."}
    (OUT/'frozen_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    with threadpool_limits(limits=1):
        graphs=[]; frozen={}; metadata=[]
        for ci,(deg,kind) in enumerate(CELLS):
            for gi in range(N_PER_CELL):
                seed=SEED0+100*(ci*N_PER_CELL+gi)+gi; d=draw(seed,deg,kind); graphs.append((ci,gi,seed,d)); metadata.append({"cell_index":ci,"graph_index":gi,"seed":seed,"degree":deg,"topology":kind,"edge_count":int(np.count_nonzero(d['P'])),"symmetric_is_regular":bool(kind=='symmetric')})
                for name,val in d.items():frozen[f"c{ci}_g{gi}_{name}"]=val
        np.savez_compressed(OUT/'frozen_graph_draws.npz',**frozen); (OUT/'draw_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        raw=[]; by_graph={}; archive={}
        for ci,gi,seed,d in graphs:
            prev_q=prev_lam=None; rr=[]; modal=[]
            for e in ES:
                row,q,lam=stats(d,e,prev_q,prev_lam); row.update({"cell_index":ci,"graph_index":gi,"seed":seed}); prev_q,prev_lam=q,lam; rr.append(row);raw.append({k:v for k,v in row.items() if k not in ('right_q','left_p','eigenvalues')})
                modal.append({"mu":row['mu_spectrum'],"lambda":lam,"q":q,"p":row['left_p'],"eigenvalues":row['eigenvalues']})
            by_graph[(ci,gi)]=rr; archive[f"c{ci}_g{gi}"]=modal
        # The score compares lower-dose forecasts with the outcomes at .20.
        pred_rows=[]
        for ci,gi,seed,d in graphs:
            rr=by_graph[(ci,gi)]; r0,r05,r10,r20=rr
            target_ok=r20['eligible'] and r20['status'] not in ('near_zero',)
            target_rev=bool(r20['l1_native']*r20['l1_fixed']<0) if target_ok else None
            if r20['status']=='valid_reversal': target_class='eligible_reversal'
            elif r20['status']=='valid_same_sign': target_class='eligible_same_sign'
            elif r20['status']=='unstable_noncritical_spectrum': target_class='preempted'
            else: target_class='unresolved'
            secN=2*r10['l1_native']-r0['l1_native']; secF=2*r10['l1_fixed']-r0['l1_fixed']
            pred_sec=secN*secF<0
            pred_last=r10['l1_native']*r10['l1_fixed']<0
            support_ok=all(r['root_found'] and r['critical_pair_separation']>1e-6 and abs(r['omega'])>1e-6 and r['crossing_slope']>0 for r in (r0,r10))
            margin_sec=2*r10['transverse_stability_margin']-r0['transverse_stability_margin']
            def combined(mhat,nv,fv):
                if not support_ok: return 'unresolved'
                if mhat<=0: return 'preempted'
                if min(abs(nv),abs(fv))<=THRESH: return 'unresolved'
                return 'eligible_reversal' if nv*fv<0 else 'eligible_same_sign'
            pred_rows.append({"cell_index":ci,"degree":CELLS[ci][0],"topology":CELLS[ci][1],"graph_index":gi,"seed":seed,"target_status":r20['status'],"target_eligible":target_ok,"target_reversal":target_rev,"target_class":target_class,
                              "secant_native_prediction":secN,"secant_fixed_prediction":secF,"secant_reversal_prediction":bool(pred_sec),"last_observed_reversal_prediction":bool(pred_last),
                              "observed_reversal_e0":bool(r0['l1_native']*r0['l1_fixed']<0),"observed_reversal_e005":bool(r05['l1_native']*r05['l1_fixed']<0),"observed_reversal_e010":bool(r10['l1_native']*r10['l1_fixed']<0),
                              "support_ok_at_0_and_010":support_ok,"slope_e0":r0['crossing_slope'],"slope_e010":r10['crossing_slope'],
                              "spectral_margin_e0":r0['transverse_stability_margin'],"spectral_margin_e005":r05['transverse_stability_margin'],"spectral_margin_e010":r10['transverse_stability_margin'],"spectral_margin_secant_prediction":margin_sec,
                              "spectral_last_class_prediction":combined(r10['transverse_stability_margin'],r10['l1_native'],r10['l1_fixed']),
                              "spectral_secant_class_prediction":combined(margin_sec,secN,secF),
                              "target_l1_native":r20['l1_native'],"target_l1_fixed":r20['l1_fixed'],"target_spectral_margin":r20['transverse_stability_margin'],"target_conditioning":r20['left_condition_norm']})
        # Save new-cohort full modal archive as non-object numeric arrays, preserving IDs.
        ids=[]; eig=[]; qs=[]; ps=[]; mus=[]; lams=[]
        for ci,gi,seed,d in graphs:
            for ei,e in enumerate(ES):
                m=archive[f"c{ci}_g{gi}"][ei];ids.append([ci,gi,seed,e]);eig.append(m['eigenvalues']);qs.append(m['q']);ps.append(m['p']);mus.append(m['mu']);lams.append([m['lambda'].real,m['lambda'].imag])
        np.savez_compressed(OUT/'new_modal_archive.npz',condition_ids=np.asarray(ids,float),eigenvalues=np.asarray(eig,complex),right_q=np.asarray(qs,complex),left_p=np.asarray(ps,complex),mu=np.asarray(mus,float),tracked_lambda=np.asarray(lams,float))
        pairings=[abs(np.dot(np.asarray(p),np.asarray(q))-1.) for p,q in zip(ps,qs)]
        qnorms=[abs(np.linalg.norm(q)-1.) for q in qs]
        modal_meta={"graphs":48,"conditions_per_graph":4,"rows":len(ids),"condition_order":list(ES),"state_order":"[R_0..R_23,I_0..I_23,z_0..z_23]",
                    "right_q":"unit Euclidean norm; tracked by eigenvector overlap across dose within graph","left_p":"transpose-left eigenvector normalized p^Tq=1",
                    "all_complex_eigenvalues":True,"max_right_norm_error":max(qnorms),"max_transpose_pairing_error":max(pairings),
                    "max_eigenpair_residual":max(r['eigenpair_residual'] for r in raw),
                    "note":"Rows with a failed crossing use mu=1 spectrum and are marked no_simple_crossing in graph_prediction_results.json."}
        (OUT/'new_modal_manifest.json').write_text(json.dumps(modal_meta,indent=2)+'\n',encoding='utf-8')
        summary={"rows_total":len(raw),"graphs_total":len(graphs),"by_cell":{},"predictor_confusion":{},"three_class_confusion":{},"raw_rows":raw,"prediction_rows":pred_rows,"runtime_seconds":None}
        for ci,(deg,kind) in enumerate(CELLS):
            rr=[r for r in raw if r['cell_index']==ci]; targets=[r for r in pred_rows if r['cell_index']==ci]
            summary['by_cell'][f"degree{deg}_{kind}"]={"n":len(targets),"target_status_counts":{s:sum(t['target_status']==s for t in targets) for s in sorted(set(t['target_status'] for t in targets))},"eligible_reversals":sum(t['target_reversal'] is True for t in targets),"eligible_n":sum(t['target_eligible'] for t in targets),"median_target_spectral_margin":float(np.median([t['target_spectral_margin'] for t in targets if t['target_eligible']])) if any(t['target_eligible'] for t in targets) else None}
            target_raw=[r for r in rr if r['e']==.20]
            summary['by_cell'][f"degree{deg}_{kind}"].update({
                "median_signed_transverse_margin_all":float(np.median([r['transverse_stability_margin'] for r in target_raw])),
                "median_abs_l1_native_all":float(np.median([r['native_margin'] for r in target_raw])),
                "median_abs_l1_fixed_all":float(np.median([r['fixed_margin'] for r in target_raw])),
                "median_left_condition_norm_all":float(np.median([r['left_condition_norm'] for r in target_raw])),
                "median_E_mean_visibility_all":float(np.median([r['q_E_normalized_mean_visibility'] for r in target_raw])),
                "median_resource_b_range_all":float(np.median([r['resource_b_range'] for r in target_raw]))})
        summary['three_class_confusion']={"pooled_spectral_secant":class_confusion(pred_rows,'spectral_secant_class_prediction'),"pooled_spectral_last":class_confusion(pred_rows,'spectral_last_class_prediction'),
          "by_cell_secant":{f"degree{d}_{k}":class_confusion([r for r in pred_rows if r['cell_index']==i],'spectral_secant_class_prediction') for i,(d,k) in enumerate(CELLS)},
          "by_cell_last":{f"degree{d}_{k}":class_confusion([r for r in pred_rows if r['cell_index']==i],'spectral_last_class_prediction') for i,(d,k) in enumerate(CELLS)}}
        for method in ('spectral_secant_class_prediction','spectral_last_class_prediction'):
            vals=[r[method] for r in pred_rows]
            summary['predictor_confusion'][method]={"predicted_preempted":vals.count('preempted'),"actual_preempted":sum(r['target_class']=='preempted' for r in pred_rows),
              "false_preemption_on_eligible":sum(r['target_class'].startswith('eligible') and r[method]=='preempted' for r in pred_rows),
              "missed_preemption_accepted":sum(r['target_class']=='preempted' and r[method].startswith('eligible') for r in pred_rows),
              "unresolved_predictions":vals.count('unresolved'),"support_ok_n":sum(r['support_ok_at_0_and_010'] for r in pred_rows)}
        # Secondary binary reversal forecast, conditional on an eligible endpoint.
        eligible_pred=[r for r in pred_rows if r['target_eligible']]
        for name,key in (("secant","secant_reversal_prediction"),("last_observed","last_observed_reversal_prediction")):
            tp=sum(r[key] and r['target_reversal'] for r in eligible_pred); fp=sum(r[key] and not r['target_reversal'] for r in eligible_pred)
            tn=sum(not r[key] and not r['target_reversal'] for r in eligible_pred); fn=sum(not r[key] and r['target_reversal'] for r in eligible_pred)
            summary['predictor_confusion'][name]={"conditional_on_target_eligible_n":len(eligible_pred),"TP":tp,"FP":fp,"TN":tn,"FN":fn,"accuracy":(tp+tn)/len(eligible_pred) if eligible_pred else None}
        summary['runtime_seconds']=time.perf_counter()-start
        (OUT/'graph_prediction_results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('raw_rows','prediction_rows')},indent=2))

if __name__=='__main__': main()
