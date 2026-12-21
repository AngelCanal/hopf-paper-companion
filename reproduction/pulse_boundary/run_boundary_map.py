"""Local Poincare return-edge map for the published Chen-Miller ON Hopf.

Runs only fixed-duration positive rectangular pulses; it does not infer global basins.
All cells are written, including bracketing or integration failures.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_pulse_map as m

OUT=Path(__file__).resolve().parent
rows=[]
for mu in (.999,.9999):
    rho={arm:float((-m.alpha_prime*(mu-1)/(m.omega*m.l1[arm]))**.5) for arm in m.l1}
    A=m.jac(m.xH,'native',mu); B=np.array([m.rH*(1-m.rH),0.,0.])
    aug=np.zeros((4,4)); aug[:3,:3]=A; aug[:3,3]=B
    for D in (2.5,5.,10.,20.):
        v=expm(aug*D)[:3,3]; g=float(abs(np.vdot(m.p,v)))
        for arm in ('native','fixed'):
            row={'mu':mu,'delta':1-mu,'duration_model_time':D,'duration_seconds':D*.01,
                 'arm':arm,'period_model_time':m.period,'omega':m.omega,'rho_cubic':rho[arm],
                 'projection_gain_gD':g,'linear_cubic_pulse_amplitude':rho[arm]/g,
                 'status':'pending','bracket_used':None,'failure_reason':''}
            def result(c,which='growth_56',rtol=3e-12,atol=3e-14,max_step=None):
                dat=m.crossings(arm,mu,D,c*rho[arm]/g,rtol=rtol,atol=atol,max_step=max_step)
                if not dat['success']:
                    raise RuntimeError(f"only {len(dat['rs'])} positive-oriented crossings")
                return dat[which],dat
            bracket=None
            try:
                # Keep the original fixed bracket when it succeeds. Expand only if needed,
                # and store that fact explicitly; this is a local root candidate, not a uniqueness proof.
                for lo,hi in ((.7,1.5),(.5,2.),(.25,4.)):
                    flo,_=result(lo); fhi,_=result(hi)
                    if flo*fhi<0:
                        bracket=(lo,hi); break
                if bracket is None:
                    raise RuntimeError(f"no sign-changing section increment over {[(.7,1.5),(.5,2.),(.25,4.)]}")
                lo,hi=bracket
                c56=brentq(lambda c:result(c)[0],lo,hi,xtol=2e-8)
                val56,detail=result(c56)
                c34=brentq(lambda c:result(c,'growth_34')[0],lo,hi,xtol=2e-8)
                c_tight=brentq(lambda c:result(c,'growth_56',rtol=8e-14,atol=8e-16,max_step=m.period/120)[0],lo,hi,xtol=2e-8)
                row.update({'status':'root_found','bracket_used':list(bracket),
                    'edge_amplitude_from_5to6':c56*rho[arm]/g,
                    'edge_ratio_to_rho_over_g_5to6':c56,
                    'edge_amplitude_from_3to4':c34*rho[arm]/g,
                    'edge_ratio_to_rho_over_g_3to4':c34,
                    'tight_edge_ratio_5to6':c_tight,
                    'section_log_growth_at_edge_5to6':val56,
                    'section_radii_at_edge':detail['rs'].tolist(),
                    'sections_model_time':detail['ts'].tolist(),
                    'relative_window_sensitivity':abs(c34-c56)/c56,
                    'tight_relative_sensitivity':abs(c_tight-c56)/c56,
                    'pulse_offset_modal_amplitude':float(abs(np.vdot(m.p,detail['x0']-m.xH)))})
            except Exception as exc:
                row['status']='failed'; row['failure_reason']=f'{type(exc).__name__}: {exc}'
            rows.append(row)
            # Persist after every cell so a later error does not erase completed cases.
            with (OUT/'boundary_edges.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            (OUT/'boundary_edges.json').write_text(json.dumps({
                'source':'Chen-Miller 2020 published single-unit ON Hopf; fixed I_H, beta/mu, positive rectangular pulse',
                'period_model_time':m.period,'pulse_durations_model_time':[2.5,5,10,20],
                'mu_values':[.999,.9999],
                'method':'local root of positive-oriented Poincare-section log modal-radius increment; compare crossings 3-4 and 5-6; DOP853 tight and tighter tolerance/step; all failures retained',
                'uniqueness_claim':False,'rows':rows},indent=2),encoding='utf-8')
print(f"rows {len(rows)}; failed {sum(row['status']!='root_found' for row in rows)}")
for row in rows:
    print(row['mu'],row['duration_model_time'],row['arm'],row.get('edge_ratio_to_rho_over_g_5to6'),row.get('edge_ratio_to_rho_over_g_3to4'),row.get('tight_edge_ratio_5to6'),row['status'],row['bracket_used'],row['failure_reason'])
