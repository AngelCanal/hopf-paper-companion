"""Independent smaller-amplitude-step refinement near the connected cycle fold."""
import json
from pathlib import Path

import numpy as np

import continue_cycle_branch as c

OUT=Path(__file__).resolve().parent
p=c.family.construct(c.EPSILON)
_,_,_,ell=c.hopf_phase_row(p)
data=json.loads((OUT/'continuation_results.json').read_text())
points=[q for q in data['points'] if 'x0' in q and 'mu' in q]
j=int(np.argmin([q['mu'] for q in points]))
left,right=points[j-1],points[j+1]

def state(pt): return np.r_[pt['x0'],pt['period'],pt['mu']].astype(float)
def branch_slope(u,A):
    F,M,n=c.equations(u,A,ell,p,True)
    e=np.zeros(c.D+2);e[-1]=1
    du=np.linalg.solve(M,e)
    return float(du[c.D+1]),float(np.linalg.norm(F,np.inf)),n

grid=np.arange(left['amplitude'],right['amplitude']+1e-12,0.0025)
for pt in (left,right):
    s,r,n=branch_slope(state(pt),float(pt['amplitude']))
    pt['slope_dmu_dA']=s
refined=[{**left,'u':state(left).tolist()}]
u0=state(left)
for A in grid[1:]:
    if len(refined)>=2:
        prev,prev2=refined[-1],refined[-2]
        pred=np.asarray(prev['u'])+(np.asarray(prev['u'])-np.asarray(prev2['u']))/(prev['amplitude']-prev2['amplitude'])*(A-prev['amplitude'])
    else:
        frac=(A-left['amplitude'])/(right['amplitude']-left['amplitude'])
        pred=(1-frac)*state(left)+frac*state(right)
    u,info=c.correct(pred,float(A),ell,p)
    slope,resid,nfev=branch_slope(u,float(A))
    refined.append({'amplitude':float(A),'mu':float(u[c.D+1]),'period':float(u[c.D]),
                    'u':u.tolist(),'slope_dmu_dA':slope,'residual_inf':resid,
                    'corrector':info})

bracket=None
for a,b in zip(refined,refined[1:]):
    if a['slope_dmu_dA']<=0<=b['slope_dmu_dA']:
        bracket=(a,b);break
if bracket is None: raise RuntimeError('fine grid did not bracket a turning point')
a,b=bracket
lo,hi=a['amplitude'],b['amplitude']; slo=a['slope_dmu_dA']
for _ in range(10):
    A=(lo+hi)/2
    fr=(A-a['amplitude'])/(b['amplitude']-a['amplitude'])
    pred=(1-fr)*np.asarray(a['u'])+fr*np.asarray(b['u'])
    u,info=c.correct(pred,A,ell,p)
    slope,resid,nfev=branch_slope(u,A)
    if slo*slope<=0: hi=A
    else: lo=A;slo=slope
A=(lo+hi)/2
fr=(A-a['amplitude'])/(b['amplitude']-a['amplitude'])
pred=(1-fr)*np.asarray(a['u'])+fr*np.asarray(b['u'])
u,info=c.correct(pred,A,ell,p)
slope,resid,nfev=branch_slope(u,A)
x0,T,mu=u[:c.D],float(u[c.D]),float(u[c.D+1])
xT,_,_,_,_=c.integrate_sensitivities(x0,T,mu,p)
orbit=c.solve_ivp(lambda t,x:c.family.rhs(x,p,mu,c.ARM),(0,T),x0,
    method='DOP853',rtol=2e-11,atol=2e-13,dense_output=True,max_step=T/240)
yy=orbit.sol(np.linspace(0,T,2001))
Re,Ie,Ze=yy[:c.N],yy[c.N:2*c.N],yy[2*c.N:]
effE=-.05+.25*Re;effI=-.05+.25*Ie
margin=min(float(np.min(effE+.2)),float(np.min(.6-effE)),
           float(np.min(effI+.2)),float(np.min(.6-effI)))
result={'method':'connected amplitude continuation at 0.0025 increments, then bordered dmu/dA zero solve',
 'seed_amplitude_interval':[left['amplitude'],right['amplitude']],
 'fine_step':0.0025,'fine_samples':[{'amplitude':v['amplitude'],'mu':v['mu'],'dmu_dA':v['slope_dmu_dA'],'residual_inf':v.get('residual_inf')} for v in refined],
 'fold':{'amplitude':A,'mu':mu,'period':T,'delta_from_muH':1-mu/c.MUH,
         'dmu_dA':slope,'bracket_width':hi-lo,'correction_residual_inf':resid,
         'closure_inf':float(np.linalg.norm(xT-x0,np.inf)),
         'min_resource_b_dense_2001':float(np.min(p['b0'][:,None]-Ze)),
         'effective_input_minmax_E_dense_2001':[float(np.min(effE)),float(np.max(effE))],
         'effective_input_minmax_I_dense_2001':[float(np.min(effI)),float(np.max(effI))],
         'minimum_affine_domain_margin_dense_2001':margin,
         'floquet':c.floquet_check(x0,T,mu,p),'corrector':info,
         'initial_state_deviation_R_I_z':x0.tolist()}}
(OUT/'fold_refinement.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'fold':{k:v for k,v in result['fold'].items() if k!='initial_state_deviation_R_I_z'},
                  'fine_step':result['fine_step'],'n_points':len(refined)},indent=2))
