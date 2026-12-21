"""One preselected D=10 pulse between the independently estimated local edges."""
import csv,json,math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import probe_pulse_map as m
OUT=Path(__file__).resolve().parent
edges=list(csv.DictReader((OUT/'boundary_edges.csv').open(encoding='utf-8')))
sel=[x for x in edges if x['mu']=='0.999' and x['duration_model_time']=='10.0']
edge_amp={x['arm']:float(x['edge_amplitude_from_5to6']) for x in sel}
amp=math.sqrt(edge_amp['native']*edge_amp['fixed'])
# positive equilibria solve the shared DC relation, at the fixed source I_H
c=m.a+m.b
crit=sorted(float(z.real) for z in np.roots([c*c+m.w*m.b,2*c-m.w*m.b,1]) if abs(z.imag)<1e-12 and 0<z.real<1)
def resid(r):
 s=m.b*r/(1+c*r)
 return math.log(r/(1-r))-m.w*s+m.theta-m.I0
bounds=[1e-12,*crit,1-1e-12]
eqs=[]
for lo,hi in zip(bounds[:-1],bounds[1:]):
 r=brentq(resid,lo,hi,xtol=1e-14); s=m.b*r/(1+c*r); d=1/(1+m.a*r); eqs.append(np.array([r,s,d]))
OFF,MIDDLE,ON=eqs
mu=.999; D=10.; Tmax=None
J=m.jac(ON,'native',mu); stable=[-float(x.real) for x in np.linalg.eigvals(J) if x.real < -1e-10];Tmax=16/min(stable)
results=[]
for arm in ('native','fixed'):
 x0=m.pulse_map(arm,mu,D,amp)
 t_eval=np.arange(0,math.ceil(Tmax)+1,dtype=float)
 sol=solve_ivp(lambda t,x:m.rhs(t,x,arm,mu,0.),(0.,float(t_eval[-1])),x0,method='DOP853',
   t_eval=t_eval,rtol=2e-10,atol=2e-12,max_step=1.)
 if not sol.success: raise RuntimeError(sol.message)
 X=sol.y.T
 vals=[]
 for label,e in (('OFF',OFF),('ON',ON)):
  dist=np.max(np.abs(X-e),axis=1)
  fn=np.array([np.max(np.abs(m.rhs(0.,x,arm,mu,0.))) for x in X])
  good=(dist<1e-6)&(fn<1e-8)
  # All sample points in a 250-unit trailing window must pass both limits.
  width=251; runs=np.convolve(good.astype(int),np.ones(width,dtype=int),mode='valid')
  idx=np.flatnonzero(runs==width)
  vals.append((label,dist,fn,idx[0] if len(idx) else None))
 found=[x for x in vals if x[3] is not None]
 fate=min(found,key=lambda z:z[3])[0] if found else 'censored'
 target=OFF if fate=='OFF' else ON
 dfinal=np.max(np.abs(X[-251:]-target),axis=1)
 rfinal=np.array([np.max(np.abs(m.rhs(0.,x,arm,mu,0.))) for x in X[-251:]])
 results.append({'arm':arm,'mu':mu,'pulse_duration_model_time':D,'pulse_duration_seconds':D*.01,
  'pulse_delta_I':amp,'edge_native_delta_I':edge_amp['native'],'edge_fixed_delta_I':edge_amp['fixed'],
  'edge_geometric_mean':amp,'Tmax_model_time':Tmax,'Tmax_seconds':Tmax*.01,
  'status':fate,'window_start_model_time':(float(next(x[3] for x in found if x[0]==fate)) if found else None),
  'classification_time_model_time':((float(next(x[3] for x in found if x[0]==fate))+250.) if found else None),
  'classification_time_seconds':((float(next(x[3] for x in found if x[0]==fate))+250.)*.01 if found else None),
  'final_250_model_unit_max_distance':float(np.max(dfinal)),
  'final_250_model_unit_max_rhs_inf':float(np.max(rfinal)),
  'final_250_model_unit_min_distance':float(np.min(dfinal)),
  'pulse_offset_distance_from_on_inf':float(np.max(np.abs(x0-ON))),
  'states_sampled_in_unit_interval':bool(np.min(X)>=-1e-12 and np.max(X)<=1+1e-12),
  'solver_success':bool(sol.success),'rhs_evaluations':int(sol.nfev),'message':sol.message})
(Path(OUT/'out_of_duration_check.json')).write_text(json.dumps({'selection':'geometric mean of independently estimated local D=10 edge amplitudes at mu=.999; selected before these trajectory outcomes','equilibria':{'OFF':OFF.tolist(),'middle':MIDDLE.tolist(),'ON':ON.tolist()},'results':results},indent=2),encoding='utf-8')
with (OUT/'out_of_duration_check.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print(json.dumps(results,indent=2))
