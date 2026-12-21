import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

BASE=Path(__file__).resolve().parents[1]/'open_loop'/'chen_miller_hopf'
S=json.loads((BASE/'results.json').read_text())
P,H,M,U,K=S['parameters'],S['published_hopf_calibration'],S['modes'],S['unfolding'],S['kuznetsov']
a,b,w,theta,alpha,beta=P['a'],P['b'],P['w'],P['theta'],P['alpha'],P['beta']
I0=H['I_H']; rH=H['selected_admissible_on_rate']; sH=H['s']; dH=H['d']; k=P['k']; omega=M['omega']; period=2*math.pi/omega
xH=np.array([rH,sH,dH])
p=np.array([complex(*v) for v in M['p']]); q=np.array([complex(*v) for v in M['q']])
alpha_prime=U['alpha_prime_shared']; l1={'native':K['native']['l1'],'fixed':K['fixed_clock']['l1']}

def sig(x):
    return 1/(1+math.exp(-x))
def rhs(t,x,arm,mu,drive):
    r,s,d=x; beta_mu=beta/mu
    phi=sig(w*s-theta+I0+drive)
    dr=-r+phi
    ds=alpha*(-s+b*r*d*(1-s))
    if arm=='native': dd=beta_mu*(1-d-a*r*d)
    else: dd=beta_mu*k*d*(1-(1+a*r)*d)
    return np.array([dr,ds,dd])
def jac(x,arm,mu):
    r,s,d=x; sg=sig(w*s-theta+I0); bm=beta/mu
    J=np.array([[-1,w*sg*(1-sg),0],[alpha*b*d*(1-s),-alpha*(1+b*r*d),alpha*b*r*(1-s)],[0,0,0.]])
    if arm=='native': J[2]=[-bm*a*d,0,-bm*(1+a*r)]
    else: J[2]=[-bm*k*a*d*d,0,bm*k*(1-2*(1+a*r)*d)]
    return J

def pulse_map(arm,mu,D,amp,rtol=2e-12,atol=2e-14,max_step=None):
    if max_step is None: max_step=min(.25,D/10)
    sol=solve_ivp(lambda t,x:rhs(t,x,arm,mu,amp),(0,D),xH,method='DOP853',rtol=rtol,atol=atol,max_step=max_step)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y[:,-1]
def crossings(arm,mu,D,amp,n=6,rtol=3e-12,atol=3e-14,max_step=None):
    if max_step is None: max_step=period/80
    x0=pulse_map(arm,mu,D,amp,rtol=rtol,atol=atol)
    def section(t,x): return float(np.imag(np.vdot(p,x-xH)))
    def ev(t,x): return section(t,x)
    ev.direction=1; ev.terminal=False
    sol=solve_ivp(lambda t,x:rhs(t,x,arm,mu,0.),(1e-7, max(2*D+8*period,8*period)),x0,
       method='DOP853',rtol=rtol,atol=atol,max_step=max_step,events=ev,dense_output=False)
    if not sol.success: raise RuntimeError(sol.message)
    ts=sol.t_events[0]; xs=sol.y_events[0]
    rs=np.array([abs(np.vdot(p,x-xH)) for x in xs])
    if len(rs)<n: return {'ts':ts,'rs':rs,'x0':x0,'success':False}
    # compare the 3->4 and 5->6 log radial increments, avoiding the first 2 transients
    return {'ts':ts[:n],'rs':rs[:n],'x0':x0,'success':True,
            'growth_34':math.log(rs[3]/rs[2]),'growth_56':math.log(rs[5]/rs[4])}

def main():
  for mu in [.999,.9999]:
    delta=1-mu
    rho={arm:math.sqrt(-alpha_prime*(mu-1)/(omega*l1[arm])) for arm in l1}
    print('mu',mu,'period',period,'rho',rho)
    for D in [2.5,5,10,20]:
      A=jac(xH,'native',mu); B=np.array([rH*(1-rH),0,0.]); aug=np.zeros((4,4)); aug[:3,:3]=A; aug[:3,3]=B
      from scipy.linalg import expm
      v=expm(aug*D)[:3,3]; g=abs(np.vdot(p,v));
      print(' D',D,'g',g,'pred amp', {arm:rho[arm]/g for arm in rho})
      for arm in l1:
        print('  ',arm)
        for c in [.5,.9,1.,1.1,1.5]:
          amp=c*rho[arm]/g
          dat=crossings(arm,mu,D,amp)
          print(c,'ngrowth',dat.get('growth_34'),dat.get('growth_56'),'rs',dat['rs'][:6])
if __name__=='__main__':main()
