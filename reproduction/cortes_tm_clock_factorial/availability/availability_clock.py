"""Cortes et al. (2013) physical-availability clock R2 reproduction.

Uses exact source parameter rationals for symbolic jets; calibrates the
availability fixed-rate law at each exact Hopf. Run: python availability_clock.py
Dependencies: sympy, numpy, scipy.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
# Table S1/Fig. 2 exact decimal values as rationals.
a=sp.Rational(3,2); tauE=sp.Rational(13,1000); tauD=sp.Rational(1,5)
tauF=sp.Rational(3,2); U=sp.Rational(3,10); J=sp.Rational(307,100)
E,x,u,I0,xH,uH=sp.symbols('E x u I0 xH uH', real=True)
soft=a*sp.log(1+sp.exp((J*u*x*E+I0)/a))
FN=(1-x)/tauD-u*E*x
Fu=U*E*(1-u)-(u-U)/tauF
# Physical seconds, as in the source; F_A = (1+tauD*u_H*E_H)/(1+tauD*uE) F_N.
k=sp.symbols('k', real=True)
FA=k/(1+tauD*u*E)*FN
FIELDS={'N':sp.Matrix([(-E+soft)/tauE,FN,Fu]),
        'F':sp.Matrix([(-E+soft)/tauE,(x/xH)*FN,Fu]),
        'A':sp.Matrix([(-E+soft)/tauE,FA,Fu])}
V=(E,x,u)

# Compile the symbolic derivatives once for all three laws.
JET={}
for arm,F in FIELDS.items():
    Jsp=F.jacobian(V)
    Hsp=[[[sp.diff(F[i],V[j],V[k0]) for k0 in range(3)] for j in range(3)] for i in range(3)]
    Csp=[[[[sp.diff(F[i],V[j],V[k0],V[l]) for l in range(3)] for k0 in range(3)] for j in range(3)] for i in range(3)]
    JET[arm]=tuple(sp.lambdify((E,x,u,I0,xH,uH,k), z, 'numpy') for z in (F,Jsp,Hsp,Csp))

def state(Ev):
    uv=float(sp.Rational(3,10))*(1+1.5*Ev)/(1+float(sp.Rational(3,10))*1.5*Ev)
    xv=1/(1+.2*uv*Ev)
    iv=1.5*np.log(np.expm1(Ev/1.5))-3.07*uv*xv*Ev
    return np.array([Ev,xv,uv]),iv

def hopf_invariant(Ev):
    p,iv=state(Ev); A=np.asarray(JET['N'][1](*p,iv,p[1],p[2],1.0),float)
    tr=np.trace(A); c1=(tr*tr-np.trace(A@A))/2; c2=-tr; c0=-np.linalg.det(A)
    return c2*c1-c0

def contract2(T,v,w): return np.einsum('ijk,j,k->i',T,v,w)
def contract3(T,v,w,z): return np.einsum('ijkl,j,k,l->i',T,v,w,z)
def mode(A):
    vals,vec=np.linalg.eig(A); idx=min((i for i,z in enumerate(vals) if z.imag>0),key=lambda i:abs(vals[i].real))
    lam=vals[idx]; q=vec[:,idx]; q*=np.exp(-1j*np.angle(q[np.argmax(abs(q))])); q/=np.linalg.norm(q)
    valsL,vecL=np.linalg.eig(A.T); j=int(np.argmin(abs(valsL+lam))); p=vecL[:,j]; p*=np.conj(1/np.vdot(p,q))
    return lam,q,p,vals

def coefficient(A,B,C,lam,q,p):
    w=lam.imag
    h11=np.linalg.solve(A,contract2(B,q,np.conj(q)))
    h20=np.linalg.solve(2j*w*np.eye(3)-A,contract2(B,q,q))
    G=np.vdot(p,contract3(C,q,q,np.conj(q))-2*contract2(B,q,h11)+contract2(B,np.conj(q),h20))
    return float(G.real/(2*w))

def direct_return(field,q,p,w,amp):
    period=2*np.pi/w
    def section(t,y): return np.imag(np.vdot(p,y))
    section.direction=1
    sol=solve_ivp(field,(0,8.5*period),2*amp*q.real,method='DOP853',rtol=3e-13,atol=2e-16,max_step=period/120,events=section)
    if not sol.success or len(sol.y_events[0])<8: raise RuntimeError(f"section crossings: {len(sol.y_events[0])}")
    vals=np.abs(np.array([np.vdot(p,y) for y in sol.y_events[0]]))
    prev,cur=vals[-2:]
    return float(np.log(cur/prev)/(2*np.pi*prev**2)),len(vals)

def main():
    roots=[]
    # Brackets centered on the source-identified low/high Hopfs; exact Table S1 parameters.
    for tag,bracket,pubI in [('high_rate',(7.28,7.36),-1.15),('low_rate',(3.62,3.71),-1.84)]:
        Eh=brentq(hopf_invariant,*bracket,xtol=5e-15,rtol=1e-14)
        point,Ih=state(Eh); xh,uh=point[1:]
        kval=1+.2*uh*Eh
        mats={}
        for arm in ('N','F','A'):
            vals=JET[arm]
            ff=np.asarray(vals[0](*point,Ih,xh,uh,kval),float).reshape(3)
            Aj=np.asarray(vals[1](*point,Ih,xh,uh,kval),float)
            B=np.asarray(vals[2](*point,Ih,xh,uh,kval),float)
            C=np.asarray(vals[3](*point,Ih,xh,uh,kval),float)
            mats[arm]=(ff,Aj,B,C)
        A=mats['N'][1]; lam,q,p,eigs=mode(A)
        # continuation along exact positive branch with calibration constants fixed
        slopes={}
        def eig_at(Ev,arm):
            pp,ii=state(Ev); Aj=np.asarray(JET[arm][1](*pp,ii,xh,uh,kval),float)
            return min((z for z in np.linalg.eigvals(Aj) if z.imag>0),key=lambda z:abs(z.imag-lam.imag))
        slope_refinement={}
        for arm in ('N','F','A'):
            def slope(h):
                rp=(eig_at(Eh+h,arm).real-eig_at(Eh-h,arm).real)/(2*h)
                ip=(state(Eh+h)[1]-state(Eh-h)[1])/(2*h)
                return float(rp/ip)
            fine,coarse=slope(2e-5),slope(4e-5)
            slopes[arm]=fine
            slope_refinement[arm]=abs(fine-coarse)
        result={'name':tag,'E_Hz':Eh,'I0_Hz':Ih,'difference_vs_printed_I0_Hz':Ih-pubI,
          'x_H':xh,'u_H':uh,'availability_multiplier_at_H':kval,
          'equilibrium_rhs_max_abs':float(max(np.max(abs(mats[z][0])) for z in mats)),
          'common_jacobian_max_difference':float(max(np.max(abs(mats['N'][1]-mats[arm][1])) for arm in ('F','A'))),
          'common_frequency_rad_s':float(lam.imag),'common_frequency_Hz':float(lam.imag/(2*np.pi)),
          'common_eigenvalues_per_s':[[float(z.real),float(z.imag)] for z in eigs],
          'transverse_real_per_s':float(min(eigs,key=lambda z:abs(z.imag)).real),
          'crossing_slope_dReLambda_dI0_per_s_per_Hz':slopes,
          'crossing_slope_step_refinement_abs_difference':slope_refinement,
          'l1_invariant_under_uniform_time_rescaling':{arm:coefficient(mats[arm][1],mats[arm][2],mats[arm][3],lam,q,p) for arm in mats},
          'mode_right_residual':float(np.linalg.norm(A@q-lam*q)),
          'mode_left_residual':float(np.linalg.norm(A.T@p+lam*p)),
          'pstarq':[float(np.vdot(p,q).real),float(np.vdot(p,q).imag)]}
        if tag=='high_rate':
            # Integrate full Cortes field in deviations (rate, depression, facilitation), retaining native facilitation.
            e0,x0,u0=map(float,point); te,td,tf,uu,jj,aa=.013,.2,1.5,.3,3.07,1.5
            slope=-np.expm1(-e0/aa); cal=kval
            def make_field(arm):
                def f(t,y):
                    de,dx,du=y
                    dp=uh*xh*de+Eh*xh*du+Eh*uh*dx+uh*de*dx+xh*de*du+Eh*dx*du+de*dx*du
                    drive=aa*np.log1p(slope*np.expm1(jj*dp/aa))
                    rate=(-de+drive)/te
                    native=-dx/td-(dp)
                    if arm=='N': depression=native
                    elif arm=='F': depression=(x0+dx)/x0 * native
                    else: depression=cal/(1+td*(u0+du)*(e0+de)) * native
                    facil=uu*(e0+de)*(1-u0-du)-(u0+du-uu)/tf
                    return (rate,depression,facil)
                return f
            direct={}
            for arm in ('N','F','A'):
                direct[arm]={}
                for amp in (1e-3,5e-4):
                    val,n=direct_return(make_field(arm),q,p,lam.imag,amp)
                    direct[arm][str(amp)]={'return_coefficient':val,'crossings':n}
            result['direct_full_field_poincare_returns']=direct
        roots.append(result)
    out={'source':'Cortes et al. 2013 PNAS, Table S1 / Fig. 2, native facilitation retained',
      'parameters':{'alpha':1.5,'tauE_s':.013,'J':3.07,'tauD_s':.2,'U':.3,'tauF_s':1.5},
      'time':'Physical seconds for eigenvalues, frequencies, and crossing slopes; E expressed in Hz. Model time is t_hat=t/tauE, so lambda_hat=tauE*lambda_physical; l1 is invariant under this uniform rescaling.',
      'availability_law':'F_A=[(1+tauD*u_H*E_H)/(1+tauD*u*E)] F_N; positive multiplier preserves the full positive equilibrium branch; calibration frozen during I0 unfolding.',
      'reciprocal_law':'F_F=(x/x_H) F_N; calibration frozen during I0 unfolding.',
      'l1_convention':'Kuznetsov l1=Re<p,C(q,q,qbar)-2B(q,A^-1B(q,qbar))+B(qbar,(2i omega I-A)^-1B(q,q))>/(2omega), ||q||2=1, <p,q>=1.',
      'roots':roots}
    (HERE/'availability_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
