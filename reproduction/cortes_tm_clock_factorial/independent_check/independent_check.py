"""Independent high-precision Kuznetsov l1 audit for Cortes TM 2x2 clock arms.
Uses only the two source-root E brackets in cortes_tm_clock_feasibility.md.
No trajectories; physical time in seconds.
"""
from pathlib import Path
import json
import mpmath as mp
import sympy as sp

mp.mp.dps = 65
# Cortes et al. 2013 Table S1 / Fig. 2, SI source model (physical seconds, Hz).
tauE = mp.mpf('0.013')
tauD = mp.mpf('0.200')
tauF = mp.mpf('1.500')
U = mp.mpf('0.3')
Jrec = mp.mpf('3.07')
alpha = mp.mpf('1.5')

E, x, u, I0, xH, uH = sp.symbols('E x u I0 xH uH', real=True)
se = sp.Integer(13) / 1000
sd = sp.Rational(1,5)
sf = sp.Rational(3,2)
Us = sp.Rational(3,10)
Js = sp.Rational(307,100)
a_sym = sp.Rational(3,2)
soft = a_sym * sp.log(1 + sp.exp((Js*u*x*E + I0)/a_sym))
Fbase = sp.Matrix([
    (-E + soft)/se,
    (1-x)/sd - u*E*x,
    Us*E*(1-u) - (u-Us)/sf,
])
arms = {
    'native_native': (0,0),
    'depression_fixed': (1,0),
    'facilitation_fixed': (0,1),
    'both_fixed': (1,1),
}
exprs = {}
for arm, (dfix, ffix) in arms.items():
    Mx = x/xH if dfix else sp.Integer(1)
    Mu = (1-u)/(1-uH) if ffix else sp.Integer(1)
    F = sp.Matrix([Fbase[0], Mx*Fbase[1], Mu*Fbase[2]])
    Jsp = F.jacobian([E,x,u])
    Hsp = [[[sp.diff(F[i], [E,x,u][j], [E,x,u][k]) for k in range(3)] for j in range(3)] for i in range(3)]
    Csp = [[[[sp.diff(F[i], [E,x,u][j], [E,x,u][k], [E,x,u][ell]) for ell in range(3)] for k in range(3)] for j in range(3)] for i in range(3)]
    exprs[arm] = {
        'F': sp.lambdify((E,x,u,I0,xH,uH), list(F), modules='mpmath'),
        'J': sp.lambdify((E,x,u,I0,xH,uH), Jsp.tolist(), modules='mpmath'),
        'H': sp.lambdify((E,x,u,I0,xH,uH), Hsp, modules='mpmath'),
        'C': sp.lambdify((E,x,u,I0,xH,uH), Csp, modules='mpmath'),
    }

def mpvec(values): return mp.matrix([mp.mpf(v) for v in values])
def state_from_E(ev):
    uv = U*(1+tauF*ev)/(1+U*tauF*ev)
    xv = 1/(1+tauD*uv*ev)
    z = alpha*mp.log(mp.expm1(ev/alpha))
    iv = z - Jrec*uv*xv*ev
    return xv, uv, iv

def jmat(arm, ev, iv, xcal, ucal):
    xv, uv, _ = state_from_E(ev)
    return mp.matrix(exprs[arm]['J'](ev,xv,uv,iv,xcal,ucal))

def hopf_invariant(ev):
    xv, uv, iv = state_from_E(ev)
    A = jmat('native_native',ev,iv,xv,uv)
    c2 = -tr(A)
    c1 = (tr(A)**2-tr(A*A))/2
    c0 = -mp.det(A)
    return c2*c1-c0

def tr(M): return sum(M[i,i] for i in range(M.rows))

roots=[]
for name, guess in [('high_E_source_H1',mp.mpf('7.30187589')),('low_E_source_H2',mp.mpf('3.67531905'))]:
    ev=mp.findroot(hopf_invariant,(guess-mp.mpf('0.01'),guess+mp.mpf('0.01')),solver='secant')
    xv,uv,iv=state_from_E(ev)
    A=jmat('native_native',ev,iv,xv,uv)
    c2=-tr(A); c1=(tr(A)**2-tr(A*A))/2; c0=-mp.det(A)
    omega=mp.sqrt(c1)
    roots.append(dict(name=name,E=ev,x=xv,u=uv,I0=iv,A=A,omega=omega,c2=c2,c1=c1,c0=c0))

def tensors(arm, root):
    ev,xcal,ucal,iv=root['E'],root['x'],root['u'],root['I0']
    xx,uu,_=state_from_E(ev)
    args=(ev,xx,uu,iv,xcal,ucal)
    H=exprs[arm]['H'](*args); C=exprs[arm]['C'](*args)
    return H,C

def contract2(H,a,b):
    return mp.matrix([sum(H[i][j][k]*a[j]*b[k] for j in range(3) for k in range(3)) for i in range(3)])
def contract3(C,a,b,c):
    return mp.matrix([sum(C[i][j][k][ell]*a[j]*b[k]*c[ell] for j in range(3) for k in range(3) for ell in range(3)) for i in range(3)])
def inner(a,b): return sum(mp.conj(a[i])*b[i] for i in range(3))
def eigpair(A, target):
    vals, vecs=mp.eig(A,left=False,right=True)
    ix=min(range(3), key=lambda i:abs(vals[i]-target))
    return vals[ix],mp.matrix(vecs[:,ix])
def l1_of_arm(arm,root):
    A=root['A']; w=root['omega']; iw=mp.j*w
    lam,q=eigpair(A,iw)
    q=q/mp.sqrt(inner(q,q))
    lamL,p=eigpair(A.T,-iw)
    pq=inner(p,q)
    p=p/mp.conj(pq)
    H,C=tensors(arm,root)
    qb=mp.matrix([mp.conj(v) for v in q])
    h11=mp.lu_solve(A,contract2(H,q,qb))
    h20=mp.lu_solve(2*iw*mp.eye(3)-A,contract2(H,q,q))
    G=contract3(C,q,q,qb)-2*contract2(H,q,h11)+contract2(H,qb,h20)
    val=mp.re(inner(p,G))/(2*w)
    return val, {'lambda_plus':lam,'lambda_minus_left':lamL,'norm_q':mp.sqrt(inner(q,q)),'pstarq':inner(p,q),'resid_q':mp.norm(A*q-iw*q),'resid_p':mp.norm(A.T*p+iw*p),'q':q,'p':p}

def alpha_I0(arm,root):
    ev=root['E']; xcal,ucal=root['x'],root['u']
    def along(Ev):
        xv,uv,iv=state_from_E(Ev)
        return mp.matrix(exprs[arm]['J'](Ev,xv,uv,iv,xcal,ucal))
    Iprime=mp.diff(lambda e:state_from_E(e)[2],ev)
    Aprime=mp.matrix([[mp.diff(lambda e,i=i,j=j:along(e)[i,j],ev) for j in range(3)] for i in range(3)])
    iw=mp.j*root['omega']; _,q=eigpair(root['A'],iw); q=q/mp.sqrt(inner(q,q)); _,p=eigpair(root['A'].T,-iw); p=p/mp.conj(inner(p,q))
    dA=Aprime/Iprime
    return mp.re(inner(p,dA*q)),Iprime,Aprime

def alpha_tauE(root):
    A=root['A']; iw=mp.j*root['omega']; _,q=eigpair(A,iw); q=q/mp.sqrt(inner(q,q)); _,p=eigpair(A.T,-iw); p=p/mp.conj(inner(p,q))
    Amu=mp.zeros(3)
    for j in range(3): Amu[0,j]=-A[0,j]
    return mp.re(inner(p,Amu*q))

out={'source':'Cortes et al. 2013 Table S1 / Fig. 2; equations in physical seconds','coefficient_convention':'Kuznetsov l1 = Re[p*(C(q,q,qbar)-2B(q,A^-1 B(q,qbar))+B(qbar,(2iωI-A)^-1 B(q,q)))]/(2ω), ||q||2=1, p*q=1','precision_dps':mp.mp.dps,'roots':[]}
for root in roots:
 A=root['A']; maxJ=mp.mpf(0)
 arm_rows=[]
 alphas={}
 for arm in arms:
    Aa=jmat(arm,root['E'],root['I0'],root['x'],root['u'])
    maxJ=max(maxJ,max(abs(Aa[i,j]-A[i,j]) for i in range(3) for j in range(3)))
    l1,evdata=l1_of_arm(arm,root)
    aI,Iprime,Aprime=alpha_I0(arm,root)
    alphas[arm]=aI
    arm_rows.append({'arm':arm,'l1':mp.nstr(l1,30),'l1_sign':'positive' if l1>0 else 'negative','alpha_I0':mp.nstr(aI,30),'I0prime_dI_dE':mp.nstr(Iprime,30),'lambda3':mp.nstr(-root['c2'],30),'q_eig_resid':mp.nstr(evdata['resid_q'],8),'p_eig_resid':mp.nstr(evdata['resid_p'],8),'pstarq':mp.nstr(evdata['pstarq'],12)})
 eigs=mp.eig(A,left=False,right=False)
 mu_a=alpha_tauE(root)
 out['roots'].append({'name':root['name'],'E_Hz':mp.nstr(root['E'],40),'I0_Hz':mp.nstr(root['I0'],40),'x_star':mp.nstr(root['x'],35),'u_star':mp.nstr(root['u'],35),'omega_rad_s':mp.nstr(root['omega'],35),'hopf_invariant':mp.nstr(hopf_invariant(root['E']),8),'char_coefficients_c2_c1_c0':[mp.nstr(root[k],25) for k in ['c2','c1','c0']],'source_eigenvalues':[mp.nstr(z,20) for z in eigs],'lambda3':mp.nstr(-root['c2'],30),'max_arm_jacobian_difference':mp.nstr(maxJ,8),'alpha_tauE_shared':mp.nstr(mu_a,30),'arms':arm_rows})

outpath=Path(__file__).parent/'independent_check.json'
outpath.write_text(json.dumps(out,indent=2),encoding='utf-8')
with (Path(__file__).parent/'independent_check.csv').open('w',encoding='utf-8',newline='') as f:
    import csv
    w=csv.DictWriter(f,fieldnames=['root','E_Hz','I0_Hz','arm','l1','l1_sign','alpha_I0','I0prime_dI_dE','lambda3','q_eig_resid','p_eig_resid','pstarq','max_arm_jacobian_difference','alpha_tauE_shared'])
    w.writeheader()
    for r in out['roots']:
      for a in r['arms']:
        w.writerow({'root':r['name'],'E_Hz':r['E_Hz'],'I0_Hz':r['I0_Hz'],**a,'max_arm_jacobian_difference':r['max_arm_jacobian_difference'],'alpha_tauE_shared':r['alpha_tauE_shared']})
print(json.dumps(out,indent=2))
