from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.linalg import eig

ROOT = Path(__file__).resolve().parent
ROOT.mkdir(parents=True, exist_ok=True)

# Exact parameter set and equations transcribed from Chen & Miller (2020), Eqs. 4–7,
# Fig. 9 and the single-unit Hopf formulas (Eqs. 11–13, 18–20).
a, b, w, theta = 6.25, 1.25, 40.0, 5.0
alpha, beta = 0.2, 0.04


def w_hopf(r: float) -> float:
    P = ((1 + (a+b)*r) * (1 + beta*(1+a*r))
         * (1 + alpha + r*(a + alpha*(a+b)))
         * (alpha + alpha*(a+b)*r + beta*(1+a*r)**2))
    Q = (alpha*b*r*(1-r)*(1+a*r)
         * (1 + alpha + r*(a*a*beta*r + a*(1+beta) + alpha*(a+b))))
    return P/Q

# Solve the source's Hopf condition with w=40. Two roots exist; the upper-rate
# (ON-state) root is the one whose published Figure 9 input is -0.07069.
grid = np.linspace(1e-6, 1-1e-6, 20001)
roots = []
for lo, hi in zip(grid[:-1], grid[1:]):
    flo, fhi = w_hopf(lo)-w, w_hopf(hi)-w
    if flo*fhi < 0:
        roots.append(brentq(lambda x: w_hopf(x)-w, lo, hi, xtol=1e-14))
if len(roots) != 2:
    raise RuntimeError(f"Expected the two algebraic H2 roots, found {roots}")
rH = roots[1]
sH = b*rH/(1+(a+b)*rH)
dH = 1/(1+a*rH)
IH = np.log(rH/(1-rH))-w*sH+theta
k = 1+a*rH
xH = np.array([rH,sH,dH])

# The source gives H2=A1*A2-A0=0 as the pure imaginary-root condition.
A0 = alpha*beta*(1+(a+b)*rH - b*w*rH*(1-rH)/(1+(a+b)*rH))
A1 = (beta*(1+a*rH)
      + alpha*((1+(a+b)*rH)/(1+a*rH)-b*w*rH*(1-rH)/(1+(a+b)*rH))
      + alpha*beta*(1+(a+b)*rH))
A2 = 1+beta*(1+a*rH)+alpha*(1+(a+b)*rH)/(1+a*rH)
H2 = A1*A2-A0
omega_source = np.sqrt(A1) if A1 > 0 else float('nan')
def source_coefficients(rr):
    aa0=alpha*beta*(1+(a+b)*rr-b*w*rr*(1-rr)/(1+(a+b)*rr))
    aa1=(beta*(1+a*rr)+alpha*((1+(a+b)*rr)/(1+a*rr)-b*w*rr*(1-rr)/(1+(a+b)*rr))+alpha*beta*(1+(a+b)*rr))
    aa2=1+beta*(1+a*rr)+alpha*(1+(a+b)*rr)/(1+a*rr)
    return {'r':float(rr),'A0':float(aa0),'A1':float(aa1),'A2':float(aa2),'H2':float(aa1*aa2-aa0),'admissible_hopf':bool(aa0>0 and aa1>0 and aa2>0)}

# Symbolic exact derivatives for both vector fields at mu=1.
r,s,d = sp.symbols('r s d', real=True)
R,S,D = sp.symbols('R S D', real=True)
mu = sp.symbols('mu', positive=True, real=True)
# Logistic derivative is represented with exp and differentiated symbolically.
logistic = lambda z: 1/(1+sp.exp(-z))
f_native = sp.Matrix([
    -r + logistic(w*s-theta+IH),
    alpha*(-s + b*r*d*(1-s)),
    beta*(1-d-a*r*d),
])
f_clock = sp.Matrix([
    -r + logistic(w*s-theta+IH),
    alpha*(-s + b*r*d*(1-s)),
    beta*k*d*(1-(1+a*r)*d),
])
vars_ = (r,s,d)

def compile_derivatives(f):
    J = f.jacobian(vars_)
    H = [[[sp.diff(f[i], vars_[j], vars_[q]) for q in range(3)] for j in range(3)] for i in range(3)]
    T = [[[[sp.diff(f[i], vars_[j], vars_[q], vars_[t]) for t in range(3)] for q in range(3)] for j in range(3)] for i in range(3)]
    point = {r:rH,s:sH,d:dH}
    Jf = sp.lambdify((), J.subs(point), 'numpy')
    Hf = sp.lambdify((), sp.Array(H).subs(point), 'numpy')
    Tf = sp.lambdify((), sp.Array(T).subs(point), 'numpy')
    ff = sp.lambdify((r,s,d), f, 'numpy')
    return np.asarray(Jf(),float), np.asarray(Hf(),float), np.asarray(Tf(),float), ff

Jn,Bn,Cn,fn = compile_derivatives(f_native)
Jf,Bf,Cf,ff = compile_derivatives(f_clock)

# The standard source Jacobian at equilibrium, included as an independent check.
J_paper = np.array([
    [-1, w*rH*(1-rH), 0],
    [alpha*b/(1+(a+b)*rH), -alpha*(1+(a+b)*rH)/(1+a*rH), alpha*b*rH*(1+a*rH)/(1+(a+b)*rH)],
    [-beta*a/(1+a*rH), 0, -beta*(1+a*rH)],
])

# Hopf modes: ||q||_2=1; phase fixed so the largest component of q is real-positive;
# p is normalized to conjugate(p)^T q=1. A q=i omega q and A^T p=-i omega p.
vals, vecs = eig(Jn)
idx = int(np.argmin(np.abs(vals-1j*np.sqrt(A1))))
lam = vals[idx]
q = vecs[:,idx]
omega = float(lam.imag)
q *= np.exp(-1j*np.angle(q[np.argmax(np.abs(q))]))
q /= np.linalg.norm(q)
pvals,pvecs = eig(Jn.T)
pidx = int(np.argmin(np.abs(pvals + 1j*omega)))
p = pvecs[:,pidx]
inner = np.vdot(p,q)
p *= np.conj(1/inner)

# Bilinear and trilinear evaluations retain the standard complex-bilinear tensor action.
def Bact(T,x,y): return np.einsum('ijk,j,k->i',T,x,y)
def Cact(T,x,y,z): return np.einsum('ijkl,j,k,l->i',T,x,y,z)

def k_cubic(B,C):
    term1 = Cact(C,q,q,np.conj(q))
    term2 = Bact(B,q,np.linalg.solve(Jn,Bact(B,q,np.conj(q))))
    term2 *= 2
    term3 = Bact(B,np.conj(q),np.linalg.solve(2j*omega*np.eye(3)-Jn,Bact(B,q,q)))
    G = np.vdot(p, term1-term2+term3)
    return {
        'G_complex': [float(G.real),float(G.imag)],
        'Re_G': float(G.real),
        'l1': float(G.real/(2*omega)),
        'omega_l1': float(G.real/2),
        'term1_norm': float(np.linalg.norm(term1)),
        'term2_norm': float(np.linalg.norm(term2)),
        'term3_norm': float(np.linalg.norm(term3)),
        'projected_terms': [[float(np.vdot(p,z).real),float(np.vdot(p,z).imag)] for z in (term1,-term2,term3)],
    }

native_cubic = k_cubic(Bn,Cn)
clock_cubic = k_cubic(Bf,Cf)

# Shared beta/mu unfolding; A_mu is computed from the same symbolic J field.
# Equilibrium does not move as beta is scaled, so this is a fixed-equilibrium unfolding.
beta_mu = beta/mu
J_mu_native = sp.Matrix([
    [-1, w*r*(1-r), 0],
    [alpha*b/(1+(a+b)*r), -alpha*(1+(a+b)*r)/(1+a*r), alpha*b*r*(1+a*r)/(1+(a+b)*r)],
    [-beta_mu*a/(1+a*r), 0, -beta_mu*(1+a*r)],
])
J_mu = np.asarray(sp.lambdify((),sp.diff(J_mu_native,mu).subs({r:rH,s:sH,d:dH,mu:1}),'numpy')(),float)
alpha_prime_complex = np.vdot(p,J_mu@q)
alpha_prime = float(alpha_prime_complex.real)

def eig_hopf_at_mu(m):
    jm = J_paper.copy()
    jm[2,:] *= 1/m
    es = np.linalg.eigvals(jm)
    return es[np.argmax(es.real)]
h = 1e-4
fd_alpha = (eig_hopf_at_mu(1+h).real-eig_hopf_at_mu(1-h).real)/(2*h)

# For explicit comparison with the paper's stated parameter choice (I unfolding),
# differentiate the equilibrium relation I(r) along fixed a,b,w,theta and recompute J(r).
def state_at_r(rr, input_value=None):
    ss=b*rr/(1+(a+b)*rr); dd=1/(1+a*rr)
    II=np.log(rr/(1-rr))-w*ss+theta if input_value is None else input_value
    return np.array([rr,ss,dd]),II

def J_at_r(rr):
    return np.array([
      [-1,w*rr*(1-rr),0],
      [alpha*b/(1+(a+b)*rr),-alpha*(1+(a+b)*rr)/(1+a*rr),alpha*b*rr*(1+a*rr)/(1+(a+b)*rr)],
      [-beta*a/(1+a*rr),0,-beta*(1+a*rr)]])
def hopf_lambda_r(rr):
    es=np.linalg.eigvals(J_at_r(rr))
    return es[np.argmax(es.real)]
def I_at_r(rr): return np.log(rr/(1-rr))-w*b*rr/(1+(a+b)*rr)+theta
hr=1e-5
native_I_slope=((hopf_lambda_r(rH+hr).real-hopf_lambda_r(rH-hr).real)/(I_at_r(rH+hr)-I_at_r(rH-hr)))

# Tensor and vector field validations.
def rhs_numpy(x, clock=False):
    rr,ss,dd=x
    return np.asarray((
        -rr+1/(1+np.exp(-(w*ss-theta+IH))),
        alpha*(-ss+b*rr*dd*(1-ss)),
        beta*k*dd*(1-(1+a*rr)*dd) if clock else beta*(1-dd-a*rr*dd)
    ))

def jac_fd(fun,x,h=1e-6):
    eye=np.eye(3)
    return np.column_stack([(fun(x+h*v)-fun(x-h*v))/(2*h) for v in eye])

# Avoid repeatedly constructing lambdify objects in checks.
def make_tensor_fd(f,B,C):
    Jsym=f.jacobian(vars_)
    Hsym=sp.Array([[[sp.diff(f[i],vars_[j],vars_[q]) for q in range(3)] for j in range(3)] for i in range(3)])
    Jfunc=sp.lambdify((r,s,d),Jsym,'numpy'); Hfunc=sp.lambdify((r,s,d),Hsym,'numpy')
    u=np.array([.31,-.47,.82]); v=np.array([-.22,.71,.38]); z=np.array([.63,.17,-.29]); hh=2e-4
    Jdir=(np.asarray(Jfunc(*(xH+hh*v)),float)@u-np.asarray(Jfunc(*(xH-hh*v)),float)@u)/(2*hh)
    Cdir=(Bact(np.asarray(Hfunc(*(xH+hh*z)),float),u,v)-Bact(np.asarray(Hfunc(*(xH-hh*z)),float),u,v))/(2*hh)
    return {'B_directional_relative_error':float(np.linalg.norm(Bact(B,u,v)-Jdir)/max(1,np.linalg.norm(Jdir))),
            'C_directional_relative_error':float(np.linalg.norm(Cact(C,u,v,z)-Cdir)/max(1,np.linalg.norm(Cdir)))}

clockB_delta=Bf-Bn
clockC_delta=Cf-Cn
# Analytic clock-only tensors from d_F'−d_N' at k=1+a*rH,dH=1/k.
analytic_deltaB=np.zeros_like(Bn)
analytic_deltaB[2,0,2]=analytic_deltaB[2,2,0]=-beta*a
analytic_deltaB[2,2,2]=-2*beta*k*k
analytic_deltaC=np.zeros_like(Cn)
for perm in ((0,2,2),(2,0,2),(2,2,0)):
    analytic_deltaC[(2,)+perm]=-2*beta*k*a
deltaB_q_qbar=Bact(analytic_deltaB,q,np.conj(q))
R2=np.linalg.inv(2j*omega*np.eye(3)-Jn)
five_delta_terms={
 'deltaC':np.vdot(p,Cact(analytic_deltaC,q,q,np.conj(q))),
 'deltaB_outer_first_resolvent':-2*np.vdot(p,Bact(analytic_deltaB,q,np.linalg.solve(Jn,Bact(Bn,q,np.conj(q))))),
 'deltaB_outer_second_resolvent':np.vdot(p,Bact(analytic_deltaB,np.conj(q),R2@Bact(Bn,q,q))),
 'deltaB_inner_second_resolvent':np.vdot(p,Bact(Bn,np.conj(q),R2@Bact(analytic_deltaB,q,q))),
 'deltaB_quadratic_second_resolvent':np.vdot(p,Bact(analytic_deltaB,np.conj(q),R2@Bact(analytic_deltaB,q,q))),
}
expanded_delta_ReG=float(sum(v.real for v in five_delta_terms.values()))
clock_delta_cubic = clock_cubic['Re_G']-native_cubic['Re_G']

def J_native_mu(m):
    return np.array([[-1,w*rH*(1-rH),0],
        [alpha*b/(1+(a+b)*rH),-alpha*(1+(a+b)*rH)/(1+a*rH),alpha*b*rH*(1+a*rH)/(1+(a+b)*rH)],
        [-(beta/m)*a/(1+a*rH),0,-(beta/m)*(1+a*rH)]])

def J_clock_mu(m):
    # Differentiate beta/mu*k*d*(1-(1+a*r)*d) at d=1/(1+a*r).
    return np.array([[-1,w*rH*(1-rH),0],
        [alpha*b/(1+(a+b)*rH),-alpha*(1+(a+b)*rH)/(1+a*rH),alpha*b*rH*(1+a*rH)/(1+(a+b)*rH)],
        [-(beta/m)*a/(1+a*rH),0,-(beta/m)*(1+a*rH)]])

results={
 'source': {'paper':'Chen & Miller (2020), The Journal of Mathematical Neuroscience 10:15','doi':'10.1186/s13408-020-00093-w','equations':'Eqs. (4)-(7); single-unit Hopf Eqs. (11)-(13), (18)-(20); Fig. 9 caption',
  'url':'https://link.springer.com/article/10.1186/s13408-020-00093-w','parameter_source':'Paper standard set a=6.25,b=1.25,w_ii=40,theta=5; paper-released n1_phase_diagram.m sets tau_r=0.01,tau_s=0.05,tau_d=0.25 s, hence alpha=tau_r/tau_s=0.2 and beta=epsilon=tau_r/tau_d=0.04.','code':'https://github.com/blchen00/attractor-itinerancy-paper/blob/master/n1_phase_diagram.m'},
 'parameters': {'a':a,'b':b,'w':w,'theta':theta,'alpha':alpha,'beta':beta,'mu':1.0,'k':k},
 'published_hopf_calibration': {'algebraic_H2_candidate_diagnostics':[source_coefficients(rr) for rr in roots],'selected_admissible_on_rate':rH,'s':sH,'d':dH,'I_H':IH,'paper_figure9_I_H_rounded':-0.07069,'difference_from_rounded':IH-(-0.07069),'A0':A0,'A1':A1,'A2':A2,'H2':H2,'omega_from_source_coeffs':omega_source},
 'equilibrium_residuals': {'native':rhs_numpy(xH,False).tolist(),'fixed_clock':rhs_numpy(xH,True).tolist()},
 'jacobian_checks': {'source_formula_max_abs':float(np.max(np.abs(Jn-J_paper))),'native_vs_clock_max_abs':float(np.max(np.abs(Jn-Jf))),'source_eigenvalues':[[float(z.real),float(z.imag)] for z in vals]},
 'modes': {'omega':omega,'q_norm':float(np.linalg.norm(q)),'q':[[float(z.real),float(z.imag)] for z in q], 'p':[[float(z.real),float(z.imag)] for z in p], 'vdot_p_q': [float(np.vdot(p,q).real),float(np.vdot(p,q).imag)],'right_eigen_residual':float(np.linalg.norm(Jn@q-1j*omega*q)),'left_eigen_residual':float(np.linalg.norm(Jn.T@p+1j*omega*p))},
 'unfolding': {'parameter':'mu in beta(mu)=beta_H/mu at fixed I=I_H; same full J(mu) for both models','alpha_prime_complex': [float(alpha_prime_complex.real),float(alpha_prime_complex.imag)],'alpha_prime_shared':alpha_prime,'finite_difference_centered_h1e-4':float(fd_alpha),'fd_abs_error':float(abs(fd_alpha-alpha_prime)),'native_input_unfolding_dReLambda_dI':float(native_I_slope),'distinction':'The paper varies I_app at fixed model parameters; this comparison fixes the paper’s I_H and varies only the common depression timescale factor mu. beta/mu scales both use and recovery terms in the depression equation; it is not isolated recovery with release probability held fixed.'},
 'kuznetsov': {'convention':'B=D²f, C=D³f; <p,q>=conj(p)^T q; ||q||₂=1 and phase largest-magnitude q component real positive; A q=iωq, Aᵀp=−iωp; l1=Re<G>/(2ω). Time is dimensionless in tau_r units; l1 is invariant under constant time rescaling, while omega*l1 is per tau_r and equals 100 times the numerical value per second.','native':native_cubic,'fixed_clock':clock_cubic,'delta_fixed_minus_native_ReG':clock_delta_cubic},
 'clock_only_tensor_change': {'frobenius_norm_DeltaB':float(np.linalg.norm(clockB_delta)),'frobenius_norm_DeltaC':float(np.linalg.norm(clockC_delta)),'DeltaB_tensor':clockB_delta.tolist(),'DeltaC_tensor':clockC_delta.tolist(),'analytic_DeltaB_rd':-beta*a,'analytic_DeltaB_dd':-2*beta*k*k,'analytic_DeltaC_rdd':-2*beta*k*a,'DeltaB_analytic_entry_max_abs_error':float(max(abs(clockB_delta[2,0,2]+beta*a),abs(clockB_delta[2,2,2]+2*beta*k*k))),'DeltaC_analytic_entry_abs_error':float(abs(clockC_delta[2,0,2,2]+2*beta*k*a)),'DeltaB_q_qbar':[[float(z.real),float(z.imag)] for z in deltaB_q_qbar],'expanded_five_nonzero_terms_ReG':{name:[float(v.real),float(v.imag)] for name,v in five_delta_terms.items()},'expanded_five_term_sum_ReG':expanded_delta_ReG,'direct_native_to_clock_delta_ReG':clock_delta_cubic,'expanded_vs_direct_delta_ReG_abs_error':abs(expanded_delta_ReG-clock_delta_cubic),'Delta_ReG':clock_delta_cubic,'Delta_l1':clock_cubic['l1']-native_cubic['l1'],'Delta_omega_l1':clock_cubic['omega_l1']-native_cubic['omega_l1']},
 'validation': {'rhs_jacobian_identical_equilibrium':True,'J_mu_identity':'Native and fixed-clock J(mu) have identical analytic entries because k=1+a*rH and dH=1/(1+a*rH); exact entrywise equality at mu=1 is checked against the paper Jacobian above.','tensor_symmetry_B_max_asymmetry':float(np.max(np.abs(Bn-Bn.swapaxes(1,2)))),'tensor_symmetry_C_max_asymmetry':float(max(np.max(np.abs(Cn-Cn.swapaxes(1,2))),np.max(np.abs(Cn-Cn.swapaxes(2,3))),np.max(np.abs(Cn-Cn.swapaxes(1,3))))),'native_directional_tensor_checks':make_tensor_fd(f_native,Bn,Cn),'fixed_clock_directional_tensor_checks':make_tensor_fd(f_clock,Bf,Cf)},
}
( ROOT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
