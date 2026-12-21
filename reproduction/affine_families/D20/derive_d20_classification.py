"""Exact no-SFA, two-rate/one-STD Hopf-family classification.

This is a source-motif ablation, not a trajectory run or parameter grid.
The Hopf family is parameterized by s=omega**2 and verified directly from
the characteristic polynomial. l1 is evaluated from the direct native/fixed
multilinear tensors in Q(s)[i*sqrt(s)] and sign-classified by Sturm counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sympy as sp

HERE = Path(__file__).resolve().parent
OUT = HERE


def main() -> None:
    s, lam = sp.symbols("s lam", positive=True, real=True)
    # Frozen source motif constants; d=1/tau_x, tau=tau_rec.
    d, tau, a = sp.Integer(10), sp.Integer(2), sp.Integer(3)
    r0, b0, kappa, K = sp.Rational(1, 4), sp.Rational(1, 3), sp.Integer(8), sp.Rational(1, 2)
    h = (4*s + 723) / (2*(4*s + 1))
    p = 4*(21*s - 85)/(4*s + 1)
    q_gain = (s + 100)*(4*s - 37)/(4*s + 1)
    wee = 6*(21*s - 85)/(5*(4*s + 1))
    g = 3*(s + 100)*(4*s - 37)/(100*(4*s + 1))
    assert sp.factor(wee - a*p/d) == 0
    assert sp.factor(g - a*q_gain/d**2) == 0
    # Independently verify the stated parameterization from the general h(s).
    h_general = (1 + (a-1)*(d*tau-1)**2/(1+tau**2*s))/tau
    p_general = a/tau + 2*d - h_general
    q_general = tau*s*h_general - a*d**2 + p_general*d
    assert sp.factor(h-h_general) == 0
    assert sp.factor(p-p_general) == 0
    assert sp.factor(q_gain-q_general) == 0

    A = sp.Matrix([
        [-d + d*wee*b0, -d*g, d*wee*r0],
        [d*b0, -d, d*r0],
        [-K*kappa*b0, 0, -K*a],
    ])
    cp = A.charpoly(lam)
    char = sp.factor(cp.as_expr().subs(cp.gen, lam))
    char_target = (lam**2+s)*(lam+h)
    assert sp.factor(char-char_target) == 0

    # Common recovery-time unfolding with Hopf gains frozen. Derive the
    # eigenvalue crossing by implicit differentiation of the characteristic
    # polynomial, rather than by finite differences or input-branch solves.
    mu = sp.symbols("mu", positive=True, real=True)
    Amu = A.copy()
    Amu[2,0] = -K*kappa*b0/mu
    Amu[2,2] = -K*a/mu
    cp_mu = Amu.charpoly(lam)
    chi_mu = cp_mu.as_expr().subs(cp_mu.gen, lam)
    dlambda_dmu = sp.factor(-sp.diff(chi_mu,mu)/sp.diff(chi_mu,lam)).subs(mu,1)
    alpha_prime = sp.factor(sp.simplify(sp.re(dlambda_dmu.subs(lam,sp.I*sp.sqrt(s)))))
    alpha_expected = 2*(16*s**3-1280*s**2+28237*s+72300)/(4*s*(4*s+1)**2+(4*s+723)**2)
    assert sp.factor(alpha_prime-alpha_expected) == 0
    assert sp.factor((16*s**3-1280*s**2+28237*s+72300) - (16*s*(s-40)**2+2637*s+72300)) == 0
    assert sp.factor(alpha_prime.subs(s,sp.Rational(37,4))-sp.Rational(3,4)) == 0

    # Exact arithmetic in Q(s)[t]/(t^2+s), t=i*omega.
    def P(x=0, y=0): return (sp.cancel(x), sp.cancel(y))
    def add(x, y): return P(x[0]+y[0], x[1]+y[1])
    def neg(x): return P(-x[0], -x[1])
    def sub(x, y): return add(x, neg(y))
    def mul(x, y): return P(x[0]*y[0]-s*x[1]*y[1], x[0]*y[1]+x[1]*y[0])
    def inv(x):
        den = sp.cancel(x[0]**2+s*x[1]**2)
        return P(x[0]/den, -x[1]/den)
    def div(x, y): return mul(x, inv(y))
    def conj(x): return P(x[0], -x[1])
    def scale(c, x): return P(c*x[0], c*x[1])
    def iszero(x): return x[0] == 0 and x[1] == 0
    def sum_pair(items):
        out=P()
        for item in items: out=add(out,item)
        return out
    def dot(x, y): return sum_pair([mul(u,v) for u,v in zip(x,y)])
    def solve(M, rhs):
        n=len(M)
        X=[list(M[i])+[rhs[i]] for i in range(n)]
        for k0 in range(n):
            pivot=next((i for i in range(k0,n) if not iszero(X[i][k0])),None)
            if pivot is None: raise ZeroDivisionError(f"singular symbolic pivot {k0}")
            X[k0],X[pivot]=X[pivot],X[k0]
            ip=inv(X[k0][k0]); X[k0]=[mul(ip,z) for z in X[k0]]
            for i in range(n):
                if i==k0: continue
                f=X[i][k0]
                if iszero(f): continue
                X[i]=[sub(X[i][j],mul(f,X[k0][j])) for j in range(n+1)]
        return [X[i][-1] for i in range(n)]
    def matvec(M, v):
        return [sum_pair([mul(M[i][j],v[j]) for j in range(len(v))]) for i in range(len(M))]

    t=P(0,1)
    Az=[[P(A[i,j],0) for j in range(3)] for i in range(3)]
    Mq=[[sub(Az[i][j],t if i==j else P()) for j in range(3)] for i in range(3)]
    # Fix q_resource=1, solve the upper 2x2 equations.
    qv=solve([row[:2] for row in Mq[:2]],[neg(row[2]) for row in Mq[:2]])+[P(1)]
    q_resid=matvec(Mq,qv)
    Mt=[[Mq[j][i] for j in range(3)] for i in range(3)]
    # Fix left-vector resource component to one, then normalize l^T q=1;
    # l is the conjugate-left row used by the standard pairing.
    lv=solve([row[:2] for row in Mt[:2]],[neg(row[2]) for row in Mt[:2]])+[P(1)]
    pairing=dot(lv,qv)
    lv=[div(x,pairing) for x in lv]
    pairing_normalized=dot(lv,qv)
    l_resid=matvec(Mt,lv)
    assert all(iszero(x) for x in q_resid)
    assert all(iszero(x) for x in l_resid)
    assert sp.factor(pairing_normalized[0]-1) == 0 and sp.factor(pairing_normalized[1]) == 0
    qnorm2=sp.factor(sum(mul(conj(x),x)[0] for x in qv))

    def jn(v): return scale(-K, add(scale(a,v[2]),scale(kappa*b0,v[0])))
    def bn(v,w):
        cross=add(mul(v[0],w[2]),mul(w[0],v[2]))
        return [scale(d*wee,cross),scale(d,cross),scale(-K*kappa,cross)]
    def delta_b(v,w):
        return [P(),P(),scale(a,add(mul(v[2],jn(w)),mul(w[2],jn(v))))]
    def bf(v,w): return [add(x,y) for x,y in zip(bn(v,w),delta_b(v,w))]
    def delta_c(v,w,z):
        return [P(),P(),scale(a,sum_pair([mul(v[2],bn(w,z)[2]),mul(w[2],bn(v,z)[2]),mul(z[2],bn(v,w)[2])]))]
    def solve_shift(rhs, shift):
        M=[[sub(shift if i==j else P(),Az[i][j]) for j in range(3)] for i in range(3)]
        return solve(M,rhs)
    qbar=[conj(x) for x in qv]
    u0n=solve(Az,bn(qv,qbar))
    u0f=solve(Az,bf(qv,qbar))
    u2n=solve_shift(bn(qv,qv),scale(2,t))
    u2f=solve_shift(bf(qv,qv),scale(2,t))
    def G(Bfun,Cfun,u0,u2):
        term=[sub(scale(-2,Bfun(qv,u0)[i]),P()) for i in range(3)]
        Cval=Cfun(qv,qv,qbar)
        B2=Bfun(qbar,u2)
        term=[add(add(Cval[i],term[i]),B2[i]) for i in range(3)]
        return dot(lv,term)
    G_n=G(bn,lambda u,v,w:[P(),P(),P()],u0n,u2n)
    G_f=G(bf,delta_c,u0f,u2f)
    # q_resource=1 modes are rescaled to Euclidean norm one by qnorm2; with
    # the matching left normalization l1=(Re G)/(2 omega qnorm2).
    Hn=sp.factor(sp.cancel(G_n[0]/qnorm2))
    Hf=sp.factor(sp.cancel(G_f[0]/qnorm2))
    Hd=sp.factor(sp.cancel(Hf-Hn))

    def sign_certificate(expr, interval_lo):
        num, den=sp.fraction(sp.cancel(expr))
        poly=sp.Poly(num,s)
        return {
            "numerator": str(sp.factor(num)),
            "denominator": str(sp.factor(den)),
            "numerator_degree": poly.degree(),
            "positive_real_roots": int(sp.polys.polytools.count_roots(poly,0,sp.oo)),
            "roots_in_legal_open_interval": int(sp.polys.polytools.count_roots(poly,interval_lo,sp.oo)),
            "sign_at_reference_s_10": str(sp.sign(sp.N(expr.subs(s,10),30))),
        }
    legal=sp.Rational(37,4)
    certs={"native_l1_times_common_positive_factor":sign_certificate(Hn,legal),
           "fixed_l1_times_common_positive_factor":sign_certificate(Hf,legal),
           "fixed_minus_native":sign_certificate(Hd,legal)}
    num_n = sp.Poly(sp.fraction(sp.cancel(Hn))[0],s)
    num_f = sp.Poly(sp.fraction(sp.cancel(Hf))[0],s)
    assert sp.polys.polytools.count_roots(num_n,7795,7796)==1
    assert sp.polys.polytools.count_roots(num_f,903,904)==1
    assert sp.polys.polytools.count_roots(num_n,legal,sp.oo)==1
    assert sp.polys.polytools.count_roots(num_f,legal,sp.oo)==1
    root_n = next(z for z in sp.nroots(num_n,n=30,maxsteps=500) if abs(float(sp.im(z)))<1e-20 and float(sp.re(z))>float(legal))
    root_f = next(z for z in sp.nroots(num_f,n=30,maxsteps=500) if abs(float(sp.im(z)))<1e-20 and float(sp.re(z))>float(legal))

    # Independent numeric direct-tensor evaluation at one interior point of
    # the predicted criticality-reversal interval; this is not a scan.
    sn=sp.Integer(1000)
    An=sp.N(A.subs(s,sn),40)
    import numpy as np
    import scipy.linalg as la
    import mpmath as mp
    mp.mp.dps=60
    Af=mp.matrix([[mp.mpf(str(An[i,j])) for j in range(3)] for i in range(3)])
    w0=mp.sqrt(sn)
    vals, right=la.eig(np.array(An,dtype=float))
    idx=min(range(3),key=lambda j:abs(vals[j]-1j*float(w0)))
    qnum=np.asarray(right[:,idx],complex)
    qnum=qnum/np.linalg.norm(qnum)
    # Left conjugate row l satisfies l*A=i*w*l; normalize l*q=1.
    lvls, left=la.eig(np.array(An,dtype=float).T)
    # A.T's -i*omega right eigenvector conjugates to the +i*omega left row.
    jdx=min(range(3),key=lambda j:abs(lvls[j]+1j*float(w0)))
    lrow=np.conj(left[:,jdx])
    lrow=lrow/np.dot(lrow,qnum)
    qmp=[mp.mpc(z.real,z.imag) for z in qnum]
    lmp=[mp.mpc(z.real,z.imag) for z in lrow]
    def direct_B(kind,v,w):
        Wn=mp.mpf(str(sp.N(wee.subs(s,sn),55)))
        gnum=mp.mpf(str(sp.N(g.subs(s,sn),55)))
        cross=v[0]*w[2]+w[0]*v[2]
        out=[mp.mpf(d)*Wn*cross,mp.mpf(d)*cross,-mp.mpf(K*kappa)*cross]
        if kind=="fixed":
            ak=mp.mpf(a); jv=lambda z:-mp.mpf(K)*(ak*z[2]+mp.mpf(kappa*b0)*z[0])
            out[2]+=ak*(v[2]*jv(w)+w[2]*jv(v))
        return out
    def direct_C(kind,v,w,z):
        if kind=="native": return [0j,0j,0j]
        bfun=lambda x,y:direct_B("native",x,y)
        return [0j,0j,mp.mpf(a)*(v[2]*bfun(w,z)[2]+w[2]*bfun(v,z)[2]+z[2]*bfun(v,w)[2])]
    def direct_l1(kind):
        qbar=[mp.conj(z) for z in qmp]
        Bf=lambda v,w:direct_B(kind,v,w)
        C=lambda v,w,z:direct_C(kind,v,w,z)
        A_mp=mp.matrix([[mp.mpf(str(sp.N(A[i,j].subs(s,sn),55))) for j in range(3)] for i in range(3)])
        u0=mp.lu_solve(A_mp,mp.matrix(Bf(qmp,qbar)))
        u2=mp.lu_solve(2j*w0*mp.eye(3)-A_mp,mp.matrix(Bf(qmp,qmp)))
        val=[C(qmp,qmp,qbar)[i]-2*Bf(qmp,list(u0))[i]+Bf(qbar,list(u2))[i] for i in range(3)]
        return mp.re(sum(lmp[i]*val[i] for i in range(3)))/(2*w0)
    # Signs/order direct independent tensors vs exact symbolic expressions.
    direct_native=direct_l1("native")
    direct_fixed=direct_l1("fixed")
    symbolic_native=sp.N(Hn.subs(s,sn)/(2*sp.sqrt(sn)),40)
    symbolic_fixed=sp.N(Hf.subs(s,sn)/(2*sp.sqrt(sn)),40)

    OUT.mkdir(parents=True,exist_ok=True)
    data={
      "model":"source-compatible two rates plus one STD resource, no SFA; locally linear activation; shared fixed-clock multiplier a=3",
      "constants":{"r0":str(r0),"kappa":str(kappa),"tau_rec":str(tau),"tau_x":str(sp.Rational(1,d)),"d":str(d),"a=1+kappa*r0":str(a),"b0":str(b0),"wIE":1,"wII":0},
      "family":{"s":"omega^2","legal_interval":"s>37/4","h":str(sp.factor(h)),"p":str(sp.factor(p)),"q_gain":str(sp.factor(q_gain)),"wEE":str(sp.factor(wee)),"g":str(sp.factor(g)),"characteristic":"(lambda^2+s)(lambda+h)"},
      "legal_gain_checks":{"wEE_positive_for":"s>85/21","g_positive_for":"s>37/4","h_positive_for":"s>0","intersection":"s>37/4"},
      "criticality_root_isolation":{"fixed_clock":{"interval":[903,904],"decimal":str(sp.N(root_f,20)),"endpoint_numerator_signs":[str(sp.sign(num_f.eval(903))),str(sp.sign(num_f.eval(904)))],"sturm_count_in_interval":1,"sturm_count_on_legal_interval":certs["fixed_l1_times_common_positive_factor"]["roots_in_legal_open_interval"]},"native":{"interval":[7795,7796],"decimal":str(sp.N(root_n,20)),"endpoint_numerator_signs":[str(sp.sign(num_n.eval(7795))),str(sp.sign(num_n.eval(7796)))],"sturm_count_in_interval":1,"sturm_count_on_legal_interval":certs["native_l1_times_common_positive_factor"]["roots_in_legal_open_interval"]}},
      "tau_rec_to_mu_tau_rec_unfolding":{"alpha_prime_exact":str(alpha_prime),"positive_numerator_identity":"2*(16*s*(s-40)^2+2637*s+72300)","alpha_prime_positive_for":"all s>0","boundary_check_s_37_over_4":str(alpha_prime.subs(s,sp.Rational(37,4))),"values_at_s":{"20":str(sp.N(alpha_prime.subs(s,20),18)),"1000":str(sp.N(alpha_prime.subs(s,1000),18)),"2000":str(sp.N(alpha_prime.subs(s,2000),18))},"units":"model-time eigenvalue units per unit mu"},
      "sturm_certificates":certs,
      "exact_functions":{"q_norm2_q_resource_1":str(sp.factor(qnorm2)),"2omega_l1_native_unit_q":str(Hn),"2omega_l1_fixed_unit_q":str(Hf),"2omega_delta_fixed_minus_native_unit_q":str(Hd)},
      "direct_tensor_witness_s1000":{"omega":str(sp.sqrt(1000)),"native_l1_direct":mp.nstr(direct_native,30),"fixed_l1_direct":mp.nstr(direct_fixed,30),"native_l1_symbolic":str(symbolic_native),"fixed_l1_symbolic":str(symbolic_fixed),"jacobian_eigenvalues": [str(z) for z in la.eigvals(np.array(An,dtype=float))],"q_residual_max":str(max(float(sp.N(sp.sqrt(x[0]**2+sn*x[1]**2),30)) for x in matvec(Mq,qv))),"left_pairing":str(pairing_normalized)},
      "interpretation":"classification is only for this equal-leak two-rate/one-resource affine-core family; it does not prove necessity of SFA outside this class"
    }
    (OUT/"d20_classification.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("WROTE",OUT)
    print("legal s >",legal)
    print("native",certs["native_l1_times_common_positive_factor"])
    print("fixed",certs["fixed_l1_times_common_positive_factor"])
    print("delta",certs["fixed_minus_native"])
    print("direct witness l1",mp.nstr(direct_native,20),mp.nstr(direct_fixed,20))


if __name__=="__main__": main()
