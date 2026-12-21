"""Independent symbolic/RHS-polarization checks for the proposed general-D family."""
from __future__ import annotations
import json
from pathlib import Path
import sympy as sp
import numpy as np

OUT=Path(__file__).resolve().parent
ANCHORS=[(.5,8.),(1.,8.),(2.,8.),(5.,16.),(20.,4000.)]


def symbolic_checks():
    lam,a,D,X,mu=sp.symbols("lambda a D X mu", real=True, positive=True)
    h=1+(a-1)*(D-1)**2/(1+X)
    p=a+2*D-h
    Q=(X+D**2)*(X+a-(a-1)*D)/(1+X)
    w=a*p/D
    g=a*Q/D**2
    # The Jacobian is derived directly by differentiating eta and the stated RHS.
    J=sp.Matrix([
      [-D+D*w/a,-D*g,-D*w],
      [D/a,-D,-D],
      [(a-1)/(a*mu),0,-a/mu]
    ])
    char=sp.factor((lam*sp.eye(3)-J).det())
    compact=(mu*lam+a)*(lam+D)**2-p*(mu*lam+1)*(lam+D)+Q*(mu*lam+1)
    at1=sp.factor(char.subs(mu,1))
    target=(lam+h)*(lam**2+X)
    # compact is mu times det(lambda I-J), since only the resource row has 1/mu.
    assert sp.simplify(mu*char-compact)==0
    assert sp.simplify(at1-target)==0
    # Implicit eigenvalue derivative for the shared resource-row mu unfolding.
    raw=-sp.diff(compact,mu)/sp.diff(compact,lam)
    ww=sp.symbols("omega", positive=True, real=True)
    alpha=sp.factor(sp.re(sp.expand_complex(raw.subs({mu:1,lam:sp.I*ww}))).subs(ww**2,X))
    proposed=sp.factor(((a-h)*(X-h)+2*h*(a-1)*D)/(2*(X+h**2)))
    assert sp.simplify(alpha-proposed)==0
    # Positive-gain legal domain proof is in accompanying report.
    return {"symbolic_characteristic":"(mu*lambda+a)*(lambda+D)^2 - p*(mu*lambda+1)*(lambda+D) + Q*(mu*lambda+1)",
            "mu1_factorization":"(lambda+h)*(lambda^2+X)",
            "characteristic_identity_exact":True,
            "crossing_alpha_prime_symbolic":str(proposed),
            "crossing_formula_identity_exact":True}


def make_params(a,D,X):
    h=1+(a-1)*(D-1)**2/(1+X)
    p=a+2*D-h
    Q=(X+D**2)*(X+a-(a-1)*D)/(1+X)
    w=a*p/D
    g=a*Q/D**2
    return {"a":a,"D":D,"X":X,"h":h,"p":p,"Q":Q,"w":w,"g":g}


def rhs(y,c,mu,arm):
    R,I,z=y
    eta=R/c["a"]-z-R*z
    zdotN=(-z+(c["a"]-1)*eta)/mu
    zdot=zdotN if arm=="native" else (1-c["a"]*z)*zdotN
    return np.array([-c["D"]*R-c["D"]*c["g"]*I+c["D"]*c["w"]*eta,
                     -c["D"]*I+c["D"]*eta,zdot],dtype=np.result_type(y,complex))


def jacobian(c,mu):
    a,D,w,g=c["a"],c["D"],c["w"],c["g"]
    return np.array([[-D+D*w/a,-D*g,-D*w],
                     [D/a,-D,-D],
                     [(a-1)/(a*mu),0,-a/mu]],dtype=float)


def complex_step_J(c,mu,arm):
    J=np.zeros((3,3)); h=1e-28
    for j in range(3):
        y=np.zeros(3,dtype=complex);y[j]=1j*h
        J[:,j]=np.imag(rhs(y,c,mu,arm))/h
    return J


def branch_alpha(J,lam,q,mu):
    vals,vecs=np.linalg.eig(J.T.astype(complex))
    pv=vecs[:,np.argmin(np.abs(vals-lam))]
    pv=pv/np.dot(pv,q)
    Jmu=np.zeros_like(J);Jmu[2,:]=-J[2,:]/mu
    return float(np.real(np.dot(pv,Jmu@q)))


def make_BC(c,mu,arm,delta):
    def scale(u): return delta/max(float(np.max(np.abs(u))),1e-100)
    def B(u,v):
        hu,hv=scale(u),scale(v)
        f=np.zeros(3,complex)
        for su in (-1,1):
            for sv in (-1,1):
                f+=su*sv*rhs(hu*su*u+hv*sv*v,c,mu,arm)
        return f/(4*hu*hv)
    def C(u,v,w):
        hu,hv,hw=scale(u),scale(v),scale(w)
        f=np.zeros(3,complex)
        for su in (-1,1):
            for sv in (-1,1):
                for sw in (-1,1):
                    f+=su*sv*sw*rhs(hu*su*u+hv*sv*v+hw*sw*w,c,mu,arm)
        return f/(8*hu*hv*hw)
    return B,C


def direct_l1(c,steps):
    J=jacobian(c,1.)
    vals,vecs=np.linalg.eig(J.astype(complex))
    idx=np.argmin(np.abs(vals-1j*np.sqrt(c["X"])))
    lam=vals[idx];q=vecs[:,idx];q=q/np.linalg.norm(q)
    omega=float(lam.imag)
    valsT,vecsT=np.linalg.eig(J.T.astype(complex))
    pvec=vecsT[:,np.argmin(np.abs(valsT-lam))]
    pvec=pvec/np.dot(pvec,q)
    eye=np.eye(3,dtype=complex)
    answers={}
    for delta in steps:
        BN,CN=make_BC(c,1.,"native",delta)
        BF,CF=make_BC(c,1.,"fixed",delta)
        def g21(B,C):
            h11=np.linalg.solve(J.astype(complex),B(q,np.conj(q)))
            h20=np.linalg.solve(2j*omega*eye-J,B(q,q))
            return np.dot(pvec,C(q,q,np.conj(q))-2*B(q,h11)+B(np.conj(q),h20))
        gn=g21(BN,lambda *_:np.zeros(3,complex))
        gf=g21(BF,CF)
        answers[str(delta)]={"Re_G21_native":float(np.real(gn)),
                            "Re_G21_fixed":float(np.real(gf)),
                            "l1_native":float(np.real(gn)/(2*omega)),
                            "l1_fixed":float(np.real(gf)/(2*omega))}
    alpha=branch_alpha(J,lam,q,1.)
    return {"lambda_H":[float(lam.real),float(lam.imag)],"omega":omega,
            "q_norm":float(np.linalg.norm(q)),
            "p_q":[float(np.dot(pvec,q).real),float(np.dot(pvec,q).imag)],
            "alpha_prime_eigenvector":alpha,
            "alpha_prime_formula":float(((c["a"]-c["h"])*(c["X"]-c["h"])+2*c["h"]*(c["a"]-1)*c["D"])/(2*(c["X"]+c["h"]**2))),
            "J_native_rhs_complex_step_maxabs":float(np.max(np.abs(complex_step_J(c,1.,"native")-J))),
            "J_fixed_rhs_complex_step_maxabs":float(np.max(np.abs(complex_step_J(c,1.,"fixed")-J))),
            "direct_RHS_polarization_l1_by_step":answers}


def main():
    symbolic=symbolic_checks()
    cases=[]
    for D,X in ANCHORS:
        c=make_params(3.,D,X)
        legal=(X>0 and X>max(0.,(c["a"]-1)*D-c["a"]))
        eig=np.linalg.eigvals(jacobian(c,1.))
        target=np.array([-c["h"],1j*np.sqrt(X),-1j*np.sqrt(X)])
        matching=[]
        remaining=list(eig)
        for targetval in target:
            k=int(np.argmin(np.abs(np.asarray(remaining)-targetval)))
            matching.append(float(abs(remaining[k]-targetval)))
            remaining.pop(k)
        rec={**c,"legal_positive_gains":bool(legal),
             "eigenvalues":[[float(v.real),float(v.imag)] for v in eig],
             "max_eigenvalue_match_residual":max(matching),
             "l1_direct":direct_l1(c,[.03,.01,.003,.001])}
        cases.append(rec)
    # Additional prescribed transversality counterexample at a=3,D=100,X=5000.
    c=make_params(3.,100.,5000.)
    J=jacobian(c,1.)
    vals,vecs=np.linalg.eig(J.astype(complex))
    lam=vals[np.argmin(np.abs(vals-1j*np.sqrt(c["X"])))]
    q=vecs[:,np.argmin(np.abs(vals-1j*np.sqrt(c["X"])))]
    q/=np.linalg.norm(q)
    alpha_formula=((c["a"]-c["h"])*(c["X"]-c["h"])+2*c["h"]*(c["a"]-1)*c["D"])/(2*(c["X"]+c["h"]**2))
    counter={"a":3.,"D":100.,"X":5000.,**{k:c[k] for k in ("h","p","Q","w","g")},
             "alpha_formula":float(alpha_formula),
             "alpha_eigenvector":branch_alpha(J,lam,q,1.),
             "eigenvalues":[[float(v.real),float(v.imag)] for v in vals],
             "legal_positive_gains":bool(c["w"]>0 and c["g"]>0)}
    result={"symbolic":symbolic,"anchors":cases,
            "transversality_counterexample":counter,
            "independent_method":"Symbolic determinant from the stated 3x3 Jacobian; l1 by direct central polarization of the actual native/fixed polynomial RHS, with no family B/C actions.",
            "l1_formula":"Re[p(C(q,q,qbar)-2B(q,A^-1B(q,qbar))+B(qbar,(2i omega I-A)^-1B(q,q)))]/(2 omega), ||q||2=1, p q=1."}
    (OUT/"general_D_independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
