"""Numerical exact-tensor core for the D,a,nu matched Hopf family."""
from __future__ import annotations
import numpy as np


def parameters(a: float,D: float,nu: float) -> dict:
    X=D*D*nu
    h=1+(a-1)*(D-1)**2/(1+X)
    p=a+2*D-h
    Q=(X+D*D)*(X+a-(a-1)*D)/(1+X)
    w=a*p/D; g=a*Q/D**2
    A=np.array([[-D+D*w/a,-D*g,-D*w],
                [D/a,-D,-D],
                [(a-1)/a,0.,-a]],float)
    return {"a":a,"D":D,"nu":nu,"X":X,"omega":np.sqrt(X),"h":h,"p":p,"Q":Q,"w":w,"g":g,"A":A}


def Bn(par:dict,x:np.ndarray,y:np.ndarray)->np.ndarray:
    a,D,w=par["a"],par["D"],par["w"]
    eta2=-(x[0]*y[2]+y[0]*x[2])
    return np.array([D*w*eta2,D*eta2,(a-1)*eta2],dtype=complex)


def dB(par:dict,x:np.ndarray,y:np.ndarray)->np.ndarray:
    # Resource-only multiplier 1-a*z in deficit coordinates.
    a=par["a"]
    ax=par["A"]@x; ay=par["A"]@y
    return np.array([0j,0j,-a*(x[2]*ay[2]+y[2]*ax[2])],dtype=complex)


def dC(par:dict,x:np.ndarray,y:np.ndarray,z:np.ndarray)->np.ndarray:
    a=par["a"]
    return np.array([0j,0j,-a*(x[2]*Bn(par,y,z)[2]+y[2]*Bn(par,x,z)[2]+z[2]*Bn(par,x,y)[2])],dtype=complex)


def coefficients(par:dict)->dict:
    A=par["A"]; omega=par["omega"]
    vals,vecs=np.linalg.eig(A.astype(complex)); k=int(np.argmin(abs(vals-1j*omega)))
    lam=vals[k]; q=vecs[:,k]/np.linalg.norm(vecs[:,k])
    valsL,vecsL=np.linalg.eig(A.T.astype(complex)); kl=int(np.argmin(abs(valsL-lam)))
    lp=vecsL[:,kl]; lp=lp/np.dot(lp,q); qb=np.conjugate(q)
    eye=np.eye(3,dtype=complex)
    R0=np.linalg.inv(A.astype(complex)); R2=np.linalg.inv(2j*omega*eye-A)
    def pair(B,C):
        h11=R0@B(q,qb); h20=R2@B(q,q)
        return np.dot(lp,C(q,q,qb)-2*B(q,h11)+B(qb,h20))
    Bfixed=lambda x,y:Bn(par,x,y)+dB(par,x,y)
    lN=float(np.real(pair(lambda x,y:Bn(par,x,y),lambda *_:np.zeros(3,complex)))/(2*omega))
    lF=float(np.real(pair(Bfixed,lambda x,y,z:dC(par,x,y,z)))/(2*omega))
    term_direct=np.dot(lp,dC(par,q,q,qb))
    term_mean=-2*np.dot(lp,dB(par,q,R0@Bn(par,q,qb)))
    term_native_second=np.dot(lp,Bn(par,qb,R2@dB(par,q,q)))
    term_cross_second=np.dot(lp,dB(par,qb,R2@Bn(par,q,q)))
    term_quadratic=np.dot(lp,dB(par,qb,R2@dB(par,q,q)))
    terms=np.array([term_direct,term_mean,term_native_second,term_cross_second,term_quadratic])/(2*omega)
    L=float(np.real(terms[:4].sum())); Qtheta=float(np.real(terms[4]))
    alpha=float(np.real(np.dot(lp,np.array([[0,0,0],[0,0,0],[-A[2,0],-A[2,1],-A[2,2]]])@q)))
    # Frobenius bound on the native bilinear tensor and induced resource-clock bounds.
    basis=np.eye(3,dtype=complex)
    H=np.empty((3,3,3),complex)
    for o in range(3):
        for i in range(3):
            for j in range(3): H[o,i,j]=Bn(par,basis[i],basis[j])[o]
    BN_frob=float(np.sqrt(np.sum(np.abs(H)**2)))
    A2=float(np.linalg.norm(A,2)); a=par["a"]
    dB_bound=2*a*A2; dC_bound=3*a*BN_frob
    pnorm=float(np.linalg.norm(lp)); R0norm=float(np.linalg.norm(R0,2)); R2norm=float(np.linalg.norm(R2,2))
    resource_A=float(np.linalg.norm(A[2,:]))
    resource_B=float(np.linalg.norm(H[2,:,:]))
    pr=float(abs(lp[2])); qr=float(abs(q[2]))
    term_bounds=[
        3*a*pr*qr*resource_B,
        2*a*pr*resource_A*(qr+1.)*R0norm*BN_frob,
        pnorm*BN_frob*R2norm*(2*a*qr*resource_A),
        a*pr*resource_A*(qr+1.)*R2norm*BN_frob,
        2*a*a*pr*resource_A**2*qr*(qr+1.)*R2norm,
    ]
    Lbound=float(sum(term_bounds[:4])/(2*omega))
    Qbound=float(term_bounds[4]/(2*omega))
    return {"lambda_real":float(lam.real),"omega":omega,"q_norm":float(np.linalg.norm(q)),"p_norm":pnorm,
            "eigenpair_residual":float(np.linalg.norm(A@q-lam*q)),"alpha_prime":alpha,
            "l1_native":lN,"l1_fixed":lF,"L":L,"Q":Qtheta,
            "decomposition_terms":[float(np.real(t)) for t in terms],
            "bound":{"A2":A2,"BN_frobenius_bound":BN_frob,"deltaB_global_bound":dB_bound,"deltaC_global_bound":dC_bound,
                     "resource_A_row_norm":resource_A,"resource_B_hessian_frobenius":resource_B,
                     "p_resource_component":pr,"q_resource_component":qr,"per_term_L_Q_bounds":term_bounds,
                     "R0_2":R0norm,"R2_2":R2norm,"p_norm":pnorm,"L_bound":Lbound,"Q_bound":Qbound,
                     "sum_bound":Lbound+Qbound,"preserves_by_norm_bound":bool(Lbound+Qbound<abs(lN)),
                     "native_margin_over_bound":float(abs(lN)/(Lbound+Qbound))}}


def quadratic_range(lN:float,L:float,Q:float)->dict:
    candidates=[(0.,lN),(1.,lN+L+Q)]
    vertex=None
    if abs(Q)>0:
        v=-L/(2*Q)
        if 0.<v<1.:
            vertex=(float(v),float(lN+L*v+Q*v*v)); candidates.append(vertex)
    values=[v for _,v in candidates]
    lo=min(values); hi=max(values)
    return {"endpoint_native":lN,"endpoint_fixed":lN+L+Q,"interior_vertex":vertex,
            "minimum":lo,"maximum":hi,"preserves_positive_exactly":lo>0.,
            "preserves_negative_exactly":hi<0.,"sign_change_exactly":lo<0.<hi}
