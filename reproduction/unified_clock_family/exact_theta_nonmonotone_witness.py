"""Exact partial-clock quadratic at a=3, nu=181/20, D=7/4."""
from __future__ import annotations
import json
from pathlib import Path
import sympy as sp
import numpy as np

OUT=Path(__file__).resolve().parent
a=sp.Integer(3); D=sp.Rational(7,4); nu=sp.Rational(181,20)
X=D**2*nu; omega=sp.sqrt(X); theta=sp.symbols('theta',real=True)
h=1+(a-1)*(D-1)**2/(1+X); p=a+2*D-h
Q=(X+D**2)*(X+a-(a-1)*D)/(1+X); w=a*p/D; g=a*Q/D**2
R,I,z=sp.symbols('R I z',real=True); vars=(R,I,z); origin={R:0,I:0,z:0}
eta=R/a-z-R*z
Fn=sp.Matrix([D*(-R-g*I+w*eta),D*(-I+eta),-z+(a-1)*eta])
Ftheta=sp.Matrix([Fn[0],Fn[1],(1-theta*a*z)*Fn[2]])
A=Fn.jacobian(vars).subs(origin); lam=sp.I*omega
q=sp.Matrix([1,sp.factor(sp.I*D*(omega-sp.I)/(a*(sp.I*D*omega+D*a+sp.I*omega*a-omega**2))),
              sp.factor((a-1)/(a*(sp.I*omega+a)))])
qb=q.xreplace({sp.I:-sp.I}); qnorm2=sp.factor(sum(q[k]*qb[k] for k in range(3)))
M=A.T-lam*sp.eye(3)
pv=sp.Matrix([M[0,1]*M[1,2]-M[0,2]*M[1,1],M[0,2]*M[1,0]-M[0,0]*M[1,2],M[0,0]*M[1,1]-M[0,1]*M[1,0]]).T
lp=sp.cancel(pv/(pv*q)[0])
def tensors(F):
    B=[[[sp.diff(F[o],vars[i],vars[j]).subs(origin) for j in range(3)] for i in range(3)] for o in range(3)]
    C=[[[[sp.diff(F[o],vars[i],vars[j],vars[k]).subs(origin) for k in range(3)] for j in range(3)] for i in range(3)] for o in range(3)]
    return B,C
def Bact(H,u,v): return sp.Matrix([sum(H[o][i][j]*u[i]*v[j] for i in range(3) for j in range(3)) for o in range(3)])
def Cact(T,u,v,r): return sp.Matrix([sum(T[o][i][j][k]*u[i]*v[j]*r[k] for i in range(3) for j in range(3) for k in range(3)) for o in range(3)])
H,T=tensors(Ftheta)
h11=A.inv()*Bact(H,q,qb); h20=(2*sp.I*omega*sp.eye(3)-A).inv()*Bact(H,q,q)
val=(lp*(Cact(T,q,q,qb)-2*Bact(H,q,h11)+Bact(H,qb,h20)))[0]
ltheta=sp.factor(sp.cancel((val+val.xreplace({sp.I:-sp.I}))/(4*omega*qnorm2)))
poly=sp.Poly(ltheta,theta); coeff=[sp.factor(poly.nth(i)) for i in range(3)]
scaled=[sp.factor(c/sp.sqrt(905)) for c in coeff]
den_lcm=sp.ilcm(*[sp.denom(c) for c in scaled])
ints=[sp.Integer(c*den_lcm) for c in scaled]
gcd=sp.igcd(*[abs(int(c)) for c in ints]); prim=[int(c//gcd) for c in ints]
common=sp.sqrt(905)*gcd/den_lcm
Ptheta=prim[0]+prim[1]*theta+prim[2]*theta**2
disc=sp.factor(prim[1]**2-4*prim[2]*prim[0])
roots=[sp.simplify((-prim[1]-sp.sqrt(disc))/(2*prim[2])),sp.simplify((-prim[1]+sp.sqrt(disc))/(2*prim[2]))]
signs=[int(sp.sign(Ptheta.subs(theta,t))) for t in (0,sp.Rational(1,2),1)]
assert signs==[1,-1,1]
assert disc>0
root_brackets=[(sp.Rational(12610,100000),sp.Rational(12611,100000)),
               (sp.Rational(76140,100000),sp.Rational(76142,100000))]
bracket_signs=[[int(sp.sign(Ptheta.subs(theta,lo))),int(sp.sign(Ptheta.subs(theta,hi)))] for lo,hi in root_brackets]
assert bracket_signs==[[1,-1],[-1,1]]

# Independent actual-RHS mixed polarization at the midpoint theta=.5.
def make_numeric():
    af=float(a); df=float(D); Xf=float(X); wv=float(w); gv=float(g)
    J=np.array([[-df+df*wv/af,-df*gv,-df*wv],[df/af,-df,-df],[(af-1)/af,0.,-af]])
    ev,V=np.linalg.eig(J.astype(complex)); j=int(np.argmin(abs(ev-1j*np.sqrt(Xf)))); lamn=ev[j]; qn=V[:,j]/np.linalg.norm(V[:,j])
    el,VL=np.linalg.eig(J.T.astype(complex)); k=int(np.argmin(abs(el-lamn))); pn=VL[:,k]; pn=pn/np.dot(pn,qn)
    def rhs(x,t):
        Rn,In,zn=x; et=Rn/af-zn-Rn*zn
        Fnr=-zn+(af-1)*et
        return np.array([df*(-Rn-gv*In+wv*et),df*(-In+et),(1-t*af*zn)*Fnr],dtype=np.result_type(x,complex))
    t=.5; step=.015
    def mixed2(u,v):
        out=np.zeros(3,complex)
        for su in (-1,1):
            for sv in (-1,1): out+=su*sv*rhs(step*(su*u+sv*v),t)
        return out/(4*step*step)
    def mixed3(u,v,r):
        out=np.zeros(3,complex)
        for su in (-1,1):
            for sv in (-1,1):
                for sr in (-1,1): out+=su*sv*sr*rhs(step*(su*u+sv*v+sr*r),t)
        return out/(8*step**3)
    R0=np.linalg.inv(J.astype(complex)); R2=np.linalg.inv(2j*float(np.sqrt(Xf))*np.eye(3)-J)
    h11n=R0@mixed2(qn,np.conjugate(qn)); h20n=R2@mixed2(qn,qn)
    g21n=np.dot(pn,mixed3(qn,qn,np.conjugate(qn))-2*mixed2(qn,h11n)+mixed2(np.conjugate(qn),h20n))
    return float(np.real(g21n)/(2*np.sqrt(Xf)))

mid_exact=sp.N(ltheta.subs(theta,sp.Rational(1,2)),17)
mid_direct=make_numeric()
out={'a':3,'D':'7/4','nu':'181/20','X':str(X),'gain_w':str(w),'gain_g':str(g),
     'l1_theta_exact':str(ltheta),'l1_theta_primitive_polynomial':str(Ptheta),
     'positive_common_factor':str(common),'roots_exact':[str(r) for r in roots],
     'roots_numeric':[float(sp.N(r,16)) for r in roots],
     'simple_root_isolating_intervals':[[str(lo),str(hi)] for lo,hi in root_brackets],
     'polynomial_signs_at_interval_endpoints':bracket_signs,
     'discriminant':str(disc),'simple_roots':bool(disc>0),
     'theta_0_half_1_signs':signs,'l1_endpoints':[str(coeff[0]),str(sp.factor(sum(coeff)))],
     'l1_theta_half_exact_numeric':str(mid_exact),'l1_theta_half_direct_actual_rhs_polarization':mid_direct,
     'midpoint_absolute_difference':abs(float(mid_exact)-mid_direct)}
(OUT/'theta_nonmonotone_witness.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))
