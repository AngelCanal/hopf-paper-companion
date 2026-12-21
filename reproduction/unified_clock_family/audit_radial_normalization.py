"""Exact full-tensor R2 normalization audit for all D=1 arms at a=3, X=8."""
import json
from pathlib import Path
import sympy as sp

outdir=Path(__file__).resolve().parent
a=sp.Integer(3); D=sp.Integer(1); X=sp.Integer(8); om=sp.sqrt(X)
w=a*(a+1); g=a*(X+1)
R,I,z=sp.symbols('R I z',real=True); x=(R,I,z); origin={R:0,I:0,z:0}
eta=R/a-z-R*z
native=sp.Matrix([D*(-R-g*I+w*eta),D*(-I+eta),-z+(a-1)*eta])
c=1-a*z
fixed=sp.Matrix([native[0],native[1],c*native[2]])
artificial=sp.Matrix([native[0],c*native[1],c*native[2]])
A=native.jacobian(x).subs(origin); lam=sp.I*om
# An exact unnormalized right eigenvector; the left row is normalized by p*q=1.
q=sp.Matrix([1,sp.factor(sp.I*D*(om-sp.I)/(a*(sp.I*D*om+D*a+sp.I*om*a-om**2))),
              sp.factor((a-1)/(a*(sp.I*om+a)))])
qb=q.xreplace({sp.I:-sp.I})
qnorm2=sp.factor(sum(q[j]*qb[j] for j in range(3)))
M=A.T-lam*sp.eye(3)
pv=sp.Matrix([M[0,1]*M[1,2]-M[0,2]*M[1,1],
              M[0,2]*M[1,0]-M[0,0]*M[1,2],
              M[0,0]*M[1,1]-M[0,1]*M[1,0]]).T
ell=sp.simplify(pv/(pv*q)[0])
def tensors(F):
    B=[[[sp.diff(F[o],x[i],x[j]).subs(origin) for j in range(3)] for i in range(3)] for o in range(3)]
    C=[[[[sp.diff(F[o],x[i],x[j],x[k]).subs(origin) for k in range(3)] for j in range(3)] for i in range(3)] for o in range(3)]
    return B,C
def apply2(B,u,v):
    return sp.Matrix([sum(B[o][i][j]*u[i]*v[j] for i in range(3) for j in range(3)) for o in range(3)])
def apply3(C,u,v,r):
    return sp.Matrix([sum(C[o][i][j][k]*u[i]*v[j]*r[k] for i in range(3) for j in range(3) for k in range(3)) for o in range(3)])
def l1(F):
    B,C=tensors(F)
    h11=A.inv()*apply2(B,q,qb)
    h20=(2*sp.I*om*sp.eye(3)-A).inv()*apply2(B,q,q)
    g21=(ell*(apply3(C,q,q,qb)-2*apply2(B,q,h11)+apply2(B,qb,h20)))[0]
    # Unit-Euclidean right eigenvector q/||q|| and matching p||q||.
    return sp.simplify(sp.expand_complex((g21+g21.xreplace({sp.I:-sp.I}))/(4*om*qnorm2)))
coeffs={'native':l1(native),'resource_fixed':l1(fixed),'artificial_both_clock':l1(artificial)}
N=a**4+a**2*X+a**2-2*a+2
radial={key:sp.factor(om*N*value/(4*a**2*(a**2+X))) for key,value in coeffs.items()}
expected={
 'native':a*(a-1)**2*(2*a+1-X)/(8*X*(a**2+X)),
 'resource_fixed':(a-1)**2*(-(2*a+1)*X**2+(4*a**2+9*a-1)*X+a*(a+2))/(8*X*(4*X+1)*(a**2+X)),
 'artificial_both_clock':a*(a-1)**2*(a+1)/(8*X*(a**2+X))}
residuals={k:sp.simplify(radial[k]-expected[k]) for k in coeffs}
assert all(v==0 for v in residuals.values())
result={'parameters':{'a':str(a),'D':str(D),'X':str(X),'omega':str(om)},
        'q_norm_squared_before_scaling':str(qnorm2),
        'unit_euclidean_l1_exact':{k:str(v) for k,v in coeffs.items()},
        'canonical_radial_L_exact':{k:str(v) for k,v in radial.items()},
        'expected_radial_L_exact':{k:str(v) for k,v in expected.items()},
        'exact_residuals':{k:str(v) for k,v in residuals.items()},
        'all_three_arms_match_exactly':True}
(outdir/'radial_normalization_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
