"""Exact rational-function coefficient and root isolation at a=3, nu=181/20."""
from __future__ import annotations
import json
from pathlib import Path
import sympy as sp

OUT=Path(__file__).resolve().parent
d=sp.symbols('D',positive=True,real=True); nu=sp.Rational(181,20)
s=d*sp.sqrt(905)/10; X=s*s; a=sp.Integer(3)
h=1+(a-1)*(d-1)**2/(1+X); p0=a+2*d-h
Q=(X+d*d)*(X+a-(a-1)*d)/(1+X); ww=a*p0/d; gg=a*Q/d**2
J=sp.Matrix([[-d+d*ww/a,-d*gg,-d*ww],[d/a,-d,-d],[(a-1)/a,0,-a]])
lam=sp.I*s
q=sp.Matrix([1,sp.factor(sp.I*d*(s-sp.I)/(a*(sp.I*d*s+d*a+sp.I*s*a-s*s))),
              sp.factor((a-1)/(a*(sp.I*s+a)))])
qbar=q.xreplace({sp.I:-sp.I})
qn2=sp.factor(sum(q[k]*qbar[k] for k in range(3)))
M=J.T-lam*sp.eye(3)
pv=sp.Matrix([M[0,1]*M[1,2]-M[0,2]*M[1,1],M[0,2]*M[1,0]-M[0,0]*M[1,2],M[0,0]*M[1,1]-M[0,1]*M[1,0]]).T
lp=sp.cancel(pv/(pv*q)[0])
R0=J.inv(); R2=(2*sp.I*s*sp.eye(3)-J).inv()
def bn(x,y):
    t=-(x[0]*y[2]+y[0]*x[2]); return sp.Matrix([d*ww*t,d*t,(a-1)*t])
def db(x,y):
    return sp.Matrix([0,0,-a*(x[2]*(J*y)[2]+y[2]*(J*x)[2])])
def dc(x,y,z):
    return sp.Matrix([0,0,-a*(x[2]*bn(y,z)[2]+y[2]*bn(x,z)[2]+z[2]*bn(x,y)[2])])
def dot(x): return (lp*x)[0]
print('assemble scalar rational functions',flush=True)
h11=R0*bn(q,qbar); h20=R2*bn(q,q)
gN=dot(-2*bn(q,h11)+bn(qbar,h20))
delta=dot(dc(q,q,qbar)-2*db(q,h11)+bn(qbar,R2*db(q,q))+
           db(qbar,R2*bn(q,q))+db(qbar,R2*db(q,q)))
def real_exact(expr):
    conj=expr.xreplace({sp.I:-sp.I})
    return sp.cancel(sp.together((expr+conj)/(4*s*qn2)))
lN=real_exact(gN); lF=real_exact(gN+delta)
print('extract exact numerators',flush=True)
nN=sp.together(lN).as_numer_denom()[0]; nF=sp.together(lF).as_numer_denom()[0]
dN=sp.together(lN).as_numer_denom()[1]; dF=sp.together(lF).as_numer_denom()[1]
assert sp.factor(dN-dF)==0
print('count algebraic roots',flush=True)
def isolate(n):
    # The source numerator is sqrt(905) times a rational polynomial. Isolate
    # that polynomial directly, avoiding the doubled multiplicity of its norm.
    rational_source=sp.cancel(n/sp.sqrt(905)) if n.has(sp.sqrt(905)) else n
    poly=sp.Poly(rational_source,d,domain=sp.QQ)
    count=int(poly.count_roots(1,20))
    ints=sp.polys.polytools.intervals(poly,eps=sp.Rational(1,10**10))
    out=[]
    for ((lo,hi),mult) in ints:
        lo,hi=sp.Rational(lo),sp.Rational(hi)
        if lo>=1 and hi<=20:
            sl=sp.sign(poly.eval(lo)); sh=sp.sign(poly.eval(hi))
            out.append({'lo':str(lo),'hi':str(hi),'multiplicity':int(mult),
                        'polynomial_endpoint_signs':[int(sl),int(sh)]})
    return {'count_1_20':count,'isolating_intervals':out,'degree':poly.degree()}
alpha=sp.factor(((a-h)*(X-h)+2*h*(a-1)*d)/(2*(X+h*h)))
nA=sp.together(alpha).as_numer_denom()[0]
out={'a':3,'nu':'181/20','X':'D^2*181/20','l1_native':str(lN),'l1_fixed':str(lF),
     'native_numerator':str(sp.factor(nN)),'fixed_numerator':str(sp.factor(nF)),
     'native_roots_D_1_20':isolate(nN),'fixed_roots_D_1_20':isolate(nF),
     'common_denominator_root_count_D_1_20':int(sp.Poly(dN,d,domain=sp.QQ).count_roots(1,20)),
     'common_denominator_sign_at_D_1':int(sp.sign(dN.subs(d,1))),
     'alpha_prime':str(alpha),'alpha_positive_root_count_D_1_20':isolate(nA)}
(OUT/'transition_slice_exact.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,indent=2))
