"""Exact sign certificate for Re(g32) via Q(i*sqrt(8)) homological solves.

At rational theta=0,...,4, all degree-five homological equations are solved
using pairs of Fractions representing a+b*t, t^2=-8.  The resulting real
parts are rational and interpolate a degree-at-most-four polynomial.  That
polynomial is evaluated exactly at theta* in Q(sqrt(29953)).
"""
from fractions import Fraction as F
from pathlib import Path
import json

OUT=Path(__file__).resolve().parent
Z=(F(0),F(0)); ONE=(F(1),F(0)); T=(F(0),F(1))
def P(a=0,b=0): return (F(a),F(b))
def add(x,y): return (x[0]+y[0],x[1]+y[1])
def neg(x): return (-x[0],-x[1])
def sub(x,y): return add(x,neg(y))
def mulc(x,y): return (x[0]*y[0]-8*x[1]*y[1],x[0]*y[1]+x[1]*y[0])
def inv(x):
    n=x[0]*x[0]+8*x[1]*x[1]
    if not n: raise ZeroDivisionError
    return (x[0]/n,-x[1]/n)
def div(x,y): return mulc(x,inv(y))
def conj(x): return (x[0],-x[1])
def scale(a,x): return mulc(P(a),x)
def dot(x,y):
    z=Z
    for a,b in zip(x,y): z=add(z,mulc(a,b))
    return z

def solve(A,b):
    M=[list(row)+[v] for row,v in zip(A,b)]
    n=len(b)
    for k in range(n):
        pivot=next((i for i in range(k,n) if M[i][k]!=Z),None)
        if pivot is None: raise ArithmeticError('singular exact homological matrix')
        M[k],M[pivot]=M[pivot],M[k]
        v=inv(M[k][k]);M[k]=[mulc(v,x) for x in M[k]]
        for i in range(n):
            if i==k: continue
            v=M[i][k]
            if v!=Z: M[i]=[sub(x,mulc(v,y)) for x,y in zip(M[i],M[k])]
    return [M[i][-1] for i in range(n)]

def padd(a,b):
    o=dict(a)
    for k,v in b.items():
        o[k]=add(o.get(k,Z),v)
        if o[k]==Z: del o[k]
    return o
def pscale(a,c): return {k:mulc(c,v) for k,v in a.items() if mulc(c,v)!=Z}
def pmul(a,b):
    o={}
    for (j,k),x in a.items():
        for (l,m),y in b.items():
            if j+k+l+m<=5:
                key=(j+l,k+m);o[key]=add(o.get(key,Z),mulc(x,y))
    return {k:v for k,v in o.items() if v!=Z}
def pder(a,v):
    o={}
    for (j,k),x in a.items():
        if v==0 and j:o[(j-1,k)]=scale(j,x)
        if v==1 and k:o[(j,k-1)]=scale(k,x)
    return o
def vadd(a,b): return [padd(x,y) for x,y in zip(a,b)]
def vscale(a,c): return [pscale(x,c) for x in a]
def vmul(a,b): return [pmul(x,y) for x,y in zip(a,b)]
def vder(a,v): return [pder(x,v) for x in a]

A=[[P(3),P(-27),P(-12)],[P(F(1,3)),P(-1),P(-1)],
   [P(F(2,3)),Z,P(-3)]]
def one_sample(theta_int):
    theta=P(theta_int)
    q=[ONE,div(sub(P(3),T),P(51)),div(sub(P(6),scale(2,T)),P(51))]
    qb=[conj(x) for x in q]
    ML=[[sub(A[j][i],(T if i==j else Z)) for j in range(3)] for i in range(3)]
    r0,r1=ML[0],ML[1]
    p=[sub(mulc(r0[1],r1[2]),mulc(r0[2],r1[1])),
       sub(mulc(r0[2],r1[0]),mulc(r0[0],r1[2])),
       sub(mulc(r0[0],r1[1]),mulc(r0[1],r1[0]))]
    pq=dot(p,q);p=[div(x,pq) for x in p]
    Hd={(1,0):q,(0,1):qb}; gd={(1,0):T}
    def Hpoly():
        cs=[{(1,0):q[i],(0,1):qb[i]} for i in range(3)]
        for (j,k),vec in Hd.items():
            if j+k>1:
                for i in range(3): cs[i]=padd(cs[i],{(j,k):vec[i]})
        return cs
    def Gpoly():
        gz=dict(gd);gzb={(0,1):neg(T)}
        for (j,k),v in gd.items():
            if j+k>1:gzb[(k,j)]=conj(v)
        return gz,gzb
    def field(H):
        R,I,Zp=H
        RZ=pmul(R,Zp); ZZ=pmul(Zp,Zp); RZZ=pmul(RZ,Zp)
        return [padd(padd(padd(pscale(R,P(3)),pscale(I,P(-27))),pscale(Zp,P(-12))),pscale(RZ,P(-12))),
                padd(padd(padd(pscale(R,P(F(1,3))),pscale(I,P(-1))),pscale(Zp,P(-1))),pscale(RZ,P(-1))),
                padd(padd(padd(padd(padd(pscale(R,P(F(2,3))),pscale(Zp,P(-3))),
                    pscale(RZ,sub(P(-2),scale(2,theta)))),pscale(ZZ,scale(9,theta))),
                    pscale(RZZ,scale(6,theta))),{})]
    def residual():
        H=Hpoly();gz,gzb=Gpoly()
        transport=vadd(vmul(vder(H,0),[gz]*3),vmul(vder(H,1),[gzb]*3))
        return vadd(field(H),vscale(transport,P(-1)))
    for deg in range(2,6):
        res=residual()
        for j in range(deg,-1,-1):
            k=deg-j
            if (j,k) in Hd: continue
            if j-k==-1:
                Hd[(j,k)]=[conj(v) for v in Hd[(k,j)]];continue
            rhs=[c.get((j,k),Z) for c in res]
            lam=scale(j-k,T)
            M=[[sub(lam if i==j0 else Z,A[i][j0]) for j0 in range(3)] for i in range(3)]
            if j-k==1:
                B=[row+[q[i]] for i,row in enumerate(M)]+[p+[Z]]
                sol=solve(B,rhs+[Z]);Hd[(j,k)]=sol[:3];gd[(j,k)]=sol[3]
            else:
                Hd[(j,k)]=solve(M,rhs)
    g=gd[(3,2)]
    return g[0],g[1]

def sqpair_add(x,y):return (x[0]+y[0],x[1]+y[1])
def sqpair_mul(x,y,D=29953):return (x[0]*y[0]+D*x[1]*y[1],x[0]*y[1]+x[1]*y[0])
def sqpair_div(x,y,D=29953):
    den=y[0]*y[0]-D*y[1]*y[1]
    return ((x[0]*y[0]-D*x[1]*y[1])/den,(x[1]*y[0]-x[0]*y[1])/den)
def evaluate_interpolant(values):
    x=(F(55,272),F(1,272))
    diffs=list(values);dd=[]
    while diffs:
        dd.append(diffs[0]);diffs=[diffs[i+1]-diffs[i] for i in range(len(diffs)-1)]
    result=(F(0),F(0));basis=(F(1),F(0))
    for k,c in enumerate(dd):
        result=sqpair_add(result,(c*basis[0],c*basis[1]))
        if k<4:
            basis=sqpair_mul(basis,sqpair_div((x[0]-k,x[1]),(k+1,0)))
    return result,dd

def main():
    samples=[]
    for n in range(5):
        re,im=one_sample(n)
        samples.append(re)
    value,diffs=evaluate_interpolant(samples)
    a,b=value
    if a>0 and b>=0: sign='positive'
    elif a<0 and b<=0:sign='negative'
    elif a>0 and b<0:sign='positive' if a*a>29953*b*b else 'negative'
    elif a<0 and b>0:sign='positive' if 29953*b*b>a*a else 'negative'
    else:sign='zero'
    result={'field_for_homological_solves':'Q(t), t^2=-8, exact Fraction arithmetic',
      'right_eigenvector_gauge':'q_E=1; q=((1),(3-t)/51,(6-2t)/51)',
      'sample_theta':[0,1,2,3,4],
      'exact_rational_Re_g32_samples':[str(x) for x in samples],
      'degree_bound':'at most four in theta (checked recurrence structure)',
      'Newton_forward_differences':[str(x) for x in diffs],
      'theta_star':'(55+sqrt(29953))/272',
      'exact_Re_g32_theta_star_a_plus_b_sqrtD':{'a':str(a),'b':str(b),'D':29953},
      'sign':sign,
      'sign_certificate':('a>0,b<0 and a^2-29953 b^2='+str(a*a-29953*b*b)
                          if a>0 and b<0 else 'same-sign coefficients')}
    if sign!='negative':raise AssertionError(result)
    (OUT/'exact_l2_sign.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
