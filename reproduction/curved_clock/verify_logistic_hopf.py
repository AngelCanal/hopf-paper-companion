"""Symbolic and numerical check of the curved-activation Hopf witness.

Run with: python verify_logistic_hopf.py
Requires SymPy, NumPy, and SciPy.
"""
from __future__ import annotations

import json
import math
import csv
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eig

OUT = Path(__file__).resolve().parent
R, I, z, mu = sp.symbols("R I z mu", real=True)


def build_fields(p: sp.Expr, slope: sp.Expr):
    # A logistic centered at probability p, scaled to unit derivative.
    c2 = slope * (1 - 2 * p)
    c3 = slope**2 * (1 - 6 * p * (1 - p))
    u = R / 2 - z - R * z
    x_e = 6 * u - 4 * I
    x_i = u
    def jet(x):
        return x + c2 * x**2 / 2 + c3 * x**3 / 6
    f_common = sp.Matrix([-R + jet(x_e), -I + jet(x_i), (-z + u) / mu])
    f_fixed = sp.Matrix([f_common[0], f_common[1], (1 - 2*z) * f_common[2]])
    return f_common, f_fixed, c2, c3


def tensors(field: sp.Matrix):
    vars_ = (R, I, z)
    at0 = {R: 0, I: 0, z: 0}
    A = field.jacobian(vars_).subs(at0)
    B = [[[sp.diff(field[o], vars_[i], vars_[j]).subs(at0)
           for j in range(3)] for i in range(3)] for o in range(3)]
    C = [[[[sp.diff(field[o], vars_[i], vars_[j], vars_[k]).subs(at0)
            for k in range(3)] for j in range(3)] for i in range(3)] for o in range(3)]
    return A, B, C


def jet_l1(p: float, slope: float, fixed: bool):
    c2 = slope * (1 - 2*p)
    c3 = slope*slope * (1 - 6*p*(1-p))
    # Construct the exact cubic Taylor jet from the closed-form logistic derivatives.
    fs, ff, _, _ = build_fields(sp.Float(p), sp.Float(slope))
    fs = ff if fixed else fs
    As, Bs, Cs = tensors(fs)
    subs = {mu:1}
    A = np.array(As.subs(subs), dtype=complex)
    B = np.array([[[sp.N(x.subs(subs)) for x in row] for row in plane] for plane in Bs], dtype=complex)
    C = np.array([[[[sp.N(x.subs(subs)) for x in row] for row in plane] for plane in cube] for cube in Cs], dtype=complex)
    vals, vl, vr = eig(A, left=True, right=True)
    k = int(np.argmin(np.abs(vals-1j)))
    q = vr[:,k] / np.linalg.norm(vr[:,k])
    # scipy left eigenvector convention: a^H A=lambda a^H
    a = vl[:,k]
    a = a / np.vdot(a,q).conjugate()
    def b(v,w): return np.einsum('oij,i,j->o',B,v,w)
    def c(v,w,x): return np.einsum('oijk,i,j,k->o',C,v,w,x)
    h0 = np.linalg.solve(A,b(q,q.conj()))
    h2 = np.linalg.solve(2j*np.eye(3)-A,b(q,q))
    g = c(q,q,q.conj())-2*b(q,h0)+b(q.conj(),h2)
    return float(np.real(np.vdot(a,g))/2), A


def full_sigmoid_l1(p: float, slope: float, fixed: bool, radius: float = 0.002):
    """Independent Richardson-extrapolated mixed stencils on the full sigmoid RHS."""
    logit = math.log(p/(1-p))
    def activation(x):
        return (1/(1+np.exp(-(logit+slope*x)))-p)/(slope*p*(1-p))
    def field(x):
        r, ii, zz = x
        u = r/2-zz-r*zz
        out = np.array([-r+activation(6*u-4*ii), -ii+activation(u), -zz+u], dtype=complex)
        if fixed: out[2] *= 1-2*zz
        return out
    # Linearization is independent of p and slope because activation'(0)=1.
    A = np.array([[2.,-4.,-6.],[.5,-1.,-1.],[.5,0.,-2.]])
    vals, vl, vr = eig(A.astype(complex), left=True, right=True)
    k = int(np.argmin(abs(vals-1j)))
    q=vr[:,k]/np.linalg.norm(vr[:,k]); a=vl[:,k]
    a=a/np.vdot(a,q).conjugate()
    def mixed(vectors, h):
        total=np.zeros(3,dtype=complex); order=len(vectors)
        for mask in range(1<<order):
            signs=np.array([1 if (mask>>j)&1 else -1 for j in range(order)])
            total += np.prod(signs)*field(h*sum(sign*vectors[j] for j,sign in enumerate(signs)))
        return total/(2**order*h**order)
    def extrap(vectors):
        coarse=mixed(vectors,radius); fine=mixed(vectors,radius/2)
        return (4*fine-coarse)/3
    def b(v,w): return extrap((v,w))
    def c(v,w,x): return extrap((v,w,x))
    h0=np.linalg.solve(A,b(q,q.conj())); h2=np.linalg.solve(2j*np.eye(3)-A,b(q,q))
    G=c(q,q,q.conj())-2*b(q,h0)+b(q.conj(),h2)
    return float(np.real(np.vdot(a,G))/2), float(np.linalg.norm(A@q-1j*q))


def cauchy_derivative(fun, order: int, radius: float = 0.01, count: int = 256):
    angles=2*np.pi*np.arange(count)/count
    points=radius*np.exp(1j*angles)
    return math.factorial(order)/(count*radius**order)*sum(
        fun(x)*np.exp(-1j*order*angle) for x,angle in zip(points,angles))


def main():
    p = sp.Rational(1,10)
    slope = sp.Rational(10,9)
    fN, fF, c2, c3 = build_fields(sp.Symbol('p'), sp.Symbol('s'))
    # Exact cubic jet at the stated operating point.
    fN = fN.subs({sp.Symbol('p'):p, sp.Symbol('s'):slope, mu:1})
    fF = fF.subs({sp.Symbol('p'):p, sp.Symbol('s'):slope, mu:1})
    AN, BN, CN = tensors(fN); AF, BF, CF = tensors(fF)
    assert AN == AF
    assert sp.factor((sp.eye(3)*sp.Symbol('lam')-AN).det() - (sp.Symbol('lam')+1)*(sp.Symbol('lam')**2+1)) == 0
    # Direct exact coefficients with the q_E=1 eigenvector gauge, followed by
    # Euclidean normalization, match the manuscript convention.
    def exact(field):
        A, B, C = tensors(field); A=sp.Matrix(A)
        q0=(A-sp.I*sp.eye(3)).nullspace()[0]
        q=sp.simplify(q0/sp.sqrt(sum(sp.conjugate(v)*v for v in q0)))
        ell=(A.T-sp.I*sp.eye(3)).nullspace()[0].T
        ell=sp.simplify(ell/(ell*q)[0]); qb=sp.conjugate(q)
        def bb(v,w): return sp.Matrix([sum(B[o][i][j]*v[i]*w[j] for i in range(3) for j in range(3)) for o in range(3)])
        def cc(v,w,x): return sp.Matrix([sum(C[o][i][j][k]*v[i]*w[j]*x[k] for i in range(3) for j in range(3) for k in range(3)) for o in range(3)])
        h0=A.inv()*bb(q,qb); h2=(2*sp.I*sp.eye(3)-A).inv()*bb(q,q)
        g=cc(q,q,qb)-2*bb(q,h0)+bb(qb,h2)
        return sp.factor(sp.re((ell*g)[0])/2)
    ln, lf = exact(fN), exact(fF)
    assert sp.simplify(ln + sp.Rational(194,1485)) == 0
    assert sp.simplify(lf - sp.Rational(14,135)) == 0
    # Independently differentiate the full logistic response on a complex circle.
    p_float, s_float = 0.1, 10/9
    logit = math.log(p_float/(1-p_float))
    sigmoid = lambda x: (1/(1+np.exp(-(logit+s_float*x)))-p_float)/(s_float*p_float*(1-p_float))
    full_derivatives = [cauchy_derivative(sigmoid,n) for n in (1,2,3)]
    expected_derivatives = [1.,8/9,46/81]
    assert max(abs(x-y) for x,y in zip(full_derivatives,expected_derivatives)) < 2e-10
    full_checks={}
    for arm, exact_value in ((False,float(ln)),(True,float(lf))):
        numeric, eigen_residual = full_sigmoid_l1(p_float,s_float,arm)
        full_checks["fixed" if arm else "native"]={"full_sigmoid_l1":numeric,
            "exact_cubic_jet_l1":exact_value,"absolute_error":abs(numeric-exact_value),
            "eigenpair_residual":eigen_residual}
        assert abs(numeric-exact_value)<2e-7
    rows=[]
    for pv in (0.09,0.10,0.11):
        for sv in (1.08,10/9,1.14):
            n, A = jet_l1(pv,sv,False)
            f, AFn = jet_l1(pv,sv,True)
            rows.append({"p":pv,"logit_slope":sv,"activation_second_derivative":sv*(1-2*pv),
                         "activation_third_derivative":sv**2*(1-6*pv*(1-pv)),
                         "l1_native":n,"l1_fixed":f,"crossing_slope_native":0.5,
                         "crossing_slope_fixed":0.5,"shared_hopf_residual":float(np.linalg.norm(A-AFn))})
            assert n < 0 < f
    lam=sp.symbols("lam")
    fm, _, _, _ = build_fields(p, slope)
    Am=fm.jacobian((R,I,z)).subs({R:0,I:0,z:0})
    char=sp.factor((lam*sp.eye(3)-Am).det())
    crossing=sp.simplify(sp.re(-sp.diff(char,mu).subs({mu:1,lam:sp.I}) /
                                 sp.diff(char,lam).subs({mu:1,lam:sp.I})))
    assert crossing == sp.Rational(1,2)
    # At p=.1 each l1 is a quadratic in logit slope. Report the exact interval
    # containing s=10/9 on which the signs remain opposite.
    s_symbol=sp.symbols("s", positive=True)
    fns, ffs, _, _=build_fields(p,s_symbol)
    ln_s,lf_s=exact(fns.subs(mu,1)),exact(ffs.subs(mu,1))
    roots_native=sp.solve(sp.together(ln_s).as_numer_denom()[0],s_symbol)
    roots_fixed=sp.solve(sp.together(lf_s).as_numer_denom()[0],s_symbol)
    roots_native=sorted((x for x in roots_native if x.is_real and x>0),key=lambda x:float(x))
    roots_fixed=sorted((x for x in roots_fixed if x.is_real and x>0),key=lambda x:float(x))
    assert len(roots_native)==len(roots_fixed)==2
    # The operating slope lies in the upper interval: native is negative,
    # fixed is positive, between the upper roots of their quadratic formulas.
    rn,rf=roots_native[1],roots_fixed[1]
    slope_interval=(rf,rn)
    opposite_intervals=[(roots_native[0],roots_fixed[0]),(roots_fixed[1],roots_native[1])]
    assert slope_interval[0]<slope<slope_interval[1]
    result={"status":"exact symbolic and neighborhood checks passed",
            "activation":"(sigmoid(logit(p)+s*u)-p)/(s*p*(1-p))",
            "parameters":{"p":str(p),"logit_slope":str(slope)},
            "activation_derivatives":{"first":"1","second":str(sp.Rational(8,9)),"third":str(sp.Rational(46,81))},
            "jacobian":[[2,-4,-6],[sp.Rational(1,2),-1,-1],[sp.Rational(1,2),0,-2]],
            "characteristic_polynomial":"(lambda+1)(lambda^2+1)",
            "native_l1":str(ln),"fixed_l1":str(lf),
            "full_sigmoid_complex_stencil_check":full_checks,
            "full_sigmoid_cauchy_activation_derivatives":[float(np.real(x)) for x in full_derivatives],
            "exact_l1_at_p_0_1_as_function_of_logit_slope":{"native":str(ln_s),"fixed":str(lf_s),
                "native_sign_boundaries":[str(x) for x in roots_native],
                "fixed_sign_boundaries":[str(x) for x in roots_fixed],
                "opposite_sign_slope_intervals":[[str(a),str(b)] for a,b in opposite_intervals],
                "opposite_sign_slope_interval":[str(slope_interval[0]),str(slope_interval[1])],
                "opposite_sign_slope_interval_decimal":[float(slope_interval[0]),float(slope_interval[1])]},
            "clock_crossing_slope_dReLambda_dmu_at_mu1":str(crossing),
            "neighborhood":rows,
            "scope":"The neighborhood varies logistic operating probability p and logit slope s while fixing activation value 0 and unit slope at equilibrium. Cubic jets determine local Hopf coefficients. It is not a physiological calibration."}
    (OUT/"logistic_hopf_results.json").write_text(json.dumps(result,indent=2,default=str)+"\n",encoding="utf-8")
    with (OUT/"logistic_hopf_neighborhood.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!="neighborhood"},indent=2,default=str))
    print("neighborhood rows:",len(rows),"sign checks passed")


if __name__ == "__main__":
    main()
