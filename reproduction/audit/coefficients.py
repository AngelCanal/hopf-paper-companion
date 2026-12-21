"""Independent circuit calculation using mpmath only. No archived results as inputs.

Solve the native Hopf condition in a rate bracket, freeze the calibration, and
differentiate the physical ODEs in complex directions. A left *row* represents
p^H. Mixed second and third derivatives are obtained by polarisation, without
using any of the symbolic derivatives in the other reproduction scripts.
"""
import json
from pathlib import Path
import mpmath as mp

HERE = Path(__file__).resolve().parent
BRACKETS = {"chen": (".58", ".60"), "cortes": ("7.28", "7.36")}


def branch(model, r):
    """Return state, source input, 1 + kappa * drive, recovery time, row index."""
    if model == "chen":
        s = 5 * r / (4 + 30 * r)
        a = 1 + 25 * r / 4
        return mp.matrix([r, s, 1/a]), mp.log(r/(1-r)) - 40*s + 5, a, 25, 2
    u = 3 * (2 + 3*r) / (20 + 9*r)
    a = 1 + u*r/5
    source = 3*mp.log(mp.expm1(2*r/3))/2 - 307*u*r/(100*a)
    return mp.matrix([r, 1/a, u]), source, a, mp.mpf(1)/5, 1


def field(model, arm, current, k, c=0):
    """H uses h_c(t) = v + c*v^3/6 + c^2*v^5/20, v=t-1/k."""
    def row(x, a, tau):
        if arm == "N":
            return (1-a*x)/tau
        if arm == "F":
            return (k*x)*(1-a*x)/tau
        if arm == "A":
            return k*(1/a-x)/tau
        if arm != "H":
            raise ValueError(arm)
        def h(v):
            return v + c*v**3/6 + c*c*v**5/20
        v = x - 1/k
        return (k/tau)*(h(1/a-1/k)-h(v))/(1+c*v*v/2+c*c*v**4/4)

    def evaluate(y):
        if model == "chen":
            r, s, x = y
            return mp.matrix([
                1/(1+mp.exp(5-40*s-current))-r,
                (-s + 5*r*x*(1-s)/4)/5,
                row(x, 1+25*r/4, 25)])
        E, x, u = y
        drive = (307*u*x*E/100+current)*2/3
        return mp.matrix([
            (3*mp.log1p(mp.exp(drive))/2-E)*1000/13,
            row(x, 1+u*E/5, mp.mpf(1)/5),
            3*E*(1-u)/10-(10*u-3)/15])
    return evaluate


def jac(model, r, arm="N", k=None):
    """Analytic Jacobian at equilibrium, with k fixed for either filter."""
    y, _, a, tau, _ = branch(model, r)
    m = 1 if arm == "N" else k/a
    if model == "chen":
        _, s, x = y
        return mp.matrix([[-1, 40*r*(1-r), 0],
                          [x*(1-s)/4, -mp.mpf(1)/5-r*x/4, r*(1-s)/4],
                          [-m*x/4, 0, -m*a/tau]])
    _, x, u = y
    g = -mp.expm1(-2*r/3)*307/100
    return mp.matrix([[(g*u*x-1)*1000/13, g*u*r*1000/13, g*x*r*1000/13],
                      [-m*u*x, -m*a/tau, -m*r*x],
                      [3*(1-u)/10, 0, -3*r/10-mp.mpf(2)/3]])


def invariants(J):
    trace = sum(J[i,i] for i in range(3))
    b = (trace**2 - sum((J*J)[i,i] for i in range(3)))/2
    return -trace, b, -mp.det(J)


def hopf(model, r):
    a, b, d = invariants(jac(model, r))
    return a*b-d


def solve(model):
    lo, hi = map(mp.mpf, BRACKETS[model])
    sign = hopf(model, lo)
    if sign * hopf(model, hi) >= 0:
        raise ArithmeticError("unbracketed root")
    for _ in range(mp.mp.prec + 5):
        mid = (lo+hi)/2
        if sign * hopf(model, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def modes(J, omega):
    def null(M):
        a, b = M[0,:], M[1,:]
        return mp.matrix([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                          a[0]*b[1]-a[1]*b[0]])
    M = J - 1j*omega*mp.eye(3)
    q = null(M)
    q = q/(mp.norm(q)*mp.sign(q[0]))
    left = null(M.T).T
    return q, left/(left*q)[0]


def tensors(fun, y):
    def directional(v, n):
        return mp.matrix([mp.diff(lambda t: fun(y+t*v)[j], 0, n) for j in range(3)])
    def B(u, v):
        return (directional(u+v, 2)-directional(u-v, 2))/4
    def C(u, v, w):
        return (directional(u+v+w, 3) - directional(u+v-w, 3)
                - directional(u-v+w, 3) + directional(u-v-w, 3))/24
    return directional, B, C


def audit(model):
    r = solve(model)
    y, current, k, tau, index = branch(model, r)
    J = jac(model, r)
    a, b, _ = invariants(J)
    if min(a, b) <= 0:
        raise ArithmeticError("noncritical eigenvalue or frequency check failed")
    omega = mp.sqrt(b)
    q, left = modes(J, omega)
    qc = q.conjugate()
    R2 = 2j*omega*mp.eye(3)-J
    condition = lambda M: mp.mnorm(M, mp.inf)*mp.mnorm(M**-1, mp.inf)
    residuals = [abs(hopf(model, r)), mp.norm(J*q-1j*omega*q),
                 mp.norm(left*J-1j*omega*left), abs((left*q)[0]-1), abs(mp.norm(q)-1)]
    ratio = omega*tau/k
    slope_c = ratio*abs(q[index])**2*mp.re((1+1j*ratio)*left[index]*q[index])/2
    rows = {}
    basis = [mp.eye(3)[:,i] for i in range(3)]
    def contractions(arm, c=0):
        fun = field(model, arm, current, k, c)
        first, B, C = tensors(fun, y)
        residuals.append(mp.norm(fun(y)))
        residuals.extend(mp.norm(first(v,1)-J*v) for v in basis)
        h11 = -mp.lu_solve(J, B(q,qc))
        h20 = mp.lu_solve(R2, B(q,q))
        terms = [mp.re((left*t)[0])/(2*omega)
                 for t in (C(q,q,qc), 2*B(q,h11), B(qc,h20))]
        return terms, B, h11

    second = {}
    for arm in "NFA":
        terms, B, h11 = contractions(arm)
        second[arm] = B
        dJ = mp.matrix(3,3)
        for i in range(3):
            for j in range(3):
                dJ[i,j] = mp.diff(lambda t: jac(model,t,arm,k)[i,j], r)
        slope = mp.re((left*dJ*q)[0])/mp.diff(lambda t: branch(model,t)[1], r)
        rows[arm] = dict(terms=terms, l1=sum(terms), radial=omega*sum(terms),
                         cancellation=sum(map(abs,terms))/abs(sum(terms)),
                         input_slope=slope, mean_state=mp.re(h11[index]))
    residuals.append(mp.norm(second["F"](q,qc)-second["N"](q,qc)))
    diff = second["A"](q,qc)-second["F"](q,qc)
    residuals.append(mp.norm(diff-2*tau*omega**2*abs(q[index])**2*basis[index]))
    # This sign check is numerical. No stored coefficient or sign enters the solve.
    threshold = -rows["A"]["l1"]/slope_c
    controls = []
    for c in (mp.mpf(0), mp.mpf(1500 if model == "chen" else 200)):
        terms, B, _ = contractions("H", c)
        errors = [mp.norm(B(v,w)-second["A"](v,w)) for v in basis for w in basis]
        residuals += errors + [abs(sum(terms)-rows["A"]["l1"]-c*slope_c)]
        controls.append(dict(c=c, l1_direct=sum(terms), hessian_error=max(errors)))
    if max(residuals) > mp.power(10, -mp.mp.dps+10):
        raise ArithmeticError(f"residual check failed: {max(residuals)}")
    return dict(model=model, bracket=BRACKETS[model], state=list(y), source=current, k=k,
                omega=omega, period_seconds=2*mp.pi/omega/(100 if model=="chen" else 1),
                transverse=-a, condition_J=condition(J), condition_second=condition(R2),
                max_residual=max(residuals), rows=rows, projection=slope_c,
                zero_of_cubic=threshold, direct_tests=controls,
                mode_q=[[v.real,v.imag] for v in q], left_row=[[v.real,v.imag] for v in left])


def main():
    report = {}
    for name in BRACKETS:
        with mp.workdps(40):
            coarse = audit(name)
        with mp.workdps(75):
            fine = audit(name)
            differences = [abs(coarse[key]-fine[key]) for key in
                           ("omega", "source", "transverse", "projection", "zero_of_cubic")]
            for arm in "NFA":
                lo, hi = coarse["rows"][arm], fine["rows"][arm]
                differences.extend(abs(lo[k]-hi[k]) for k in ("input_slope", "l1", "cancellation"))
                differences.extend(abs(x-y) for x,y in zip(lo["terms"],hi["terms"]))
            if max(differences) > mp.mpf("1e-28"):
                raise ArithmeticError("precision refinement failed")
            fine["max_change_40_75_dps"] = max(differences)
            fine["max_residual_40_dps"] = coarse["max_residual"]
            report[name] = fine
    text = json.dumps(report, indent=2, default=lambda v: mp.nstr(v, 32))
    (HERE/"coefficients.json").write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
