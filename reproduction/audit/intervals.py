"""Enclose the six local Hopf calculations with rational interval arithmetic.

No numerical results files or floating-point operations are used. SymPy builds
the degree-three Taylor terms of the physical fields. Integer endpoints on a
decimal lattice give outward rounding, including division and square root.
Only the two rate brackets are supplied. They do not encode a sign or cycle.
"""
from functools import lru_cache
import itertools as it
import json
from math import isqrt, prod
from pathlib import Path
import sympy as sp

PLACES = 64
SCALE = 10 ** PLACES
HERE = Path(__file__).resolve().parent
# Narrow brackets around the zeros found by the separate bisection. The two
# endpoint tests and the derivative test below must succeed independently.
BRACKETS = {
    "chen": ("0.59128501783071735880598955109", "0.59128501783071735880598955110"),
    "cortes": ("7.30187588821846355539031495284", "7.30187588821846355539031495285"),
}


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def dec(v):
    sign = "-" if v < 0 else ""
    return sign + str(abs(v)//SCALE) + "." + str(abs(v) % SCALE).zfill(PLACES)


class Box:
    """Closed interval [lo, hi] / SCALE. No implicit float conversion."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        require(isinstance(lo, int) and isinstance(hi, int) and lo <= hi, "bad interval")
        self.lo, self.hi = lo, hi

    def bounds(self):
        return [dec(self.lo), dec(self.hi)]

    def sign(self):
        require(self.lo > 0 or self.hi < 0, "an interval contains zero")
        return 1 if self.lo > 0 else -1

    def __add__(self, b):
        if isinstance(b, Rect):
            return NotImplemented
        b = real(b)
        return Box(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if isinstance(b, Rect):
            return NotImplemented
        b = real(b)
        p = [x*y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Box(min(p)//SCALE, -((-max(p))//SCALE))

    __rmul__ = __mul__

    def inverse(self):
        self.sign()
        return Box(SCALE**2 // self.hi, -((-SCALE**2)//self.lo))

    def __truediv__(self, b):
        if isinstance(b, Rect):
            return NotImplemented
        return self * real(b).inverse()

    def __rtruediv__(self, b):
        return self.inverse() * b

    def __pow__(self, n):
        if n < 0:
            return self.inverse() ** (-n)
        return prod([self]*n, start=real(1))

    def sqrt(self):
        require(self.lo >= 0, "negative radicand")
        return Box(isqrt(self.lo*SCALE), isqrt(self.hi*SCALE)+1)


def real(n):
    if isinstance(n, Box):
        return n
    if isinstance(n, int):
        return Box(n*SCALE, n*SCALE)
    raise TypeError(type(n))


def point(s):
    v = sp.Rational(s)*SCALE
    require(v.is_Integer, "decimal not representable on lattice")
    return Box(int(v), int(v))


def exp_pos(x):
    """0 <= x <= 5. Bound the Taylor tail after n=96 by a geometric series."""
    require(x.lo >= 0 and x.hi <= 5*SCALE, "exponential argument")
    term = total = real(1)
    for n in range(1, 97):
        term = term*x/n
        total += term
    tail = (term*x/97) / (1-real(5)/98)
    return Box(total.lo, total.hi+tail.hi)


def log_small(x):
    """1 <= x <= 2. Bound the positive tail of the atanh series."""
    require(x.lo >= SCALE and x.hi <= 2*SCALE, "log argument")
    t = (x-1)/(x+1)
    t2, term, total = t*t, t, real(0)
    for n in range(80):
        total += term/(2*n+1)
        term *= t2
    tail = term/(161*(1-t2))
    return Box(2*total.lo, 2*(total.hi+tail.hi))


class Rect:
    """A real and an imaginary interval."""
    __slots__ = ("r", "i")

    def __init__(self, r, i=0):
        self.r, self.i = real(r), real(i)

    def conj(self):
        return Rect(self.r, -self.i)

    def norm2(self):
        return self.r*self.r+self.i*self.i

    def __neg__(self):
        return Rect(-self.r, -self.i)

    def __add__(self, other):
        b = rect(other)
        return Rect(self.r+b.r, self.i+b.i)

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, other):
        b = rect(other)
        return Rect(self.r*b.r-self.i*b.i, self.r*b.i+self.i*b.r)

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = rect(other)
        return (self*b.conj()) * b.norm2().inverse()

    def __rtruediv__(self, other):
        return rect(other)/self


def rect(z):
    return z if isinstance(z, Rect) else Rect(z)


def dot(a, b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def cross(x, y):
    return [x[j]*y[k]-x[k]*y[j] for j,k in ((1,2),(2,0),(0,1))]


def det(M):
    return dot(M[0], cross(M[1], M[2]))


def solve(M, v):
    d = det(M)
    cols = list(zip(*M,strict=True))
    return [det(cols[:i]+[v]+cols[i+1:])/d for i in range(3)]


def shifted(M, z):
    return [[(z if i==j else 0)-M[i][j] for j in range(3)] for i in range(3)]


r, e, k = sp.symbols("rate exp_neg k", real=True)
dx = sp.symbols("dx0:3",real=True)
Q = sp.Rational


@lru_cache(None)
def jets(model, arm):
    """Symbolic expansion about the equilibrium at rate r.

    e = exp(-2*r/3) for Cortes. The activation derivatives there depend
    only on 1-e, because softplus(input) = r at equilibrium. The constant
    value of the activation cancels the leak in each model.
    """
    if model == "chen":
        a, tau = 1+Q(25,4)*r, 25
        s0 = 5*r/(4+30*r)
        R, s, b = r+dx[0], s0+dx[1], 1/a+dx[2]
        t = 40*dx[1]
        rate = -dx[0]+r*(1-r)*(t+(1-2*r)*t**2/2+(1-6*r*(1-r))*t**3/6)
        act = -s/5+R*b*(1-s)/4
        field = [rate, act, None]
        row, drive = 2, 1+Q(25,4)*R
    else:
        u0 = 3*(2+3*r)/(20+9*r)
        a, tau = 1+u0*r/5, Q(1,5)
        E, b, u = r+dx[0], 1/a+dx[1], u0+dx[2]
        t = Q(307,100)*(u*E*b-u0*r/a)
        p, soft = 1-e, Q(3,2)
        rate = (-dx[0]+p*t+p*e*t**2/(2*soft)+p*e*(1-2*p)*t**3/(6*soft**2))*Q(1000,13)
        util = Q(3,10)*E*(1-u)-(10*u-3)/15
        field = [rate, None, util]
        row, drive = 1, 1+u*E/5
    resource = (1-drive*b)/tau
    if arm == "F":
        resource *= k*b
    if arm == "A":
        resource *= k/drive
    field[row] = resource
    # Repeated differentiation counts factorials automatically. Work with
    # mixed partials only once, then use symmetry in the contractions.
    origin = dict.fromkeys(dx,0)
    derivatives = {}
    for n in range(1,4):
        for ind in it.combinations_with_replacement(range(3), n):
            args = [dx[j] for j in ind]
            derivatives[ind] = [sp.diff(f,*args).subs(origin) for f in field]
    J = [[derivatives[(j,)][i] for j in range(3)] for i in range(3)]
    def total(expr):
        return sp.diff(expr,r) - Q(2,3)*e*sp.diff(expr,e)
    dJ = [[total(x) for x in line] for line in J]
    source_derivative = (1/(r*(1-r))-40*sp.diff(s0,r) if model=="chen" else
                         1/(1-e)-Q(307,100)*sp.diff(u0*r/a,r))
    return derivatives,J,dJ,a,tau,row,source_derivative

def evaluate(model, arm, rate, fixed_k=None, full=False):
    terms, J0, dJ0, a0, tau, row, ds = jets(model,arm)
    expo = exp_pos(2*rate/3) if model=="cortes" else real(1)
    env = {r:rate, e:1/expo}
    if fixed_k is not None:
        env[k] = fixed_k

    @lru_cache(None)
    def val(expr):
        if isinstance(expr, int):
            return real(expr)
        if expr in env:
            return env[expr]
        if expr.is_Rational:
            return real(int(expr.p))/int(expr.q)
        if expr.is_Mul:
            return prod(val(a) for a in expr.args)
        if expr.is_Add:
            return sum(val(a) for a in expr.args)
        if expr.is_Pow and expr.exp.is_Integer:
            return val(expr.base) ** int(expr.exp)
        raise TypeError(str(expr))

    to_matrix = lambda x: [[val(v) for v in line] for line in x]
    J, dJ = to_matrix(J0), to_matrix(dJ0)
    indices = range(3)
    a = -sum(J[i][i] for i in indices)
    b = (a*a-sum(J[i][j]*J[j][i] for i in indices for j in indices))/2
    d = -det(J)
    da = -sum(dJ[i][i] for i in indices)
    db = a*da-sum(J[i][j]*dJ[j][i] for i in indices for j in indices)
    dd = -sum(det(J[:i]+[dJ[i]]+J[i+1:]) for i in indices)
    residual, derivative = a*b-d, da*b+a*db-dd
    if not full:
        return residual, derivative
    require(residual.lo <= 0 <= residual.hi, "branch residual excludes zero")
    require(min(a.lo,b.lo)>0, "simple pair or transverse stability")
    # At a Hopf zero, d Re(lambda)/d rate = - (a*b-d)'/(2*(a^2+b)).
    sigma = -derivative/(2*(a*a+b)*val(ds))
    omega = b.sqrt()
    shift = shifted(J, Rect(0,omega))
    right = cross(shift[0],shift[1])
    qnorm = sum(x.norm2() for x in right).sqrt()
    q = [x/qnorm for x in right]
    qc = [x.conj() for x in q]
    left = cross(*list(zip(*shift,strict=True))[:2])
    norm = dot(left,q)
    left = [x/norm for x in left]
    # q need not be phase-fixed; the projections below are phase invariant.
    def tensor(*vec):
        v = [Rect(0) for _ in indices]
        for ind in it.product(indices,repeat=len(vec)):
            weight = prod(vv[j] for vv,j in zip(vec,ind,strict=True))
            for i,expr in enumerate(terms[tuple(sorted(ind))]):
                v[i] += val(expr)*weight
        return v
    v0 = solve(J, tensor(q,qc))
    v2 = solve(shifted(J,Rect(0,2*omega)),tensor(q,q))
    cubic = dot(left,tensor(q,q,qc)).r/(2*omega)
    mean = -dot(left,tensor(q,v0)).r/omega
    harmonic = dot(left,tensor(qc,v2)).r/(2*omega)
    pole_factor = val(a0)
    nu = omega*val(tau)/pole_factor
    K = nu*q[row].norm2()*(Rect(1,nu)*left[row]*q[row]).r/2
    if model=="chen":
        source = log_small(rate/(1-rate))-200*rate/(4+30*rate)+5
    else:
        # exp(2E/3)-1 lies in (2^6, 2^8) for these brackets. Pick a
        # power that keeps the ratio within the positive atanh range.
        v = expo-1
        power = (v.lo//SCALE).bit_length()-1
        source = real(3)*(log_small(v/(2**power))+power*log_small(real(2)))/2
        source -= real(307)/100*5*(1-1/pole_factor)
    boxes = dict(source=source, source_derivative=val(ds), k=pole_factor, omega=omega,
                 transverse=-a, hopf_derivative=derivative, input_slope=sigma,
                 cubic=cubic, mean=mean, harmonic=harmonic, l1=cubic+mean+harmonic, projection=K)
    for name,value in boxes.items():
        value.sign()
        require((value.hi-value.lo)*10**12 < SCALE, "wide interval "+name+" "+str(value.bounds()))
    return boxes


def main():
    report = {}
    for model,(lo,hi) in BRACKETS.items():
        r0, r1 = point(lo), point(hi)
        bracket = Box(r0.lo,r1.hi)
        fl = evaluate(model,"N",r0)[0]
        fr = evaluate(model,"N",r1)[0]
        require(fl.sign()*fr.sign()==-1, "no sign change")
        data = {"bracket":[lo,hi], "endpoint_residuals":[fl.bounds(),fr.bounds()]}
        fixed = None
        for arm in "NFA":
            results = evaluate(model,arm,bracket,fixed,True)
            if arm == "N":
                # k is constant for subsequent derivatives, even though its
                # precise value at the native root is enclosed in an interval.
                fixed = results["k"]
            data[arm] = {name:v.bounds() for name,v in results.items()}
            print(model,arm, "l1",data[arm]["l1"],"input slope",data[arm]["input_slope"])
        report[model] = data
    (HERE/"intervals.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
