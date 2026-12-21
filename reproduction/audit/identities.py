"""Exact checks for the resource identities, filter-coordinate proof and step gap."""
import sympy as sp

x, b, d, k, a, tau, c, t, u = sp.symbols("x b d k a tau c t u", real=True)
native = (1-a*x)/tau
reciprocal = k*x*native
direct = k*(1/a-x)/tau
assert sp.cancel(direct-reciprocal-tau*k/a*native**2) == 0
assert all(sp.cancel(sp.diff(direct-reciprocal, z).subs(x,1/a))==0
           for z in [a,x,k,tau])
s0, s1, w = sp.symbols("s0 s1 w", positive=True)
mean = w*s0+(1-w)*s1
harmonic = 1/(w/s0+(1-w)/s1)
gap = w*(1-w)*(s0-s1)**2/(w*s1+(1-w)*s0)
assert sp.cancel(mean-harmonic-gap)==0
assert sp.cancel(gap.subs(w,sp.S.Half)-(s0-s1)**2/(2*(s0+s1)))==0
def h(v):
    return v+c*v**3/6+c**2*v**5/20
hp = sp.diff(h(x),x)
assert sp.expand(hp-(sp.Rational(3,4)+(1+c*x**2)**2/4))==0
delta = (h(t*(u+d))-h(t*u))/hp.subs(x,t*u)-t*d
third = sp.series(delta,t,0,4).removeO().expand()
assert sp.expand(third-c*t**3*(3*u*d**2+d**3)/6)==0
# Extract the coefficients on q and its conjugate, with q_b=z, conj(q_b)=Z.
z, Z, w1, w2, v = sp.symbols("z Z w1 w2 v")
b_lin = z*w1+Z*w2
d_lin = sp.I*v*(z*w1-Z*w2)
term = third.subs({u:b_lin,d:d_lin,t:1}).expand().coeff(w1,2).coeff(w2,1)
assert sp.expand(2*term-c*v**2*(1+sp.I*v)*z**2*Z)==0
print("Exact row, rate-step, monotonicity and polarisation identities verified.")

# The homogeneous Chen-Miller extension mixes only incoming activation.
# All three laws have the same depletion row in the Jacobian at calibration.
rate, activation, avail, chi, lam = sp.symbols("r s b chi lam", real=True)
decay_s = sp.Rational(1,5)+rate*avail/4
decay_b = sp.Rational(1,25)+rate/4
gain = 10*rate*(1-rate)*avail*(1-activation)
mode = sp.Matrix([
    [-1, 40*rate*(1-rate)*chi, 0],
    [avail*(1-activation)/4, -decay_s, rate*(1-activation)/4],
    [-avail/4, 0, -decay_b],
])
polynomial = (lam*sp.eye(3)-mode).det()
expected = (lam+1)*(lam+decay_s)*(lam+decay_b)-chi*gain*(lam+sp.Rational(1,25))
assert sp.expand(polynomial-expected) == 0
leading, a1, a2, a3 = sp.Poly(polynomial,lam).all_coeffs()
assert leading == 1 and sp.expand(a1-1-decay_s-decay_b) == 0
def transverse_change(expr):
    return sp.factor(expr-expr.subs(chi,1))
assert sp.expand(transverse_change(a2)-(1-chi)*gain) == 0
assert sp.expand(transverse_change(a3)-(1-chi)*gain/25) == 0
assert sp.expand(transverse_change(a1*a2-a3)-(1-chi)*gain*(a1-sp.Rational(1,25))) == 0
print("Exact Chen-Miller modal polynomial and transverse Hurwitz differences verified.")
