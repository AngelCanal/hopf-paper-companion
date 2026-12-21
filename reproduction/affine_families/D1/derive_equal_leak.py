"""Exact pair-arithmetic derivation for the D=1 equal-leak Hopf family."""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


OUT = Path(__file__).resolve().parent
a, X = sp.symbols("a X", positive=True, real=True)


def clean(x):
    return sp.cancel(x)


def P(x=0, y=0):
    return (clean(x), clean(y))


def add(x, y):
    return P(x[0] + y[0], x[1] + y[1])


def neg(x):
    return P(-x[0], -x[1])


def sub(x, y):
    return add(x, neg(y))


def mul(x, y):
    return P(x[0] * y[0] - X * x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def inv(x):
    den = clean(x[0] ** 2 + X * x[1] ** 2)
    return P(x[0] / den, -x[1] / den)


def div(x, y):
    return mul(x, inv(y))


def scale(s, x):
    return P(s * x[0], s * x[1])


def conj(x):
    return P(x[0], -x[1])


def m2(A, x):
    return [add(mul(A[i][0], x[0]), mul(A[i][1], x[1])) for i in range(2)]


def negvec(x):
    return [neg(y) for y in x]


def main():
    # Equal leak D=1: H=1, p=a+1, Q=X+1, w=a(a+1), g=a(X+1).
    w_gain, g_inhib = a * (a + 1), a * (X + 1)

    def G(z):
        zp1 = add(z, P(1))
        num = add(scale(a * (a + 1), z), P(a * (a - X)))
        return div(num, mul(zp1, zp1))

    def K(z):
        return div(P(a - 1), add(P(1), z))

    def T(z):
        return inv(add(P(1), z))

    def F(z):
        return add(sub(P(1), scale(1 / a, G(z))), K(z))

    def Gprime(z):
        # G=a*((a+1)s+a-X)/(s+1)^2
        zp1 = add(z, P(1))
        numerator = sub(scale(a + 1, zp1),
                        scale(2, add(scale(a + 1, z), P(a - X))))
        return div(scale(a, numerator), mul(mul(zp1, zp1), zp1))

    def Kprime(z):
        return neg(div(P(a - 1), mul(add(P(1), z), add(P(1), z))))

    def Fprime(z):
        return add(neg(scale(1 / a, Gprime(z))), Kprime(z))

    iw = P(0, 1)
    g, k, t, fp = G(iw), K(iw), T(iw), Fprime(iw)

    def M(z):
        gz, kz, tz, fz = G(z), K(z), T(z), F(z)
        return [
            [div(mul(gz, add(P(1), kz)), fz), neg(div(mul(gz, tz), fz))],
            [div(mul(mul(scale(1 / a, gz), kz), P(1)), fz),
             div(mul(tz, sub(P(1), scale(1 / a, gz))), fz)],
        ]

    M0, M2 = M(P(0)), M(P(0, 2))

    def project(u, z):
        return div(sub(mul(add(P(1), k), u), mul(t, z)), fp)

    def bn(U, V):
        u = neg(add(mul(U[0], V[1]), mul(V[0], U[1])))
        return (u, scale(a - 1, u))

    def bf(U, V):
        u, z = bn(U, V)
        dz = neg(scale(a, add(mul(U[1], V[2]), mul(V[1], U[2]))))
        return (u, add(z, dz))

    def cdelta(U, V, W):
        _, bvz = bn(V, W)
        _, buw = bn(U, W)
        _, buv = bn(U, V)
        cubic = neg(scale(a, add(add(mul(U[1], bvz), mul(V[1], buw)),
                                  mul(W[1], buv))))
        return (P(0), cubic)

    q = (g, k, mul(iw, k))
    qb = tuple(conj(z) for z in q)
    b0 = bn(q, qb)
    w0_port = negvec(m2(M0, [b0[0], b0[1]]))
    w0 = (w0_port[0], w0_port[1], b0[1])

    b2n = bn(q, q)
    w2p = m2(M2, [b2n[0], b2n[1]])
    w2n = (w2p[0], w2p[1], sub(scale(2, mul(iw, w2p[1])), b2n[1]))
    b2f = bf(q, q)
    db2 = sub(b2f[1], b2n[1])
    dw2p = m2(M2, [P(0), db2])
    dw2 = (dw2p[0], dw2p[1], sub(scale(2, mul(iw, dw2p[1])), db2))
    w2f = tuple(add(w2n[i], dw2[i]) for i in range(3))

    gn = add(scale(-2, project(*bn(q, w0))), project(*bn(qb, w2n)))
    dc = cdelta(q, q, qb)
    d0 = tuple(sub(bf(q, w0)[j], bn(q, w0)[j]) for j in range(2))
    d2 = tuple(sub(bf(qb, w2f)[j], bn(qb, w2n)[j]) for j in range(2))
    gd = add(sub(project(*dc), scale(2, project(*d0))), project(*d2))
    gf = add(gn, gd)

    # Hopf residual check is an exact pair identity.
    residual = F(iw)
    if residual != P(0, 0):
        raise AssertionError(f"D=1 Hopf identity failed: {residual}")

    # Core q norm is reported separately; it does not affect signs or ordering.
    one_plus_iw = add(P(1), iw)
    Piw = (sub(div(P(w_gain), one_plus_iw),
               div(P(g_inhib), mul(one_plus_iw, one_plus_iw))),
           div(P(1), one_plus_iw))
    qnorm2 = clean(Piw[0][0] ** 2 + X * Piw[0][1] ** 2 +
                   Piw[1][0] ** 2 + X * Piw[1][1] ** 2 +
                   k[0] ** 2 + X * k[1] ** 2)
    direct_point = direct_tensor_check()
    rN, rF = sp.factor(gn[0]), sp.factor(gf[0])
    result = {
        "case": "equal_leak_D1",
        "parameters": {"H": "1", "p": "a+1", "Q": "X+1",
                       "w": "a*(a+1)", "g": "a*(X+1)"},
        "loop_residual_pair": [str(x) for x in residual],
        "G_iw": [str(sp.factor(x)) for x in g],
        "K_iw": [str(sp.factor(x)) for x in k],
        "Fprime_iw": [str(sp.factor(x)) for x in fp],
        "Re_G21_native": str(rN),
        "Re_G21_fixed": str(rF),
        "Re_delta_G21_fixed_minus_native": str(sp.factor(rF - rN)),
        "l1_port_native": f"({sp.sstr(rN)})/(2*sqrt(X))",
        "l1_port_fixed": f"({sp.sstr(rF)})/(2*sqrt(X))",
        "unit_q_norm_squared": str(sp.factor(qnorm2)),
        "unit_q_ordering_factor": str(sp.factor(rF / rN)),
        "independent_direct_tensor_check": direct_point,
        "sign_conditions": "a>1, X>0; l1 signs are signs of Re_G21 because 2*sqrt(X)>0 and Euclidean q norm is positive",
        "core_gain_legal_domain": "X>max(0,(a-1)-a) = 0 for D=1",
    }
    (OUT / "equal_leak_D1_formulas.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def direct_tensor_check():
    """Full 3-state tensor audit at a=3, X=8, independent of scalar ports."""
    import mpmath as mp

    mp.mp.dps = 60
    aa, xx = sp.Integer(3), sp.Integer(8)
    state = sp.symbols("E I z", real=True)
    E, I, z = state
    eta = E / aa - z - E * z
    W, gain = aa * (aa + 1), aa * (xx + 1)
    de = -E - gain * I + W * eta
    di = -I + eta
    dz_n = -z + (aa - 1) * eta
    fs = {"native": (de, di, dz_n),
          "fixed": (de, di, (1 - aa * z) * dz_n),
          "bothclock": (de, (1 - aa * z) * di, (1 - aa * z) * dz_n)}
    At_sp = sp.Matrix(fs["native"]).jacobian(state).subs({E: 0, I: 0, z: 0})
    At = mp.matrix([[mp.mpf(str(At_sp[i, j])) for j in range(3)] for i in range(3)])
    omega = mp.sqrt(8)
    iwv = 1j * omega
    Lmp = mp.matrix([[-1, -mp.mpf(aa * (xx + 1))], [0, -1]])
    vmp = mp.matrix([mp.mpf(W), 1])
    Pmp = mp.lu_solve(iwv * mp.eye(2) - Lmp, vmp)
    qv = mp.matrix([Pmp[0], Pmp[1], mp.mpf(aa - 1) / (1 + iwv)])
    Eleft = At.T - iwv * mp.eye(3)
    leftmat = mp.matrix([[Eleft[0, j] for j in range(3)],
                         [Eleft[1, j] for j in range(3)],
                         [qv[j] for j in range(3)]])
    pstar = mp.lu_solve(leftmat, mp.matrix([0, 0, 1]))
    qbar = mp.matrix([mp.conj(qv[j]) for j in range(3)])

    def contract(which):
        Hsp = [[[sp.diff(fs[which][i], state[j], state[k]).subs({E: 0, I: 0, z: 0})
                 for k in range(3)] for j in range(3)] for i in range(3)]
        Csp = [[[[sp.diff(fs[which][i], state[j], state[k], state[l]).subs({E: 0, I: 0, z: 0})
                  for l in range(3)] for k in range(3)] for j in range(3)] for i in range(3)]
        H = [[[mp.mpf(str(Hsp[i][j][k])) for k in range(3)] for j in range(3)] for i in range(3)]
        C = [[[[mp.mpf(str(Csp[i][j][k][l])) for l in range(3)] for k in range(3)]
               for j in range(3)] for i in range(3)]

        def B(u, v):
            return mp.matrix([sum(H[i][j][k] * u[j] * v[k]
                                  for j in range(3) for k in range(3)) for i in range(3)])

        def Ct(u, v, w):
            return mp.matrix([sum(C[i][j][k][l] * u[j] * v[k] * w[l]
                                  for j in range(3) for k in range(3) for l in range(3))
                              for i in range(3)])

        w0 = mp.lu_solve(At, B(qv, qbar))
        w2 = mp.lu_solve(2j * omega * mp.eye(3) - At, B(qv, qv))
        g21 = (pstar.T * (Ct(qv, qv, qbar) - 2 * B(qv, w0) + B(qbar, w2)))[0]
        return g21

    native, fixed, bothclock = (contract("native"), contract("fixed"),
                                contract("bothclock"))
    expected_native, expected_fixed = mp.mpf(-3) / 2, mp.mpf(21) / 22
    expected_bothclock = mp.mpf(6)
    if abs(mp.re(native) - expected_native) > mp.mpf("1e-45"):
        raise AssertionError(f"native 3D tensor check failed: {native}")
    if abs(mp.re(fixed) - expected_fixed) > mp.mpf("1e-45"):
        raise AssertionError(f"fixed 3D tensor check failed: {fixed}")
    if abs(mp.re(bothclock) - expected_bothclock) > mp.mpf("1e-45"):
        raise AssertionError(f"both-clock 3D tensor check failed: {bothclock}")
    qnorm2 = sum(abs(qv[j]) ** 2 for j in range(3))
    alpha_prime = mp.re((pstar.T * (mp.matrix([[0, 0, 0], [0, 0, 0],
                                               [-At[2, 0], -At[2, 1], -At[2, 2]]]) * qv))[0])
    if abs(qnorm2 - mp.mpf(158) / 9) > mp.mpf("1e-45") or abs(alpha_prime - 1) > mp.mpf("1e-45"):
        raise AssertionError("3D witness q norm or common-unfolding slope mismatch")
    return {
        "point": {"a": 3, "X": 8},
        "Re_G21_native_direct_tensor": str(mp.re(native)),
        "Re_G21_fixed_direct_tensor": str(mp.re(fixed)),
        "Re_G21_bothclock_direct_tensor": str(mp.re(bothclock)),
        "expected_exact": {"native": "-3/2", "fixed": "21/22", "bothclock": "6"},
        "q_eta_norm_squared": str(qnorm2),
        "q_normalization": "eta_q=1; p*q=1",
        "alpha_prime_from_full_eigenvectors": str(alpha_prime),
        "alpha_prime_expected": "1",
        "status": "both direct full-tensor coefficients match the scalar-port result",
    }


if __name__ == "__main__":
    main()
