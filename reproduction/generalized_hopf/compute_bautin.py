"""Degree-five Hopf normal form and independent high-precision return check.

The recurrence solves the center-manifold invariance equation in the complex
coordinates associated with the unit-Euclidean right Hopf vector. It retains
the resonant z|z|^2 and z|z|^4 terms and removes nonresonant terms. A separate
high-precision fixed-period integration checks the fifth-order radial drift.
Requires Python 3.10+ and mpmath.
"""
from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
MAX_DEG = 5


def add(a, b):
    c = dict(a)
    for key, value in b.items():
        c[key] = c.get(key, mp.mpc(0)) + value
        if abs(c[key]) < mp.mpf("1e-90"):
            del c[key]
    return c


def scale(a, c):
    return {key: value*c for key, value in a.items() if abs(value*c) >= mp.mpf("1e-90")}


def mul(a, b, maxdeg=MAX_DEG):
    out = {}
    for (j, k), x in a.items():
        for (l, m), y in b.items():
            key = (j+l, k+m)
            if sum(key) <= maxdeg:
                out[key] = out.get(key, mp.mpc(0)) + x*y
    return {key: value for key, value in out.items() if abs(value) >= mp.mpf("1e-90")}


def deriv(a, variable):
    out = {}
    for (j, k), value in a.items():
        if variable == 0 and j:
            out[(j-1, k)] = j*value
        elif variable == 1 and k:
            out[(j, k-1)] = k*value
    return out


def vadd(a, b):
    return [add(x, y) for x, y in zip(a, b)]


def vscale(a, c):
    return [scale(x, c) for x in a]


def vmul(a, b):
    return [mul(x, y) for x, y in zip(a, b)]


def vderiv(a, variable):
    return [deriv(x, variable) for x in a]


def solve_normal_form(theta_override=None, unit_q=True, precision=80):
    mp.mp.dps = precision
    a, X = mp.mpf(3), mp.mpf(8)
    omega = mp.sqrt(X)
    theta = ((55 + mp.sqrt(29953))/272 if theta_override is None
             else mp.mpf(theta_override))
    # Native linearization in (R,I,z); theta does not enter A.
    A = mp.matrix([[3, -27, -12], [mp.mpf(1)/3, -1, -1],
                   [mp.mpf(2)/3, 0, -3]])
    I3 = mp.eye(3)
    q0 = mp.matrix([1, (a-1j*omega)/(a*(X+a**2)),
                    (a-1)*(a-1j*omega)/(a*(X+a**2))])
    qnorm = mp.sqrt(sum(abs(q0[i])**2 for i in range(3)))
    q = q0/qnorm if unit_q else q0
    qb = mp.matrix([mp.conj(v) for v in q])
    Mleft = A.T - 1j*omega*I3
    # Null vector of Mleft from its first two rows, then normalize p q=1.
    r0 = [Mleft[0, j] for j in range(3)]
    r1 = [Mleft[1, j] for j in range(3)]
    p = mp.matrix([r0[1]*r1[2]-r0[2]*r1[1],
                   r0[2]*r1[0]-r0[0]*r1[2],
                   r0[0]*r1[1]-r0[1]*r1[0]]).T
    p = p/(p*q)[0]
    norm_tol = mp.power(10, -(precision-10))
    assert mp.norm(p*A-1j*omega*p) < norm_tol
    assert abs((p*q)[0]-1) < norm_tol
    if unit_q:
        assert abs(sum(abs(q[i])**2 for i in range(3))-1) < norm_tol

    # Polynomial vector field: eta=R/3-z-Rz; resource row is
    # (1-3 theta z)(-z+2 eta) at mu=1.
    # Store each vector coefficient in a dictionary keyed by (j,k).
    Hdict = {(1, 0): q, (0, 1): qb}
    gdict = {(1, 0): 1j*omega}

    def Hpoly():
        components = [{(1, 0): q[i], (0, 1): qb[i]} for i in range(3)]
        for (j, k), vec in Hdict.items():
            if j+k > 1:
                for i in range(3):
                    components[i] = add(components[i], {(j, k): vec[i]})
        return components

    def Gpolys():
        gz = dict(gdict)
        gzb = {(0, 1): -1j*omega}
        for (j, k), value in gdict.items():
            if j+k > 1:
                gzb[(k, j)] = mp.conj(value)
        return gz, gzb

    def field(Hc):
        Rf, If, Zf = Hc
        # F_R=3R-27I-12z-12Rz
        # F_I=R/3-I-z-Rz
        # F_z=2R/3-3z-2Rz-2theta Rz+9theta z^2+6theta Rz^2
        return [add(add(add(scale(Rf, 3), scale(If, -27)), scale(Zf, -12)),
                    scale(mul(Rf, Zf), -12)),
                add(add(add(scale(Rf, mp.mpf(1)/3), scale(If, -1)), scale(Zf, -1)),
                    scale(mul(Rf, Zf), -1)),
                add(add(add(add(add(scale(Rf, mp.mpf(2)/3), scale(Zf, -3)),
                                    scale(mul(Rf, Zf), -2-2*theta)),
                                scale(mul(Zf, Zf), 9*theta)),
                            scale(mul(mul(Rf, Zf), Zf), 6*theta)), {})]

    def residual():
        Hc = Hpoly()
        gz, gzb = Gpolys()
        dHdu, dHdv = vderiv(Hc, 0), vderiv(Hc, 1)
        transport = vadd(vmul(dHdu, [gz]*3), vmul(dHdv, [gzb]*3))
        return vadd(field(Hc), vscale(transport, -1))

    l1_g21 = None
    l2_g32 = None
    for degree in range(2, MAX_DEG+1):
        res = residual()
        # Solve positive-weight resonance first; negative-weight terms are
        # filled by conjugacy after their positive partner.
        for j in range(degree, -1, -1):
            k = degree-j
            if (j, k) in Hdict:
                continue
            if j-k == -1:
                partner = (k, j)
                Hdict[(j, k)] = mp.matrix([mp.conj(v) for v in Hdict[partner]])
                continue
            rhs = mp.matrix([res[i].get((j, k), mp.mpc(0)) for i in range(3)])
            lam = 1j*omega*(j-k)
            M = lam*I3-A
            if j-k == 1:
                bordered = mp.matrix(4, 4)
                for r in range(3):
                    for c in range(3):
                        bordered[r, c] = M[r, c]
                    bordered[r, 3] = q[r]
                    bordered[3, r] = p[r]
                bordered[3, 3] = 0
                solution = mp.lu_solve(bordered, mp.matrix([rhs[0], rhs[1], rhs[2], 0]))
                h = mp.matrix([solution[i] for i in range(3)])
                g = solution[3]
                gdict[(j, k)] = g
                if (j, k) == (2, 1):
                    l1_g21 = g
                elif (j, k) == (3, 2):
                    l2_g32 = g
            else:
                h = mp.lu_solve(M, rhs)
            Hdict[(j, k)] = h

    assert l1_g21 is not None and l2_g32 is not None
    # Check the known cubic coefficient convention l1=Re(g21)/omega.
    l1_known = mp.mpf(27)*mp.sqrt(2)/2528 * (272*theta**2-110*theta-99)/99
    # In Kuznetsov's factorial convention G21=2*g21 for this reduced
    # resonant term, hence l1=Re(g21)/omega.
    l1_reconstructed = mp.re(l1_g21)/omega
    if theta_override is None and unit_q:
        assert abs(l1_reconstructed-l1_known) < norm_tol

    # Two-parameter unfolding: alpha_mu is computed from the characteristic
    # polynomial of A(mu), whose resource row is divided by mu.
    # Use SymPy only for this small exact implicit-eigenvalue derivative.
    import sympy as sp
    la, ms = sp.symbols("la ms")
    As_sp = sp.Matrix([[3, -27, -12], [sp.Rational(1,3), -1, -1],
                       [sp.Rational(2,3)/ms, 0, -3/ms]])
    char = sp.factor(As_sp.charpoly(la).as_expr())
    alpha_mu_expr = sp.simplify(sp.re(-sp.diff(char, ms).subs({la: sp.I*sp.sqrt(8), ms: 1}) /
                                         sp.diff(char, la).subs({la: sp.I*sp.sqrt(8), ms: 1})))
    alpha_mu = mp.mpf(str(sp.N(alpha_mu_expr, 70)))
    pprime = 544*theta-110
    l1_theta = (-mp.mpf(-27)*mp.sqrt(2)/2528)*pprime/99
    # l1_N=-27 sqrt(2)/2528, so -l1_N is positive.
    det_unfolding = alpha_mu*l1_theta
    beta_theta = omega*l1_theta
    fold_r2_slope = -beta_theta/(2*mp.re(l2_g32))
    fold_mu_quadratic = beta_theta**2/(4*mp.re(l2_g32)*alpha_mu)

    return {"theta_star": theta, "omega": omega, "q": q, "p": p,
            "l1_g21": l1_g21, "l2_g32": l2_g32,
            "radial_cubic_coefficient": mp.re(l1_g21),
            "radial_quintic_coefficient": mp.re(l2_g32),
            "l1_convention_value": l1_reconstructed,
            "l2_convention_value": mp.re(l2_g32)/omega,
            "alpha_mu": alpha_mu, "l1_theta": l1_theta,
            "unfolding_determinant": det_unfolding, "beta_theta": beta_theta,
            "fold_r2_slope": fold_r2_slope, "fold_mu_quadratic": fold_mu_quadratic,
            "Hdict": Hdict}


def independent_return_check(data):
    """High-precision fixed-period radial drift from original three-state ODE."""
    theta = data["theta_star"]
    omega = data["omega"]
    q = data["q"]
    p = data["p"]
    Hdict = data["Hdict"]
    period = 2*mp.pi/omega

    def cm_point(w):
        wb = mp.conj(w)
        x = mp.matrix([0, 0, 0])
        for (j, k), vec in Hdict.items():
            for i in range(3):
                x[i] += vec[i]*w**j*wb**k
        return x

    def rhs(t, y):
        R, I, Z = y
        return [3*R-27*I-12*Z-12*R*Z,
                R/3-I-Z-R*Z,
                (1-3*theta*Z)*(2*R/3-3*Z-2*R*Z)]

    def invert_projected(x, guess):
        zeta = sum(p[i]*x[i] for i in range(3))
        def equations(u, v):
            w = mp.mpc(u, v)
            wb = mp.conj(w)
            pred = sum(p[i]*sum(vec[i]*w**j*wb**k for (j, k), vec in Hdict.items())
                       for i in range(3))
            return (mp.re(pred-zeta), mp.im(pred-zeta))
        u, v = mp.findroot(equations, (mp.re(guess), mp.im(guess)), tol=mp.mpf("1e-60"),
                           maxsteps=30)
        return mp.mpc(u, v)

    samples = []
    for radius in (mp.mpf("0.04"), mp.mpf("0.03"), mp.mpf("0.02")):
        x0 = cm_point(mp.mpc(radius))
        # mpmath's arbitrary-precision Taylor integrator is independent of the
        # degree-five homological recurrence used to obtain g32.
        sol = mp.odefun(rhs, 0, tuple(x0), tol=mp.mpf("1e-55"), degree=35)
        xT = mp.matrix(sol(period))
        zT = invert_projected(xT, mp.mpc(radius))
        observed = (abs(zT)-radius)/(period*radius**5)
        samples.append({"radius": str(radius), "radial_drift_over_T_r5": str(observed),
                        "predicted_Re_g32": str(mp.re(data["l2_g32"]))})
    return samples


def main():
    low_precision = solve_normal_form(precision=50)
    raw_gauge = solve_normal_form(unit_q=False, precision=80)
    data = solve_normal_form(precision=80)
    independent_l1 = solve_normal_form("0.5", precision=80)
    expected_l1_half = (mp.mpf(27)*mp.sqrt(2)/2528
                        * (272*mp.mpf("0.5")**2-110*mp.mpf("0.5")-99)/99)
    gauge_ratio = raw_gauge["l2_g32"]/data["l2_g32"]
    precision_diff = abs(low_precision["l2_g32"]-data["l2_g32"])
    if (mp.re(raw_gauge["l2_g32"]) >= 0 or mp.re(low_precision["l2_g32"]) >= 0
            or not (mp.re(gauge_ratio) > 0 and abs(mp.im(gauge_ratio)) < mp.mpf("1e-60"))
            or precision_diff > mp.mpf("1e-40")):
        raise AssertionError("second-Lyapunov sign changed across precision or eigenvector gauge")
    check = independent_return_check(data)
    summary = {"parameter": "a=3,D=1,X=8,mu=1,theta=(55+sqrt(29953))/272",
               "method": "complex center-manifold invariance equation and Hopf normal form through total degree five",
               "normalization": "centered resource state Z=b_star-b; unit-Euclidean right q; p A=i omega p and p q=1; complex CM coordinate w uses x=H(w,wbar)=qw+qbar wbar+...",
               "theta_star": mp.nstr(data["theta_star"], 40),
               "omega": mp.nstr(data["omega"], 30),
               "right_eigenvector_q": [mp.nstr(v, 25) for v in data["q"]],
               "left_eigenvector_row_p": [mp.nstr(v, 25) for v in data["p"]],
               "g21": mp.nstr(data["l1_g21"], 45),
               "g32": mp.nstr(data["l2_g32"], 45),
               "Kuznetsov_factorial_convention_G21": mp.nstr(2*data["l1_g21"], 45),
               "Kuznetsov_factorial_convention_G32": mp.nstr(12*data["l2_g32"], 45),
               "radial_cubic_Re_g21": mp.nstr(data["radial_cubic_coefficient"], 35),
               "radial_quintic_Re_g32": mp.nstr(data["radial_quintic_coefficient"], 35),
               "kuznetsov_l1_Re_G21_over_2omega": mp.nstr(data["l1_convention_value"], 35),
               "kuznetsov_l2_Re_G32_over_12omega": mp.nstr(data["l2_convention_value"], 35),
               "precision_and_q_gauge_check": {
                   "unit_q_80_digit_Re_g32": mp.nstr(mp.re(data["l2_g32"]), 25),
                   "unit_q_50_digit_Re_g32": mp.nstr(mp.re(low_precision["l2_g32"]), 25),
                   "unnormalized_q_80_digit_Re_g32": mp.nstr(mp.re(raw_gauge["l2_g32"]), 25),
                   "unnormalized_over_unit_g32_ratio": mp.nstr(gauge_ratio, 25),
                   "unit_q_precision_absolute_difference": mp.nstr(precision_diff, 8)},
               "independent_theta_half_l1_check": {
                   "theta": "0.5",
                   "CM_l1": mp.nstr(independent_l1["l1_convention_value"], 35),
                   "known_exact_l1": mp.nstr(expected_l1_half, 35),
                   "absolute_error": mp.nstr(abs(independent_l1["l1_convention_value"]-expected_l1_half), 12)},
               "crossing_slope_alpha_mu": mp.nstr(data["alpha_mu"], 35),
               "cubic_coefficient_theta_derivative": mp.nstr(data["l1_theta"], 35),
               "codim_two_unfolding_determinant": mp.nstr(data["unfolding_determinant"], 35),
               "physical_time_radial_beta_theta": mp.nstr(data["beta_theta"], 35),
               "fold_r_squared_leading_coefficient": mp.nstr(data["fold_r2_slope"], 35),
               "fold_mu_minus_one_leading_quadratic_coefficient": mp.nstr(data["fold_mu_quadratic"], 35),
               "independent_fixed_period_return_check": check,
               "interpretation": "The return check is a local radial-drift validation; the fold/coexistence description is the fifth-order generalized-Hopf normal form and is not a finite-amplitude global claim."}
    (HERE / "results.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
