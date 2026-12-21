"""Independent symbolic audit of the D=1 dimensionless three-state family.

This checks the native invariant-plane reduction and planar radial coefficient,
then evaluates native and fixed-clock l1 directly from the full 3D B/C tensors.
It performs no trajectory integration or parameter search.
"""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


R, I, z = sp.symbols("R I z", real=True)
a, w = sp.symbols("a w", positive=True, real=True)
X = w**2
eta = R / a - z - R * z

# D=1, w_EE=a(a+1), g=a(X+1).
F_n = sp.Matrix(
    [
        -R - a * (X + 1) * I + a * (a + 1) * eta,
        -I + eta,
        -z + (a - 1) * eta,
    ]
)
F_f = sp.Matrix([F_n[0], F_n[1], (1 - a * z) * F_n[2]])
clock_both = 1 - a * z
F_both = sp.Matrix([F_n[0], clock_both * F_n[1], clock_both * F_n[2]])
variables = sp.Matrix([R, I, z])
origin = {R: 0, I: 0, z: 0}
A = F_n.jacobian(variables).subs(origin)

# Native invariant: xi=z-(a-1)I obeys xi'=-xi.
xi_dot = sp.factor(F_n[2] - (a - 1) * F_n[1])
assert sp.factor(xi_dot + (z - (a - 1) * I)) == 0
# The fixed clock breaks this off-equilibrium identity by -a*z*z'_N.
xi_dot_fixed = sp.factor(F_f[2] - (a - 1) * F_f[1])
assert sp.factor(xi_dot_fixed + (z - (a - 1) * I) + a * z * F_n[2]) == 0
xi_dot_both = sp.factor(F_both[2] - (a - 1) * F_both[1])
assert sp.factor(xi_dot_both + clock_both * (z - (a - 1) * I)) == 0

# Restrict to xi=0 and transform to canonical planar coordinates
# x=R, y=(-a R + a(X+a^2) I)/w.
x, y = sp.symbols("x y", real=True)
I_xy = (w * y + a * x) / (a * (X + a**2))
z_xy = (a - 1) * I_xy
sub_xy = {R: x, I: I_xy, z: z_xy}
Rdot = sp.factor(F_n[0].subs(sub_xy))
Idot = sp.factor(F_n[1].subs(sub_xy))
ydot = sp.factor((-a * Rdot + a * (X + a**2) * Idot) / w)
f_planar = sp.factor(Rdot + w * y)
g_planar = sp.factor(ydot - w * x)
Acoef = (a**2 - 1) / (X + a**2)
Jcoef = (a - 1) * (a - X) / (X + a**2)
f_expected = -a * Acoef * x**2 - w * Acoef * x * y
g_expected = a * Jcoef / w * x**2 + Jcoef * x * y
assert sp.factor(f_planar - f_expected) == 0
assert sp.factor(g_planar - g_expected) == 0

# Artificial invariant-preserving control: multiply both I and resource rows
# by c(z)=1-a*z. The native plane remains invariant, so reduce this arm there.
Rdot_both = sp.factor(F_both[0].subs(sub_xy))
Idot_both = sp.factor(F_both[1].subs(sub_xy))
ydot_both = sp.factor((-a * Rdot_both + a * (X + a**2) * Idot_both) / w)
f_both = sp.factor(Rdot_both + w * y)
g_both = sp.factor(ydot_both - w * x)
assert sp.factor(f_both - f_planar) == 0

# Guckenheimer-Holmes radial cubic coefficient for x'=-w y+f, y'=w x+g.
def GH_radial(f: sp.Expr, g: sp.Expr) -> sp.Expr:
    at0 = {x: 0, y: 0}
    fxx = sp.diff(f, x, 2).subs(at0)
    fxy = sp.diff(f, x, y).subs(at0)
    fyy = sp.diff(f, y, 2).subs(at0)
    gxx = sp.diff(g, x, 2).subs(at0)
    gxy = sp.diff(g, x, y).subs(at0)
    gyy = sp.diff(g, y, 2).subs(at0)
    cubic = (
        sp.diff(f, x, 3)
        + sp.diff(f, x, y, 2)
        + sp.diff(g, x, 2, y)
        + sp.diff(g, y, 3)
    ).subs(at0) / 16
    quadratic = (
        fxy * (fxx + fyy)
        - gxy * (gxx + gyy)
        - fxx * gxx
        + fyy * gyy
    ) / (16 * w)
    return sp.factor(cubic + quadratic)

L_native = GH_radial(f_planar, g_planar)
L_native_expected = a * (a - 1) ** 2 * (2 * a + 1 - X) / (
    8 * X * (X + a**2)
)
assert sp.factor(L_native - L_native_expected) == 0
L_both = GH_radial(f_both, g_both)
L_both_expected = a * (a - 1) ** 2 * (a + 1) / (8 * X * (X + a**2))
assert sp.factor(L_both - L_both_expected) == 0


def tensors(field: sp.Matrix):
    H, T = [], []
    for out in range(3):
        H.append(
            [
                [sp.diff(field[out], variables[i], variables[j]).subs(origin) for j in range(3)]
                for i in range(3)
            ]
        )
        T.append(
            [
                [
                    [
                        sp.diff(field[out], variables[i], variables[j], variables[k]).subs(origin)
                        for k in range(3)
                    ]
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )
    return H, T


def B(H, v1, v2):
    return sp.Matrix(
        [
            sum(H[o][i][j] * v1[i] * v2[j] for i in range(3) for j in range(3))
            for o in range(3)
        ]
    )


def C(T, v1, v2, v3):
    return sp.Matrix(
        [
            sum(
                T[o][i][j][k] * v1[i] * v2[j] * v3[k]
                for i in range(3)
                for j in range(3)
                for k in range(3)
            )
            for o in range(3)
        ]
    )


def direct_l1(field: sp.Matrix) -> sp.Expr:
    H, T = tensors(field)
    q = sp.Matrix([1, (a - sp.I * w) / (a * (X + a**2)), (a - 1) * (a - sp.I * w) / (a * (X + a**2))])
    left = (A.T - sp.I * w * sp.eye(3)).nullspace()[0].T
    left = sp.simplify(left / (left * q)[0])
    qb = sp.conjugate(q)
    h11 = A.inv() * B(H, q, qb)
    h20 = (2 * sp.I * w * sp.eye(3) - A).inv() * B(H, q, q)
    G = C(T, q, q, qb) - 2 * B(H, q, h11) + B(H, qb, h20)
    inner = sp.factor((left * G)[0])
    raw = sp.factor(sp.expand_complex(inner).as_real_imag()[0] / (2 * w))
    qnorm2 = sp.factor(sum(sp.conjugate(q[k]) * q[k] for k in range(3)))
    return sp.factor(raw / qnorm2)


N = a**4 + a**2 * X + a**2 - 2 * a + 2
P_fixed = -(2 * a + 1) * X**2 + (4 * a**2 + 9 * a - 1) * X + a * (a + 2)
l1_native_expected = a**3 * (a - 1) ** 2 * (2 * a + 1 - X) / (2 * w**3 * N)
l1_fixed_expected = a**2 * (a - 1) ** 2 * P_fixed / (2 * w**3 * (4 * X + 1) * N)
l1_native_direct = direct_l1(F_n)
l1_fixed_direct = direct_l1(F_f)
assert sp.factor(l1_native_direct - l1_native_expected) == 0
assert sp.factor(l1_fixed_direct - l1_fixed_expected) == 0
q = sp.Matrix([1, (a - sp.I * w) / (a * (X + a**2)), (a - 1) * (a - sp.I * w) / (a * (X + a**2))])
qnorm2 = sp.factor(sum(sp.conjugate(q[k]) * q[k] for k in range(3)))
L_fixed_port = sp.factor(w * l1_fixed_direct * qnorm2 / 4)
L_fixed_port_expected = (a - 1) ** 2 * P_fixed / (8 * X * (X + a**2) * (4 * X + 1))
assert sp.factor(L_fixed_port - L_fixed_port_expected) == 0

# The fixed numerator is strictly concave with one positive root. It is
# positive at the native zero X_N=2a+1, which orders the reversal interval.
X_native_zero = 2 * a + 1
assert sp.factor(P_fixed.subs(X, X_native_zero) - (11 * a**2 + 3 * a - 2)) == 0
assert sp.factor((11 * a**2 + 3 * a - 2).subs(a, 1)) > 0

# Here time is measured in baseline tau_rec units and D=tau_rec/tau_x.
# Scaling tau_rec by mu scales the rate rows by mu, while the resource row
# stays on the baseline recovery scale. Implicit differentiation gives
# Re(lambda'(1))=(a-1)/2.
lam, mu = sp.symbols("lam mu")
A_mu = sp.Matrix(
    [
        [mu * a, -mu * a * (X + 1), -mu * a * (a + 1)],
        [mu / a, -mu, -mu],
        [(a - 1) / a, 0, -a],
    ]
)
char_mu = A_mu.charpoly(lam).as_expr()
lambda_prime = sp.factor(-sp.diff(char_mu, mu) / sp.diff(char_mu, lam))
lambda_prime_at_hopf = sp.factor(lambda_prime.subs({mu: 1, lam: sp.I * w}))
alpha_prime = sp.factor(sp.expand_complex(lambda_prime_at_hopf).as_real_imag()[0])
assert sp.factor(alpha_prime - (a - 1) / 2) == 0

# Fixed-minus-native difference: its numerator has one positive root because
# the leading coefficient is positive and the constant term is negative.
Q_delta = (2 * a - 1) * X**2 - (4 * a**2 - 6 * a + 1) * X - a * (a - 1)
delta_expected = a**2 * (a - 1) ** 2 * Q_delta / (
    2 * w**3 * (4 * X + 1) * N
)
assert sp.factor(l1_fixed_expected - l1_native_expected - delta_expected) == 0
delta_positive_root = (
    4 * a**2 - 6 * a + 1
    + sp.sqrt((4 * a**2 - 6 * a + 1) ** 2 + 4 * (2 * a - 1) * a * (a - 1))
) / (2 * (2 * a - 1))

result = {
    "status": "symbolic identity checks passed",
    "native_invariant": "z-(a-1)I has derivative -(z-(a-1)I)",
    "fixed_off_equilibrium_invariant_derivative": "xi'_F=-xi-a*z*z'_N; the native plane is not invariant for fixed clock",
    "both_row_control_invariant_derivative": "xi'_B=-(1-a*z)*xi; the native plane remains invariant",
    "native_planar_radial_L": sp.sstr(L_native_expected),
    "both_row_control_planar_radial_L": sp.sstr(L_both_expected),
    "resource_only_fixed_common_R_coordinate_radial_L": sp.sstr(L_fixed_port_expected),
    "both_minus_native_radial_L": sp.sstr(sp.factor(L_both_expected - L_native_expected)),
    "native_unit_euclidean_q_l1": sp.sstr(l1_native_expected),
    "fixed_unit_euclidean_q_l1": sp.sstr(l1_fixed_expected),
    "fixed_sign_polynomial": sp.sstr(P_fixed),
    "fixed_minus_native_sign_polynomial": sp.sstr(Q_delta),
    "fixed_minus_native_positive_root": sp.sstr(delta_positive_root),
    "native_zero": "X_N=2a+1",
    "fixed_polynomial_at_native_zero": sp.sstr(11 * a**2 + 3 * a - 2),
    "common_mu_crossing_slope_for_D=tau_rec/tau_x": sp.sstr(alpha_prime),
    "ordering": "X_F>X_N for a>1; reversal has native l1<0 and fixed l1>0",
    "delta_sign": "sign(l1_F-l1_N)=sign(Q_delta); the ordering of coefficient magnitudes changes at its unique positive root",
}
out = Path(__file__).with_name("d1_symbolic_results.json")
out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
