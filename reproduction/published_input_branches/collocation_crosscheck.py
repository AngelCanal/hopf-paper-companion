"""Independent fixed-input periodic BVP cross-check at |I-I_H|=0.0006."""

import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent
D = json.loads((OUT / "branch_results.json").read_text(encoding="utf-8"))
BASE = json.loads(
    (
        OUT.parent
        / "open_loop"
        / "chen_miller_hopf"
        / "availability_and_sensitivity.json"
    ).read_text(encoding="utf-8")
)["primary_w40"]
a, b, theta, alpha, beta, w = 6.25, 1.25, 5.0, 0.2, 0.04, 40.0
rH, sH, dH, IH, k, omega = (BASE[z] for z in ("r_H", "s_H", "d_H", "I_H", "k", "omega"))
J = np.asarray(BASE["jacobian"])
vals, V = eig(J)
q = V[:, np.argmin(abs(vals - 1j * omega))]
q *= np.exp(-1j * np.angle(q[np.argmax(abs(q))]))
q /= np.linalg.norm(q)
e, PV = eig(J.T)
p = PV[:, np.argmin(abs(e + 1j * omega))]
p *= np.conj(1 / np.vdot(p, q))


def eq(I):
    f = lambda z: np.log(z / (1 - z)) - w * b * z / (1 + (a + b) * z) + theta - I
    grid = np.linspace(1e-10, 1 - 1e-10, 1001)
    v = [f(x) for x in grid]
    roots = [
        brentq(f, x0, x1)
        for x0, x1, y0, y1 in zip(grid[:-1], grid[1:], v[:-1], v[1:])
        if y0 * y1 < 0
    ]
    z = max(roots)
    return np.array([z, b * z / (1 + (a + b) * z), 1 / (1 + a * z)])


def rhs(x, I, arm):
    r, s, d = x
    sig = 1 / (1 + np.exp(-np.clip(w * s - theta + I, -700, 700)))
    dep = (
        beta * (1 - d - a * r * d)
        if arm == "native"
        else beta * k * (1 / (1 + a * r) - d)
    )
    return np.array([-r + sig, alpha * (-s + b * r * d * (1 - s)), dep])


def check(arm, delta):
    row = next(
        z
        for z in D["matched_input_rows"]
        if z["arm"] == arm and abs(z["matched_abs_delta_I"] - delta) < 1e-10
    )
    I = row["I"]
    equilibrium = eq(I)
    x0 = np.asarray(row["initial_state"])
    T0 = row["period"]
    seed = solve_ivp(
        lambda t, y: rhs(y, I, arm),
        (0, T0),
        x0,
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        dense_output=True,
    )
    mesh = np.linspace(0, 1, 180)
    yseed = seed.sol(mesh * T0)

    def fun(t, y, par):
        return par[0] * np.column_stack(
            [rhs(y[:, j], I, arm) for j in range(y.shape[1])]
        )

    def bc(ya, yb, par):
        return np.r_[yb - ya, np.vdot(p, ya - equilibrium).imag]

    sol = solve_bvp(
        fun, bc, mesh, yseed, p=np.array([T0]), tol=2e-8, max_nodes=10000, verbose=0
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    T = float(sol.p[0])
    grid = np.linspace(0, 1, 4001)
    orbit = sol.sol(grid)
    closure = float(np.linalg.norm(sol.y[:, -1] - sol.y[:, 0], np.inf))
    ratepp = float(np.ptp(orbit[0]))
    phase = float(abs(np.vdot(p, sol.y[:, 0] - equilibrium).imag))
    return {
        "arm": arm,
        "abs_delta_I": delta,
        "period_seconds": 0.01 * T,
        "period_model_units": T,
        "rate_peak_to_peak": ratepp,
        "shooting_rate_peak_to_peak": row["rate_pp"],
        "rate_peak_to_peak_abs_difference": abs(ratepp - row["rate_pp"]),
        "shooting_period_seconds": row["period_seconds"],
        "period_seconds_abs_difference": abs(0.01 * T - row["period_seconds"]),
        "periodic_boundary_residual_inf": closure,
        "phase_residual": phase,
        "bvp_nodes": int(sol.x.size),
    }


rows = [check(arm, 0.0006) for arm in ("native", "availability")]
result = {
    "method": "Independent SciPy solve_bvp periodic collocation at fixed I, with free period and Hopf-mode phase pin; the collocation solver updates the orbit independently of the shooting solver.",
    "rows": rows,
}
(OUT / "collocation_crosscheck.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(json.dumps(result, indent=2))
