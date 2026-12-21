from __future__ import annotations

"""Full-field periodic-orbit shooting along fixed-calibration Chen--Miller branches."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq, least_squares
from scipy.integrate import simpson

OUT = Path(__file__).resolve().parent
BASE = (
    Path(__file__).resolve().parents[1]
    / "open_loop"
    / "chen_miller_hopf"
    / "availability_and_sensitivity.json"
)
base = json.loads(BASE.read_text(encoding="utf-8"))["primary_w40"]
a, b, theta, alpha, beta, w = 6.25, 1.25, 5.0, 0.2, 0.04, 40.0
rH, sH, dH, IH, k, omega = (base[z] for z in ("r_H", "s_H", "d_H", "I_H", "k", "omega"))
xH = np.array([rH, sH, dH])
J = np.array(base["jacobian"])
vals, V = eig(J)
ix = int(np.argmin(np.abs(vals - 1j * omega)))
q = V[:, ix]
q *= np.exp(-1j * np.angle(q[np.argmax(abs(q))]))
q /= np.linalg.norm(q)
pvals, P = eig(J.T)
p = P[:, int(np.argmin(np.abs(pvals + 1j * omega)))]
p *= np.conj(1 / np.vdot(p, q))
T0 = 2 * np.pi / omega
ARMS = ("native", "availability")
RHO = (0.008, 0.012, 0.018, 0.027, 0.040)
RTOL = 3e-12
ATOL = 2e-14
STEP_DIV = 100


def equilibrium(I):
    fun = lambda z: np.log(z / (1 - z)) - w * b * z / (1 + (a + b) * z) + theta - I
    grid = np.linspace(1e-10, 1 - 1e-10, 2001)
    roots = []
    vals = [fun(z) for z in grid]
    for lo, hi, flo, fhi in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if flo * fhi < 0:
            roots.append(brentq(fun, lo, hi, xtol=1e-14))
    if not roots:
        raise RuntimeError(f"no equilibrium for I={I}")
    rr = max(roots)
    return np.array([rr, b * rr / (1 + (a + b) * rr), 1 / (1 + a * rr)])


def rhs(x, I, arm):
    rr, ss, dd = x
    z = w * ss - theta + I
    sig = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
    dep = (
        beta * (1 - dd - a * rr * dd)
        if arm == "native"
        else beta * k * (1 / (1 + a * rr) - dd)
    )
    return np.array([-rr + sig, alpha * (-ss + b * rr * dd * (1 - ss)), dep])


def jac(x, I, arm):
    rr, ss, dd = x
    sig = 1 / (1 + np.exp(-np.clip(w * ss - theta + I, -700, 700)))
    g = sig * (1 - sig)
    row3 = (
        np.array([-beta * a * dd, 0, -beta * (1 + a * rr)])
        if arm == "native"
        else np.array([-beta * k * a / (1 + a * rr) ** 2, 0, -beta * k])
    )
    return np.array(
        [
            [-1, w * g, 0],
            [
                alpha * b * dd * (1 - ss),
                -alpha * (1 + b * rr * dd),
                alpha * b * rr * (1 - ss),
            ],
            row3,
        ]
    )


def cycle_integrate(x0, T, I, arm, variational=False):
    if variational:
        y0 = np.r_[x0, np.eye(3).ravel()]

        def fun(t, y):
            x = y[:3]
            M = y[3:].reshape(3, 3)
            return np.r_[rhs(x, I, arm), (jac(x, I, arm) @ M).ravel()]
    else:
        y0 = x0
        fun = lambda t, y: rhs(y, I, arm)
    return solve_ivp(
        fun,
        (0, T),
        y0,
        method="DOP853",
        rtol=RTOL,
        atol=ATOL,
        max_step=T / STEP_DIV,
        dense_output=variational,
    )


def shoot(rho, I_guess, arm):
    eq = equilibrium(I_guess)
    xguess = eq + rho * (q + q.conj()).real
    # Unknowns are the full initial state, period, and input. Section phase and
    # projected radius remove the time-shift and trivial equilibrium solutions.
    y0 = np.r_[xguess, T0, I_guess]

    def residual(y):
        x = y[:3]
        T = y[3]
        I = y[4]
        if T <= 0:
            return np.ones(5) * 1e3
        sol = cycle_integrate(x, T, I, arm)
        if not sol.success:
            return np.ones(5) * 1e3
        z = np.vdot(p, x - equilibrium(I))
        return np.r_[sol.y[:3, -1] - x, z.imag, z.real - rho]

    fit = least_squares(
        residual, y0, xtol=2e-14, ftol=2e-14, gtol=2e-14, max_nfev=160, x_scale="jac"
    )
    res = residual(fit.x)
    x = fit.x[:3]
    T = fit.x[3]
    I = fit.x[4]
    if np.linalg.norm(res, np.inf) > 2e-9:
        raise RuntimeError(f"shoot failed {arm} rho={rho}: {res}, {fit.message}")
    if not (np.all(x > 0) and x[0] < 1 and x[2] < 1):
        raise RuntimeError(f"nonphysical initial state {arm} {rho}: {x}")
    sol = cycle_integrate(x, T, I, arm, True)
    M = sol.y[3:, -1].reshape(3, 3)
    mult = np.linalg.eigvals(M)
    tr = int(np.argmin(abs(mult - 1)))
    non = [z for j, z in enumerate(mult) if j != tr]
    # The radial multiplier is the nontrivial multiplier closest to 1; use Liouville for the strongly contracting one.
    radial = min(non, key=lambda z: abs(z - 1))
    div_grid = np.linspace(0, T, 8001)
    div_traj = sol.sol(div_grid)[:3].T
    div = simpson([np.trace(jac(traj_x, I, arm)) for traj_x in div_traj], x=div_grid)
    liouville = np.exp(div) / radial
    transverse = min(non, key=abs)
    # Dense extrema; include integration samples and interpolated dense grid.
    grid = np.linspace(0, T, 4001)
    traj = sol.sol(grid)[:3]
    rates = traj[0]
    availability = traj[2]
    release_prob = float(simpson(rates * availability, x=grid) / T)
    mean_availability = float(simpson(availability, x=grid) / T)
    identity_D = release_prob - (1 - mean_availability) / a
    lam = beta * k
    sclock = np.asarray([rhs(state, I, arm)[2] / (lam * state[2]) for state in traj.T])
    identity_A_rhs = (
        float(simpson(sclock * sclock / (1 + sclock), x=grid) / T / a)
        if arm == "availability"
        else None
    )
    # Equilibrium eigenvalues at same input are useful for locating the appropriate side.
    eig_eq = np.linalg.eigvals(jac(equilibrium(I), I, arm))
    return dict(
        arm=arm,
        rho=rho,
        I=I,
        delta_I=I - IH,
        initial_state=x.tolist(),
        period=T,
        period_ratio_H=T / T0,
        period_seconds=0.01 * T,
        rate_min=float(rates.min()),
        rate_max=float(rates.max()),
        rate_pp=float(np.ptp(rates)),
        availability_mean=float(simpson(availability, x=grid) / T),
        availability_eq=float(equilibrium(I)[2]),
        firing_rate_mean=float(simpson(rates, x=grid) / T),
        firing_rate_eq=float(equilibrium(I)[0]),
        firing_rate_mean_minus_eq=float(simpson(rates, x=grid) / T - equilibrium(I)[0]),
        synaptic_release_drive_mean=float(
            simpson(b * rates * availability, x=grid) / T
        ),
        synaptic_release_drive_eq=float(b * equilibrium(I)[0] * equilibrium(I)[2]),
        synaptic_release_drive_mean_minus_eq=float(
            simpson(b * rates * availability, x=grid) / T
            - b * equilibrium(I)[0] * equilibrium(I)[2]
        ),
        release_drive_proxy_mean=release_prob,
        release_drive_proxy_eq=float(equilibrium(I)[0] * equilibrium(I)[2]),
        release_drive_proxy_mean_minus_eq=float(
            release_prob - equilibrium(I)[0] * equilibrium(I)[2]
        ),
        release_drive_proxy_mean_shift_per_rho2=float(
            (release_prob - equilibrium(I)[0] * equilibrium(I)[2]) / (rho * rho)
        ),
        exact_mean_cycle_identity_D=float(identity_D),
        availability_clock_identity_rhs=identity_A_rhs,
        availability_clock_identity_difference=(
            float(identity_D - identity_A_rhs) if identity_A_rhs is not None else None
        ),
        mean_cycle_identity_D_per_rho2=float(identity_D / (rho * rho)),
        cycle_state_bounds={
            name: [float(np.min(traj[i])), float(np.max(traj[i]))]
            for i, name in enumerate(
                ("firing_rate_r", "synaptic_state_s", "availability_d")
            )
        },
        direct_transverse_precision_limited=bool(abs(transverse) < 1e-12),
        resource_mean_minus_eq=float(
            simpson(availability, x=grid) / T - equilibrium(I)[2]
        ),
        state_means=[float(simpson(traj[i], x=grid) / T) for i in range(3)],
        equilibrium=equilibrium(I).tolist(),
        mean_state_minus_eq=[
            float(simpson(traj[i], x=grid) / T - equilibrium(I)[i]) for i in range(3)
        ],
        floquet_all=[[float(z.real), float(z.imag)] for z in mult],
        floquet_nontrivial=[[float(z.real), float(z.imag)] for z in non],
        radial_multiplier=float(radial.real),
        liouville_transverse_multiplier=float(liouville.real),
        liouville_log_determinant=float(div),
        direct_transverse_eigenvalue=[float(transverse.real), float(transverse.imag)],
        max_nontrivial_modulus=float(max(abs(z) for z in non)),
        equilibrium_eigenvalues=[[float(z.real), float(z.imag)] for z in eig_eq],
        shooting_residual_inf=float(np.linalg.norm(res, np.inf)),
        physical_min_state=float(traj.min()),
        min_rate=float(rates.min()),
        max_rate=float(rates.max()),
    )


rows = []
for arm in ARMS:
    for rho in RHO:
        l1 = base["l1"][arm]["l1"]
        slope = base["published_input_current_unfolding"][
            "centered_finite_differences_by_step"
        ][arm]["1e-06"]
        c = omega * l1
        Ipred = IH - c * rho * rho / slope
        row = shoot(rho, Ipred, arm)
        row.update(
            local_prediction_delta_I=float(Ipred - IH),
            local_delta_I_error=float((row["delta_I"] - (Ipred - IH))),
        )
        rows.append(row)
        print(
            arm,
            rho,
            row["delta_I"],
            row["rate_pp"],
            row["period"],
            row["floquet_nontrivial"],
            flush=True,
        )


def shoot_at_input(target_I, arm):
    target_delta = target_I - IH
    seed = min(
        (z for z in rows if z["arm"] == arm),
        key=lambda z: abs(z["delta_I"] - target_delta),
    )
    xseed = np.asarray(seed["initial_state"]) + (
        equilibrium(target_I) - equilibrium(seed["I"])
    )
    y0 = np.r_[xseed, seed["period"], seed["rho"], seed["I"]]

    def residual(y):
        x, T, rho, I = y[:3], y[3], y[4], y[5]
        if T <= 0 or rho <= 0:
            return np.ones(6) * 1e3
        sol = cycle_integrate(x, T, I, arm)
        if not sol.success:
            return np.ones(6) * 1e3
        z = np.vdot(p, x - equilibrium(I))
        return np.r_[sol.y[:3, -1] - x, z.imag, z.real - rho, I - target_I]

    fit = least_squares(
        residual, y0, xtol=2e-14, ftol=2e-14, gtol=2e-14, max_nfev=200, x_scale="jac"
    )
    y = fit.x
    if y[4] <= 1e-5 or np.linalg.norm(residual(y), np.inf) > 2e-9:
        raise RuntimeError(
            f"matched input shooting failed {arm} deltaI={target_delta}: {residual(y)}"
        )
    row = shoot(y[4], target_I, arm)
    row["matched_abs_delta_I"] = abs(target_delta)
    row["matched_input_residual"] = abs(row["I"] - target_I)
    if row["matched_input_residual"] > 2e-10:
        raise RuntimeError(
            f"fixed-input shooting drifted from target by {row['matched_input_residual']}"
        )
    return row


matched = []
for dI in (0.0002, 0.0006, 0.0012):
    for arm, sign in (("native", 1), ("availability", -1)):
        row = shoot_at_input(IH + sign * dI, arm)
        matched.append(row)
        print(
            "matched",
            arm,
            dI,
            row["rate_pp"],
            row["period"],
            row["radial_multiplier"],
            flush=True,
        )

# convergence check: repeat one representative point at tighter integration tolerances
checks = []
saved = (RTOL, ATOL, STEP_DIV)
RTOL, ATOL, STEP_DIV = 1e-13, 5e-15, 180
for arm in ARMS:
    ref = next(z for z in rows if z["arm"] == arm and z["rho"] == 0.027)
    tight = shoot(0.027, ref["I"], arm)
    checks.append(
        {
            "arm": arm,
            "rho": 0.027,
            "rtol": RTOL,
            "atol": ATOL,
            "max_step": "T/180",
            "delta_I_abs_difference": abs(tight["delta_I"] - ref["delta_I"]),
            "rate_pp_abs_difference": abs(tight["rate_pp"] - ref["rate_pp"]),
            "period_abs_difference": abs(tight["period"] - ref["period"]),
            "radial_multiplier_abs_difference": abs(
                tight["radial_multiplier"] - ref["radial_multiplier"]
            ),
        }
    )
RTOL, ATOL, STEP_DIV = saved
for row in rows:
    if row["shooting_residual_inf"] > 2e-9 or row["max_nontrivial_modulus"] <= 0:
        raise RuntimeError("validation failure")
# Fundamental-period guard: no point may have a period near a submultiple of the Hopf period.
if any(row["period_ratio_H"] < 0.7 or row["period_ratio_H"] > 1.3 for row in rows):
    raise RuntimeError("period/fundamental guard failed")
all_branch_rows = rows + matched
result = {
    "study": "Fixed-calibration, full-field Chen--Miller periodic-orbit shooting",
    "parameters": {
        "w": w,
        "alpha": alpha,
        "beta": beta,
        "a": a,
        "b": b,
        "theta": theta,
        "I_H": IH,
        "r_H": rH,
        "omega": omega,
        "tau_r_seconds": 0.01,
        "fixed_k": k,
    },
    "arms": "native depression and physical-availability clock; k fixed at Hopf calibration, I varied as the published input parameter",
    "local_coefficients": {
        "native_l1": base["l1"]["native"]["l1"],
        "availability_l1": base["l1"]["availability"]["l1"],
        "input_slopes": {
            a: base["published_input_current_unfolding"][
                "centered_finite_differences_by_step"
            ][a]["1e-06"]
            for a in ARMS
        },
    },
    "method": "Unknown full initial state, period and input. Three flow-closure equations plus two Hopf-mode section equations (phase and fixed projected radius) are solved by nonlinear least squares; integrations use DOP853. Floquet multipliers integrate the full variational equation over the shot orbit.",
    "validation": {
        "closure_inf_max": max(z["shooting_residual_inf"] for z in all_branch_rows),
        "matched_input_residual_max": max(
            z.get("matched_input_residual", 0.0) for z in matched
        ),
        "all_physical_bounds_respected": all(
            all(
                lo >= -1e-10 and hi <= 1 + 1e-10
                for lo, hi in z["cycle_state_bounds"].values()
            )
            for z in all_branch_rows
        ),
        "mean_cycle_native_D_max_abs": max(
            abs(z["exact_mean_cycle_identity_D"])
            for z in all_branch_rows
            if z["arm"] == "native"
        ),
        "availability_clock_identity_max_abs_error": max(
            abs(z["availability_clock_identity_difference"])
            for z in all_branch_rows
            if z["arm"] == "availability"
        ),
        "period_guard": "All periods lie within 0.7--1.3 times linear Hopf period; all initial projected amplitudes are positive. Equilibrium is selected as the high-rate ON root at each input.",
        "tolerance": "rtol=3e-12, atol=2e-14, max_step=T/100",
        "tight_convergence": checks,
        "liouville_crosscheck": "Strongly contracting Floquet multiplier is estimated as exp(integral trace(J) dt)/radial_multiplier. Direct tiny eigenvalues are marked precision-limited and not interpreted when at roundoff scale.",
    },
    "matched_input_rows": matched,
    "rows": rows,
}
(OUT / "branch_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
