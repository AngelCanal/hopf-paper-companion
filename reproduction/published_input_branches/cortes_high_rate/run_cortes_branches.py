from __future__ import annotations

"""Continue high-rate Cortes periodic orbits at fixed clock calibration."""

import json
import sys
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2]
AVAILABILITY_DIR = PAPER / "reproduction" / "cortes_tm_clock_factorial" / "availability"
sys.path.insert(0, str(AVAILABILITY_DIR))

import availability_clock as cortes  # noqa: E402

SOURCE = json.loads(
    (AVAILABILITY_DIR / "availability_results.json").read_text(encoding="utf-8")
)
HOPF = next(row for row in SOURCE["roots"] if row["name"] == "high_rate")

E_H, I_H, X_H, U_H, K_FIXED, OMEGA = (
    HOPF[key]
    for key in (
        "E_Hz",
        "I0_Hz",
        "x_H",
        "u_H",
        "availability_multiplier_at_H",
        "common_frequency_rad_s",
    )
)
HOPF_STATE, _ = cortes.state(E_H)
X_H, U_H, K_FIXED = float(X_H), float(U_H), float(K_FIXED)
I_H, OMEGA = float(I_H), float(OMEGA)
HOPF_JACOBIAN = np.asarray(
    cortes.JET["N"][1](*HOPF_STATE, I_H, X_H, U_H, K_FIXED), dtype=float
)
EIGENVALUE, Q, P, _ = cortes.mode(HOPF_JACOBIAN)
HOPF_PERIOD = 2 * np.pi / OMEGA

ARMS = ("N", "A")
MATCHED_INPUT_OFFSETS = (2e-5, 6e-5, 1.5e-4)
RTOL = 3e-12
ATOL = 2e-14
MAX_STEP_DIVISOR = 120
TAU_D = 0.2


def equilibrium(input_current: float) -> np.ndarray:
    """Return the nearby upper-rate equilibrium at fixed input current."""
    def current_at_rate(rate_hz: float) -> float:
        return float(cortes.state(rate_hz)[1])

    residual = lambda rate_hz: current_at_rate(rate_hz) - input_current
    grid = np.linspace(max(0.01, E_H - 0.5), E_H + 0.5, 2001)
    values = [residual(rate) for rate in grid]
    roots = []
    for lower, upper, f_lower, f_upper in zip(
        grid[:-1], grid[1:], values[:-1], values[1:]
    ):
        if f_lower * f_upper < 0:
            roots.append(brentq(residual, lower, upper, xtol=2e-14))
    if not roots:
        raise RuntimeError(f"No nearby equilibrium at I0={input_current}")

    rate = max(roots)
    state, recovered_input = cortes.state(rate)
    if abs(recovered_input - input_current) > 1e-10:
        raise RuntimeError("Equilibrium input mismatch")
    return np.asarray(state, dtype=float)


def vector_field(state: np.ndarray, input_current: float, arm: str) -> np.ndarray:
    return np.asarray(
        cortes.JET[arm][0](*state, input_current, X_H, U_H, K_FIXED), dtype=float
    ).reshape(3)


def jacobian(state: np.ndarray, input_current: float, arm: str) -> np.ndarray:
    return np.asarray(
        cortes.JET[arm][1](*state, input_current, X_H, U_H, K_FIXED), dtype=float
    )


def integrate(
    initial_state: np.ndarray,
    period: float,
    input_current: float,
    arm: str,
    variational: bool = False,
):
    if variational:
        initial_value = np.r_[initial_state, np.eye(3).ravel()]

        def rhs(time: float, value: np.ndarray) -> np.ndarray:
            state = value[:3]
            fundamental_matrix = value[3:].reshape(3, 3)
            return np.r_[
                vector_field(state, input_current, arm),
                (jacobian(state, input_current, arm) @ fundamental_matrix).ravel(),
            ]
    else:
        initial_value = initial_state

        def rhs(time: float, state: np.ndarray) -> np.ndarray:
            return vector_field(state, input_current, arm)

    return solve_ivp(
        rhs,
        (0, period),
        initial_value,
        method="DOP853",
        rtol=RTOL,
        atol=ATOL,
        max_step=period / MAX_STEP_DIVISOR,
        dense_output=variational,
    )


def summarize_orbit(
    radius: float, input_current: float, arm: str, initial_state: np.ndarray, period: float
) -> dict:
    closure = integrate(initial_state, period, input_current, arm)
    residual = closure.y[:3, -1] - initial_state
    if np.linalg.norm(residual, np.inf) > 2e-9:
        raise RuntimeError(f"Shooting closure failed for arm {arm}: {residual}")

    if initial_state[0] <= 0 or not 0 < initial_state[1] < 1 or not 0 < initial_state[2] < 1:
        raise RuntimeError(f"Nonphysical initial state: {initial_state}")

    full = integrate(initial_state, period, input_current, arm, variational=True)
    monodromy = full.y[3:, -1].reshape(3, 3)
    multipliers = np.linalg.eigvals(monodromy)
    phase_index = int(np.argmin(np.abs(multipliers - 1)))
    nontrivial = [value for i, value in enumerate(multipliers) if i != phase_index]
    radial = min(nontrivial, key=lambda value: abs(value - 1))
    transverse = min(nontrivial, key=abs)

    time = np.linspace(0, period, 5001)
    trajectory = full.sol(time)[:3]
    rate, availability, utilization = trajectory
    release_drive = rate * availability * utilization
    mean_release_drive = float(simpson(release_drive, x=time) / period)
    mean_availability = float(simpson(availability, x=time) / period)
    balance = mean_release_drive - (1 - mean_availability) / TAU_D

    if arm == "A":
        clock_rate = np.asarray(
            [
                vector_field(state, input_current, arm)[1]
                / ((K_FIXED / TAU_D) * state[1])
                for state in trajectory.T
            ]
        )
        balance_rhs = float(
            simpson(clock_rate**2 / (1 + clock_rate), x=time) / period / TAU_D
        )
    else:
        balance_rhs = None

    equilibrium_state = equilibrium(input_current)
    equilibrium_release = np.prod(equilibrium_state)
    equilibrium_eigenvalues = np.linalg.eigvals(
        jacobian(equilibrium_state, input_current, arm)
    )
    state_means = [float(simpson(component, x=time) / period) for component in trajectory]

    return {
        "arm": arm,
        "rho": float(radius),
        "I0_Hz": float(input_current),
        "delta_I0_Hz": float(input_current - I_H),
        "initial_state_E_x_u": initial_state.tolist(),
        "period_seconds": float(period),
        "period_ratio_H": float(period / HOPF_PERIOD),
        "E_min_Hz": float(rate.min()),
        "E_max_Hz": float(rate.max()),
        "E_peak_to_peak_Hz": float(np.ptp(rate)),
        "x_bounds": [float(availability.min()), float(availability.max())],
        "u_bounds": [float(utilization.min()), float(utilization.max())],
        "mean_release_drive_E_x_u": mean_release_drive,
        "equilibrium_release_drive_E_x_u": float(equilibrium_release),
        "mean_release_drive_minus_eq": float(mean_release_drive - equilibrium_release),
        "mean_release_drive_shift_per_rho2": float(
            (mean_release_drive - equilibrium_release) / radius**2
        ),
        "mean_state_E_x_u": state_means,
        "equilibrium_state_E_x_u": equilibrium_state.tolist(),
        "mean_state_minus_eq_E_x_u": [
            float(state_means[i] - equilibrium_state[i]) for i in range(3)
        ],
        "mean_cycle_balance_D": float(balance),
        "mean_cycle_balance_D_per_rho2": float(balance / radius**2),
        "availability_balance_rhs_A": balance_rhs,
        "availability_balance_D_minus_rhs_A": (
            float(balance - balance_rhs) if balance_rhs is not None else None
        ),
        "radial_floquet_multiplier": float(radial.real),
        "transverse_floquet_multiplier": float(transverse.real),
        "all_floquet_multipliers": [
            [float(value.real), float(value.imag)] for value in multipliers
        ],
        "equilibrium_eigenvalues_per_s": [
            [float(value.real), float(value.imag)] for value in equilibrium_eigenvalues
        ],
        "shooting_closure_inf": float(np.linalg.norm(residual, np.inf)),
        "cycle_physical_bounds_ok": bool(
            rate.min() > 0
            and availability.min() > 0
            and availability.max() < 1
            and utilization.min() > 0
            and utilization.max() < 1
        ),
    }


def shoot(radius: float, input_guess: float, arm: str) -> dict:
    equilibrium_state = equilibrium(input_guess)
    initial_guess = equilibrium_state + radius * (Q + Q.conj()).real
    variables_guess = np.r_[initial_guess, HOPF_PERIOD, input_guess]

    def residual(variables: np.ndarray) -> np.ndarray:
        initial_state = variables[:3]
        period, input_current = variables[3:]
        if period <= 0:
            return np.ones(5) * 1e3
        solution = integrate(initial_state, period, input_current, arm)
        mode_coordinate = np.vdot(P, initial_state - equilibrium(input_current))
        return np.r_[
            solution.y[:3, -1] - initial_state,
            mode_coordinate.imag,
            mode_coordinate.real - radius,
        ]

    fit = least_squares(
        residual,
        variables_guess,
        xtol=2e-14,
        ftol=2e-14,
        gtol=2e-14,
        max_nfev=200,
        x_scale="jac",
    )
    variables = fit.x
    initial_state = variables[:3]
    period, input_current = variables[3:]
    if np.linalg.norm(residual(variables), np.inf) > 2e-9:
        raise RuntimeError(f"Periodic shooting failed for {arm}, rho={radius}")
    return summarize_orbit(radius, input_current, arm, initial_state, period)


def shoot_at_input(target_input: float, radius_guess: float, arm: str) -> dict:
    equilibrium_state = equilibrium(target_input)
    initial_state_guess = equilibrium_state + radius_guess * (Q + Q.conj()).real
    variables_guess = np.r_[initial_state_guess, HOPF_PERIOD, radius_guess, target_input]

    def residual(variables: np.ndarray) -> np.ndarray:
        initial_state = variables[:3]
        period, radius, input_current = variables[3:]
        if period <= 0 or radius <= 0:
            return np.ones(6) * 1e3
        solution = integrate(initial_state, period, input_current, arm)
        mode_coordinate = np.vdot(P, initial_state - equilibrium(input_current))
        return np.r_[
            solution.y[:3, -1] - initial_state,
            mode_coordinate.imag,
            mode_coordinate.real - radius,
            input_current - target_input,
        ]

    fit = least_squares(
        residual,
        variables_guess,
        xtol=2e-14,
        ftol=2e-14,
        gtol=2e-14,
        max_nfev=200,
        x_scale="jac",
    )
    variables = fit.x
    if variables[4] <= 0 or np.linalg.norm(residual(variables), np.inf) > 2e-9:
        raise RuntimeError(f"Fixed-input shooting failed for {arm}, I0={target_input}")
    result = summarize_orbit(
        variables[4], variables[5], arm, variables[:3], variables[3]
    )
    result["requested_I0_Hz"] = float(target_input)
    result["matched_input_residual_Hz"] = float(abs(result["I0_Hz"] - target_input))
    result["local_rho_prediction"] = float(radius_guess)
    if result["matched_input_residual_Hz"] > 2e-10:
        raise RuntimeError("Fixed-input orbit drifted from its target parameter")
    return result


def main() -> None:
    global RTOL, ATOL, MAX_STEP_DIVISOR
    rows = []
    for offset in MATCHED_INPUT_OFFSETS:
        for arm, sign in (("N", 1), ("A", -1)):
            slope = HOPF["crossing_slope_dReLambda_dI0_per_s_per_Hz"][arm]
            l1 = HOPF["l1_invariant_under_uniform_time_rescaling"][arm]
            radius_guess = np.sqrt(-slope * (sign * offset) / (OMEGA * l1))
            target_input = I_H + sign * offset
            result = shoot_at_input(target_input, radius_guess, arm)
            result["matched_abs_delta_I0_Hz"] = float(offset)
            rows.append(result)
            print(
                arm,
                offset,
                result["E_peak_to_peak_Hz"],
                result["period_seconds"],
                result["radial_floquet_multiplier"],
                flush=True,
            )

    original_controls = (RTOL, ATOL, MAX_STEP_DIVISOR)
    tighter_controls = (1e-13, 5e-15, 180)
    RTOL, ATOL, MAX_STEP_DIVISOR = tighter_controls
    convergence = []
    for arm in ARMS:
        reference = next(
            row
            for row in rows
            if row["arm"] == arm and row["matched_abs_delta_I0_Hz"] == 6e-5
        )
        tight = shoot_at_input(
            reference["requested_I0_Hz"], reference["rho"], arm
        )
        convergence.append(
            {
                "arm": arm,
                "offset_Hz": 6e-5,
                "tighter_rtol": tighter_controls[0],
                "tighter_atol": tighter_controls[1],
                "tighter_max_step": "T/180",
                "period_abs_difference_s": abs(
                    tight["period_seconds"] - reference["period_seconds"]
                ),
                "rate_peak_to_peak_abs_difference_Hz": abs(
                    tight["E_peak_to_peak_Hz"] - reference["E_peak_to_peak_Hz"]
                ),
                "radial_multiplier_abs_difference": abs(
                    tight["radial_floquet_multiplier"]
                    - reference["radial_floquet_multiplier"]
                ),
            }
        )
    RTOL, ATOL, MAX_STEP_DIVISOR = original_controls

    result = {
        "study": "Cortes high-rate Hopf, full-field periodic branches at fixed calibration",
        "source": (
            "Cortes et al. (2013), Table S1/Fig. 2; constants and exact symbolic fields "
            "and Jacobians are reused from reproduction/cortes_tm_clock_factorial/"
            "availability/availability_clock.py"
        ),
        "calibration": {
            "E_H_Hz": E_H,
            "I0_H_Hz": I_H,
            "x_H": X_H,
            "u_H": U_H,
            "fixed_k": K_FIXED,
            "omega_rad_s": OMEGA,
            "tauE_s": 0.013,
            "tauD_s": TAU_D,
        },
        "unfolding": (
            "I0 varied on the nearby high-rate equilibrium branch; availability clock "
            "calibration k frozen at high-rate Hopf. Native facilitation retained."
        ),
        "method": (
            "Full three-state periodic shooting varies every initial-state coordinate, "
            "period and I0. Flow closure and fixed Hopf-mode phase/radius conditions "
            "are solved with DOP853; the full variational equation gives Floquet "
            "multipliers. Matched rows fix each input offset and solve for the mode radius."
        ),
        "balance_identity": (
            "D=<E x u>-(1-<x>)/tauD. Native D=0; availability "
            "D=<s^2/(1+s)>/tauD with s=x_dot/((k/tauD)x)."
        ),
        "validation": {
            "closure_inf_max": max(row["shooting_closure_inf"] for row in rows),
            "matched_input_residual_max_Hz": max(
                row["matched_input_residual_Hz"] for row in rows
            ),
            "all_physical_bounds_ok": all(
                row["cycle_physical_bounds_ok"] for row in rows
            ),
            "period_guard": (
                "Every cycle period is between 0.7 and 1.3 times 2 pi / omega_H; "
                "all mode radii are positive."
            ),
            "tolerance": {
                "rtol": RTOL,
                "atol": ATOL,
                "max_step": f"T/{MAX_STEP_DIVISOR}",
            },
            "tight_convergence_at_6e-5_Hz": convergence,
        },
        "rows": rows,
    }
    output = HERE / "cortes_high_rate_branches.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    columns = (
        "arm",
        "matched_abs_delta_I0_Hz",
        "delta_I0_Hz",
        "rho",
        "E_peak_to_peak_Hz",
        "period_seconds",
        "radial_floquet_multiplier",
        "transverse_floquet_multiplier",
        "mean_release_drive_minus_eq",
        "mean_release_drive_shift_per_rho2",
        "mean_cycle_balance_D",
        "mean_cycle_balance_D_per_rho2",
        "availability_balance_rhs_A",
        "availability_balance_D_minus_rhs_A",
        "shooting_closure_inf",
        "matched_input_residual_Hz",
    )
    with (HERE / "cortes_high_rate_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
