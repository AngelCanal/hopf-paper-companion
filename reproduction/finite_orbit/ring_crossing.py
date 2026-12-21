"""Reconstruct the Hopf point preceding the separate ring continuation.

This script uses the frozen draw and family functions. It does not import the
crossing value used by the periodic corrector, or overwrite its output.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import family

HERE = Path(__file__).resolve().parent


def physical_check(p):
    """Check that the node-specific biases centre the physical rate equations."""
    n, r0 = family.N, family.R0
    ones = np.ones(n)
    e0 = p["biasE"] + r0 * (p["W"] @ p["b0"] - p["G"] @ ones)
    i0 = p["biasI"] + r0 * (p["V"] @ p["b0"])
    centring = np.max(abs(np.r_[e0, i0] + .05))
    if centring > 1e-12:
        raise ArithmeticError("the affine inputs are not centred")
    # Check a nonzero state in physical units. The leaky states uE and uI
    # have outputs r=uE+.30 and i=uI+.30 on the chosen affine interval.
    R, I, z = np.random.default_rng(42).uniform(-.002, .002, (3, n))
    r, i, b = r0*(1+R), r0*(1+I), p["b0"]-z
    uE, uI = r-.30, i-.30
    if np.min(np.r_[uE, uI]) < -.2 or np.max(np.r_[uE, uI]) > .6:
        raise ArithmeticError("physical test outside the affine interval")
    driveE = p["biasE"] + p["W"] @ (r*b) - p["G"] @ i
    driveI = p["biasI"] + p["V"] @ (r*b)
    physical = np.r_[p["dE"]*(driveE-uE), p["dI"]*(driveI-uI)]
    deviation = family.rhs(np.r_[R,I,z], p, 1., "native")[:2*n]
    discrepancy = np.max(abs(physical - r0*deviation))
    if discrepancy > 1e-12:
        raise ArithmeticError("physical and deviation rates disagree")
    return float(centring), float(discrepancy)


def main():
    eye = np.eye(family.N)
    ring = (np.roll(eye, 1, axis=1)+np.roll(eye, -1, axis=1))/2
    if not np.array_equal(family.REALIZATION["P"], ring):
        raise ArithmeticError("expected the nearest-neighbour cycle")
    roots, modes = np.linalg.eig(family.jacobian(family.construct(0.), 1.))
    index = np.argmin(abs(roots - 1j*np.sqrt(8)))
    q, lam = modes[:, index], roots[index]
    records = []
    for eps in family.ES:
        p = family.construct(eps)
        bias_error, rate_error = physical_check(p)

        def real_part(mu):
            return family.eigpair(family.jacobian(p, mu), q, lam)[0].real

        mu = brentq(real_part, *family.MU_BOUNDS, xtol=2e-14)
        metric, q, lam = family.checkpoint_metrics(p, mu, q, lam)
        jn = family.complex_step_jac(p, mu, "native")
        jf = family.complex_step_jac(p, mu, "fixed")
        jac_error = max(np.max(abs(jn-jf)), np.max(abs(jn-family.jacobian(p,mu))))
        if (jac_error > 1e-10 or abs(lam.real) > 1e-10 or
                metric["critical_pair_nearest_other_eigenvalue_distance"] <= 1e-6 or
                metric["crossing_slope_dRe_lambda_dmu"] <= 0 or
                metric["max_noncritical_realpart"] >= 0):
            raise ArithmeticError(f"unresolved crossing at e={eps}")
        records.append(dict(e=float(eps), mu_H=mu, omega=lam.imag,
                            slope=metric["crossing_slope_dRe_lambda_dmu"],
                            other_mode_margin=-metric["max_noncritical_realpart"],
                            l1_N=metric["l1"]["l1_native"], l1_F=metric["l1"]["l1_fixed"],
                            bias_residual=bias_error, physical_rate_residual=rate_error,
                            jacobian_residual=float(jac_error)))

    end = records[-1]
    archive = json.loads((HERE/"archived_failed_and_seed.json").read_bytes())
    checks = {}
    for key, delta in (("fixed_delta_0.001_failed_case", .001), ("fixed_delta_0.00025_seed", .00025)):
        actual = archive[key]["mu"]
        if abs(actual - end["mu_H"]*(1-delta)) > 1e-10:
            raise ArithmeticError(f"off-branch input: {key}")
        checks[key] = {"fraction_below_crossing":delta, "archived_mu":actual}
    failed = archive["fixed_delta_0.001_failed_case"]
    if (failed["validation_status"] != "failed_shooting_collapsed_to_equilibrium" or
            np.max(abs(np.array(failed["initial_state_deviation_R_I_z"]))) > 1e-20):
        raise ArithmeticError("the archived fixed-input shot did not collapse to zero")
    report = {"nodes":family.N, "unperturbed_weights":"1/2 on each nearest neighbour of a cycle",
              "X":8, "checkpoints":records, "archive_checks":checks}
    (HERE/"ring_crossing.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                           encoding="utf-8")
    print("Ring crossing:", end)
    print("Relative offsets checked against archived inputs:", checks)


if __name__ == "__main__":
    main()
