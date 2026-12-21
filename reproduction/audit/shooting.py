"""Independent fixed-input shooting check for the two published circuits.

No input files. The state order is (rate, s or u, h), where h = 1/b.
The section is an upward rate crossing, not an extremum. We solve with an
analytic Jacobian and remove the equilibrium solution by dividing by the
initial displacement in h. Only the comparison code reads collocation data.
"""
import json
from math import exp, expm1, log, log1p, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
BRACKETS = {"chen": (.58, .60), "cortes": (7.28, 7.36)}
OFFSETS = {"chen": (1e-5, 4e-5, 1e-4, 2e-4, 4e-4, 6e-4), "cortes": (6e-5,)}


def equilibrium(model, rate):
    if model == "chen":
        h = 1 + 6.25 * rate
        c = 1.25 * rate / (h + 1.25 * rate)
        current = log(rate / (1 - rate)) + 5 - 40 * c
    else:
        c = (.3 * rate + .2) / (.3 * rate + 1 / 1.5)
        h = 1 + .2 * rate * c
        current = 1.5 * log(expm1(rate / 1.5)) - 3.07 * rate * c / h
    return np.array([rate, c, h]), current


def field(model, law, eq, k):
    """Return displacement dynamics, physical Jacobian and release shift.

    Subtract the equilibrium algebraically, including inside the sigmoid
    and softplus. This avoids subtracting two nearly equal rates at onset.
    """
    r0, c0, h0 = eq
    chen = model == "chen"
    tau = 25. if chen else .2
    q0 = (r0 if chen else r0 * c0) / h0
    gain0 = r0 if chen else -expm1(-r0 / 1.5)

    def evaluate(x):
        dr, dc, dh = x
        r, c, h = r0 + dr, c0 + dc, h0 + dh
        dR = dr if chen else c * dr + r0 * dc
        dq = (dR - q0 * dh) / h
        if chen:
            excess = expm1(40 * dc)
            activation = r0 * (1 - r0) * excess / (1 + r0 * excess)
            g = r0 + activation
            fr = activation - dr
            fc = -.2 * dc + .25 * ((1 - c) * dq - q0 * dc)
            jr = (-1., 40 * g * (1 - g), 0.)
            jc = ((1 - c) / (4 * h), -.2 - r / (4 * h), -r * (1 - c) / (4 * h*h))
            da = 6.25 * dR
            ar, ac = 6.25, 0.
        else:
            excess = expm1(3.07 * dq / 1.5)
            g = 3.07 * gain0 * (1 + excess) / (1 + gain0 * excess)
            fr = (1.5 * log1p(gain0 * excess) - dr) / .013
            fc = .3 * ((1 - c) * dr - r0 * dc) - dc / 1.5
            jr = ((g * c / h - 1) / .013, g * r / (.013 * h), -g * r * c / (.013 * h*h))
            jc = (.3 * (1 - c), -.3 * r - 1 / 1.5, 0.)
            da = .2 * dR
            ar, ac = .2 * c, .2 * r

        # h'=(a-h) times h/tau, k/tau, or k*h/(a*tau).
        a = h0 + da
        if law == "N":
            factor, by_a, by_h = h / tau, h / tau, (a - 2*h) / tau
        elif law == "F":
            factor, by_a, by_h = k / tau, k / tau, -k / tau
        elif law == "A":
            factor = k * h / (a * tau)
            by_a, by_h = factor * h / a, k * (a - 2*h) / (a * tau)
        else:
            raise ValueError(law)
        jh = (by_a * ar, by_a * ac, by_h)
        return np.array([fr, fc, factor * (da - dh)]), np.array([jr, jc, jh]), dq
    return evaluate


def anchor(model):
    """Locate the Hopf point from the native eigenvalue, without a cubic fit."""
    def mode(rate):
        eq, _ = equilibrium(model, rate)
        _, jac, _ = field(model, "N", eq, eq[2])(np.zeros(3))
        roots, vectors = np.linalg.eig(jac)
        idx = np.argmax(roots.imag)
        if roots[idx].imag <= 0:
            raise ArithmeticError("lost the complex pair")
        return roots[idx], vectors[:, idx]
    r = brentq(lambda v: mode(v)[0].real, *BRACKETS[model], xtol=2e-15)
    lam, v = mode(r)
    eq, current = equilibrium(model, r)
    return eq, current, 2*pi / lam.imag, v / v[0]


def integrate(fun, start, period):
    def augmented(t, y):
        f, jac, dq = fun(y[:3])
        return np.concatenate((f, (jac @ y[3:12].reshape(3, 3)).ravel(), [jac.trace(), dq]))

    def extremum(t, y):
        return fun(y[:3])[0][0]

    y0 = np.concatenate((start, np.eye(3).ravel(), [0., 0.]))
    sol = solve_ivp(augmented, (0., period), y0, method="DOP853", events=extremum,
                    rtol=1e-13, atol=1e-15, max_step=period / 120)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol


def shoot(model, law, distance, hopf, previous=None):
    eq_h, source, t0, mode = hopf
    offset = -distance if law == "A" else distance
    r = brentq(lambda v: equilibrium(model, v)[1] - (source + offset),
               *BRACKETS[model], xtol=2e-15)
    eq, _ = equilibrium(model, r)
    fun = field(model, law, eq, eq_h[2])

    # Initially take the imaginary part of the linear mode with real rate
    # component 1. Its rate displacement vanishes and its rate increases.
    scale = 5 * eq_h[0] * sqrt(distance)
    d = scale * mode[2].imag
    ratio = mode[1].imag / mode[2].imag
    period = t0
    if previous is not None:
        # A regular Hopf branch has displacement O(sqrt(distance)) and
        # a period correction O(distance). Extrapolate only our own shots.
        old_distance, old_d, old_ratio, old_period = previous
        size = sqrt(distance / old_distance)
        d = size * old_d
        ratio += size * (old_ratio - ratio)
        period += size**2 * (old_period - t0)
    for iteration in range(20):
        if not (.7 * t0 < period < 1.3 * t0 and 1e-6 < abs(d) < 2):
            raise ArithmeticError((model, law, offset, d, period))
        start = d * np.array([0., ratio, 1.])
        sol = integrate(fun, start, period)
        last = sol.y[:, -1]
        M = last[3:12].reshape(3, 3)
        residual = (last[:3] - start) / d
        if np.linalg.norm(residual, np.inf) < 1e-13:
            break
        # Derivatives of the scaled closure in log|d|, ratio, period.
        D = M - np.eye(3)
        mat = np.column_stack(((D @ start) / d - residual, D[:, 1], fun(last[:3])[0] / d))
        step = np.linalg.solve(mat, -residual)
        damping = 1 / max(1., abs(step[0]))
        d *= exp(damping * step[0])
        ratio += damping * step[1]
        period += damping * step[2]
    else:
        raise ArithmeticError(("shooting failed", model, law, offset, residual))

    physical = eq[:, None] + sol.y[:3]
    peaks = sol.y_events[0][:, 0]
    if (len(peaks) != 2 or not (peaks[0] > 0 > peaks[1]) or fun(start)[0][0] <= 0
            or np.min(physical) <= 0 or np.max(physical[1]) >= 1 or np.min(physical[2]) <= 1
            or (model == "chen" and np.max(physical[0]) >= 1)):
        raise ArithmeticError(("invalid orbit", model, law, offset))
    # One multiplier is exactly one. The other two have sum tr(M)-1 and
    # product exp(integral tr(J)). The larger is radial in these circuits.
    rem = M.trace() - 1
    det = exp(last[12])
    radial = (rem + sqrt(rem**2 - 4*det)) / 2
    transverse = det / radial
    velocity = fun(start)[0]
    phase_error = np.linalg.norm(M @ velocity - velocity) / np.linalg.norm(velocity)
    row = dict(model=model, arm=law, offset=offset, current=source + offset,
                initial_state=(eq + start).tolist(), newton_steps=iteration,
                period_seconds=period * (.01 if model == "chen" else 1.),
                rate_pp=peaks[0] - peaks[1], mean_release_shift=last[13] / period,
                radial=radial, transverse=transverse, phase_transport_error=phase_error,
                closure=max(abs(last[:3] - start)), scaled_closure=max(abs(residual)))
    return row, (distance, d, ratio, period)


def main():
    output = []
    for model, distances in OFFSETS.items():
        ref = anchor(model)
        for law in "NFA":
            prev = None
            for distance in distances:
                row, prev = shoot(model, law, distance, ref, prev)
                output.append(row)
                print(model, law, row["offset"], row["radial"], row["closure"], row["newton_steps"],
                      flush=True)
    (HERE / "shooting.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
