"""Recheck published-circuit Hopf terms and the Chen--Miller return map.

Run from the extracted paper directory with Python, NumPy, SciPy and SymPy,
or pass the paper directory as the optional argument. The script reads the
paper's symbolic derivatives and contracts them independently. The return
check tests a positive-orientation full return and a ten-ULP initial-section
regression. It writes no files and does not modify the source calculations.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq


def load_source(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chen_fields(source):
    r, _ = source.on_root(40.0)
    k = 1 + source.a * r
    s = source.b * r / (1 + (source.a + source.b) * r)
    point = np.array([r, s, 1 / k])
    current = np.log(r / (1 - r)) - 40 * s + source.theta
    subs = {source.r: r, source.s: s, source.d: 1 / k, source.I: current,
            source.w_sym: 40.0, source.mu: 1.0, source.k_sym: k}
    aliases = {"N": "native", "F": "reciprocal", "A": "availability"}
    jets = {key: tuple(source.tensor_value(t, subs) for t in source.jets[name])
            for key, name in aliases.items()}

    def rhs_at_mu_1002(arm):
        def rhs(time, state):
            rate, synapse, resource = state
            activation = 1 / (1 + np.exp(-(40 * synapse - source.theta + current)))
            if arm == "N":
                resource_dot = source.beta / 1.002 * (1 - (1 + source.a * rate) * resource)
            elif arm == "F":
                resource_dot = source.beta / 1.002 * k * resource * (1 - (1 + source.a * rate) * resource)
            else:
                resource_dot = source.beta / 1.002 * k * (1 / (1 + source.a * rate) - resource)
            return [
                -rate + activation,
                source.alpha * (-synapse + source.b * rate * resource * (1 - synapse)),
                resource_dot,
            ]
        return rhs

    return jets, point, rhs_at_mu_1002


def cortes_fields(source):
    r = brentq(source.hopf_invariant, 7.28, 7.36, xtol=5e-15, rtol=1e-14)
    point, current = source.state(r)
    k = 1 + 0.2 * r * point[2]
    jets = {arm: tuple(np.asarray(fn(*point, current, point[1], point[2], k), float)
                       for fn in functions[1:])
            for arm, functions in source.JET.items()}
    return jets, point


def modes(jacobian):
    eigenvalues, vectors = eig(jacobian)
    index = np.argmax(eigenvalues.imag)
    eigenvalue = eigenvalues[index]
    q = vectors[:, index]
    q = q * np.exp(-1j * np.angle(q[np.argmax(abs(q))])) / np.linalg.norm(q)
    left_values, left_vectors = eig(jacobian.T)
    left = left_vectors[:, np.argmin(abs(left_values - eigenvalue))]
    return eigenvalue.imag, q, left / (left @ q)


def lyapunov_terms(jacobian, hessian, third, omega, q, left):
    def quadratic(u, v):
        return np.einsum("ijk,j,k->i", hessian, u, v)

    mean = np.linalg.solve(jacobian, quadratic(q, q.conj()))
    harmonic = np.linalg.solve(2j * omega * np.eye(len(q)) - jacobian, quadratic(q, q))
    direct = np.einsum("ijkl,j,k,l->i", third, q, q, q.conj())
    vectors = [direct, -2 * quadratic(q, mean), quadratic(q.conj(), harmonic)]
    return np.array([(left @ vec).real / (2 * omega) for vec in vectors])


def compare(name, jets, expected):
    jacobian = jets["N"][0]
    mode = modes(jacobian)
    terms = {}
    print(f"\n{name}: direct cubic, mean response, second harmonic, total")
    for arm, (matrix, hessian, third) in jets.items():
        np.testing.assert_allclose(matrix, jacobian, atol=1e-13, rtol=1e-13)
        parts = lyapunov_terms(jacobian, hessian, third, *mode)
        terms[arm] = parts
        print(arm, *[f"{x:+.9g}" for x in (*parts, sum(parts))])
        np.testing.assert_allclose(sum(parts), expected[arm], rtol=5e-7, atol=1e-11)
    difference = terms["A"] - terms["N"]
    print("A minus N", *[f"{x:+.9g}" for x in (*difference, sum(difference))])
    q, left = mode[1], mode[2]
    mean_native = np.linalg.solve(jacobian, np.einsum("ijk,j,k->i", jets["N"][1], q, q.conj()))
    mean_availability = np.linalg.solve(jacobian, np.einsum("ijk,j,k->i", jets["A"][1], q, q.conj()))
    print("mean-response vectors (native, availability, difference)",
          np.real_if_close(mean_native), np.real_if_close(mean_availability),
          np.real_if_close(mean_availability - mean_native))

    for start in ("N", "F"):
        _, h0, c0 = jets[start]
        _, h1, c1 = jets["A"]
        end0, end1 = sum(terms[start]), sum(terms["A"])
        mid = sum(lyapunov_terms(jacobian, (h0 + h1) / 2, (c0 + c1) / 2, *mode))
        quadratic = 2 * (end0 + end1 - 2 * mid)
        linear = end1 - end0 - quadratic
        roots = np.polynomial.polynomial.polyroots([end0, linear, quadratic])
        interior = [x.real for x in roots if abs(x.imag) < 1e-10 and 0 < x.real < 1]
        print(f"Clock interpolation {start} to A: interior zero at {interior[0]:.8f}")
    return mode


def release_predictions(name, jets, point, mode, kappa, tau_rec, availability_index,
                        release_gradient, release_hessian, expected, expected_excess):
    """Predict same-input mean release shifts in physical availability coordinates."""
    jacobian = jets["N"][0]
    omega, q = mode[0], mode[1]
    results = {}
    excess = 2 * tau_rec**2 * omega**2 * abs(q[availability_index])**2 / kappa
    print(f"\n{name}: same-input mean release shift per |z|^2")
    print(f"A excess-balance prediction D_A={excess:+.9g}")
    np.testing.assert_allclose(excess, expected_excess, rtol=0, atol=5e-5)
    for arm, balance_excess in (("N", 0.0), ("A", excess)):
        _, hessian, _ = jets[arm]
        quadratic = np.einsum("ijk,j,k->i", hessian, q, q.conj())
        h11 = -np.linalg.solve(jacobian, quadratic)
        # Exact cycle identity: mean release shift = -mean availability
        # displacement/kappa plus the clock-specific release-balance residual.
        by_balance = float(np.real(-h11[availability_index] / kappa + balance_excess))
        # Independent Taylor expansion of P=R*x in the same fixed coordinates.
        by_flux = float(np.real(release_gradient @ h11
                                + np.einsum("i,ij,j->", q, release_hessian, q.conj())))
        np.testing.assert_allclose(by_flux, by_balance, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(by_balance, expected[arm], rtol=0, atol=5e-7)
        results[arm] = (by_balance, by_flux, h11)
        print(f"{arm}: h11_x={h11[availability_index]:+.9g}, "
              f"balance={by_balance:+.9g}, grad(P)h11+D2P={by_flux:+.9g}")
    return results


def check_return_event(point, rhs_factory, mode):
    omega, q, left = mode
    period = 2 * np.pi / omega

    def section(time, state):
        return np.imag(left @ (state - point))

    section.direction = 1
    section.terminal = True
    settings = dict(method="DOP853", rtol=2e-12, atol=2e-14, max_step=period / 60)

    def positive_return(state, radius):
        first = solve_ivp(rhs, (0, 0.5 * period), state, **settings)
        if not first.success:
            raise RuntimeError("Half-period integration failed before guarded event search")
        guarded = solve_ivp(rhs, (0.5 * period, 1.2 * period), first.y[:, -1],
                            events=section, dense_output=True, **settings)
        if not (first.success and guarded.success and len(guarded.t_events[0]) == 1):
            raise RuntimeError("Expected exactly one guarded positive section return")
        time = float(guarded.t_events[0][0])
        if not (0.5 * period < time < 1.2 * period and abs(time/period-1)<0.05):
            raise RuntimeError(f"Not a full return: t/T={time / period:.6g}")
        returned = guarded.y_events[0][0]
        modal = left @ (returned - point)
        radial_change = abs(modal) - radius
        if modal.real <= 0 or abs(modal.imag) > 1e-8:
            raise RuntimeError("Accepted crossing is not on the positive branch of the section")
        rate, synapse, resource = returned
        if not (0 < rate < 1 and 0 < synapse < 1 and 0 < resource < 1):
            raise RuntimeError("Return left the positive physical state branch")
        print(f"rho={radius:.3f}, return/T={time/period:.9f}, "
              f"oriented radial change={radial_change:+.9g}, "
              f"return state=({rate:.6g},{synapse:.6g},{resource:.6g})")
        return radial_change, time, abs(modal)

    for arm, expected in (("N", (1, 1)), ("F", (1, 1)), ("A", (1, -1))):
      rhs = rhs_factory(arm)
      for radius, direction_expected in zip((0.01, 0.04), expected):
        initial = point + 2 * radius * q.real
        radial_change, base_time, base_radius = positive_return(initial, radius)
        if np.sign(radial_change) != direction_expected:
            raise RuntimeError(f"{arm} return direction disagrees with local coefficient at rho={radius}")

        # Regression: perturb the section point by ten representable steps in
        # both directions. Record unguarded event times, but require the same
        # guarded full return independently of how those events are classified.
        on_section = point + 2 * radius * q.real
        index = int(np.argmax(np.abs(left.imag) * np.spacing(on_section)))
        for direction in (-np.inf, np.inf):
            perturbed = on_section.copy()
            for _ in range(10):
                perturbed[index] = np.nextafter(perturbed[index], direction)
            unguarded = solve_ivp(rhs, (0, 1.2 * period), perturbed,
                                  events=section, **settings)
            if not unguarded.success or len(unguarded.t_events[0]) != 1:
                raise RuntimeError("Ten-ULP regression integration failed")
            t_unguarded = float(unguarded.t_events[0][0])
            guarded = solve_ivp(rhs, (0, 0.5 * period), perturbed, **settings)
            returned = solve_ivp(rhs, (0.5 * period, 1.2 * period), guarded.y[:, -1],
                                 events=section, **settings)
            if not (guarded.success and returned.success and len(returned.t_events[0]) == 1):
                raise RuntimeError("Ten-ULP guarded full-return regression failed")
            t_full = float(returned.t_events[0][0])
            modal_full = left @ (returned.y_events[0][0] - point)
            if not (0.5 * period < t_full < 1.2 * period and abs(t_full/period-1)<0.05):
                raise RuntimeError("Ten-ULP regression accepted a non-return event")
            if modal_full.real <= 0 or abs(modal_full.imag)>1e-8:
                raise RuntimeError("Ten-ULP guarded event left the positive section branch")
            if abs(t_full-base_time)>1e-8 or abs(abs(modal_full)-base_radius)>1e-10:
                raise RuntimeError("Ten-ULP guarded returns disagree with the phase-zero primary return")
            print(f"10-ULP {arm} rho={radius:.3f} {direction:+}: initial g={section(0,perturbed):+.3g}, "
                  f"unguarded t/T={t_unguarded/period:.3g}, guarded return/T={t_full/period:.9f}")


def fixed_calibration_sensitivity(source, w=40.0):
    """Perturb target rate, freeze the resulting k, and relocate each Hopf."""
    r_cal, _ = source.on_root(w)
    s_cal = source.b * r_cal / (1 + (source.a + source.b) * r_cal)
    d_cal = 1 / (1 + source.a * r_cal)
    k_nominal = 1 + source.a * r_cal
    arms = {"N": "native", "F": "reciprocal", "A": "availability"}

    def tensors_at(rate, k_fixed, arm):
        synapse = source.b * rate / (1 + (source.a + source.b) * rate)
        resource = 1 / (1 + source.a * rate)
        current = np.log(rate / (1 - rate)) - w * synapse + source.theta
        substitutions = {source.r: rate, source.s: synapse, source.d: resource,
                         source.I: current, source.w_sym: w, source.mu: 1.0,
                         source.k_sym: k_fixed}
        return tuple(source.tensor_value(tensor, substitutions)
                     for tensor in source.jets[arms[arm]])

    def jacobian_at(rate, k_fixed, arm):
        synapse = source.b * rate / (1 + (source.a + source.b) * rate)
        resource = 1 / (1 + source.a * rate)
        current = np.log(rate / (1 - rate)) - w * synapse + source.theta
        substitutions = {source.r: rate, source.s: synapse, source.d: resource,
                         source.I: current, source.w_sym: w, source.mu: 1.0,
                         source.k_sym: k_fixed}
        return source.tensor_value(source.jets[arms[arm]][0], substitutions)

    def coefficient(triple):
        matrix, hessian, third = triple
        omega, q, left = modes(matrix)
        parts = lyapunov_terms(matrix, hessian, third, omega, q, left)
        return float(np.sum(parts)), omega, matrix

    rows = []
    for perturbation in (-0.05, 0.0, 0.05):
        target_rate = r_cal * (1 + perturbation)
        k_fixed = 1 + source.a * target_rate
        for arm in ("N", "F", "A"):
            if arm == "N":
                root = r_cal
            else:
                def real_part(rate):
                    matrix = jacobian_at(rate, k_fixed, arm)
                    eigvals = np.linalg.eigvals(matrix)
                    pair = eigvals[np.argmax(eigvals.imag)]
                    return float(pair.real)
                lo, hi = max(1e-5, r_cal - 0.08), min(1 - 1e-5, r_cal + 0.08)
                if real_part(lo) * real_part(hi) >= 0:
                    raise RuntimeError(f"No nearby fixed-k Hopf bracket for {arm}, {perturbation=}")
                root = brentq(real_part, lo, hi, xtol=2e-14, rtol=1e-14)
            jets = tensors_at(root, k_fixed, arm)
            l1, omega, jacobian = coefficient(jets)
            nominal_jacobian = tensors_at(root, k_nominal, "N")[0]
            mismatch = float(np.max(np.abs(jacobian - nominal_jacobian)))
            rows.append((perturbation, target_rate, k_fixed, arm, root, omega, l1, mismatch))
    print("\nFixed-calibration sensitivity (w=40; each k frozen after +/-5% target-rate perturbation)")
    print("rel_rate  target_rate  k_fixed  arm  relocated_rH  omega  l1  J_mismatch_vs_nominal_k")
    for row in rows:
        print(f"{row[0]:+6.1%} {row[1]:.9f} {row[2]:.9f} {row[3]} {row[4]:.9f} "
              f"{row[5]:.9f} {row[6]:+.9g} {row[7]:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_dir", nargs="?", type=Path, default=Path.cwd(),
                        help="Directory holding the extracted reproduction folder. Defaults to cwd.")
    paper = parser.parse_args().paper_dir
    if not (paper / "reproduction").is_dir():
        paper = paper / "hopf_clock_paper"
    reproduction = paper / "reproduction"
    if not reproduction.is_dir():
        parser.error("Pass the extracted journal paper directory containing reproduction.")
    chen = load_source(reproduction / "open_loop/chen_miller_hopf/availability_and_sensitivity.py")
    cortes = load_source(reproduction / "cortes_tm_clock_factorial/availability/availability_clock.py")
    jets, point, rhs_factory = chen_fields(chen)
    mode = compare("Chen-Miller", jets, {"N": 1.20406925, "F": 0.212931592, "A": -1.86468360})
    check_return_event(point, rhs_factory, mode)
    chen_release_gradient = np.array([point[2], 0.0, point[0]])
    chen_release_hessian = np.zeros((3, 3))
    chen_release_hessian[0, 2] = chen_release_hessian[2, 0] = 1.0
    release_predictions("Chen-Miller", jets, point, mode,
                        kappa=chen.a, tau_rec=1 / chen.beta, availability_index=2,
                        release_gradient=chen_release_gradient,
                        release_hessian=chen_release_hessian,
                        expected={"N": -0.19999868, "A": 0.04067006},
                        expected_excess=0.18069)
    fixed_calibration_sensitivity(chen)
    cortes_jets, cortes_point = cortes_fields(cortes)
    cortes_mode = compare("Cortes", cortes_jets,
                          {"N": 0.001345538713, "F": 0.000840892861, "A": -0.001736906306})
    e, x, u = cortes_point
    cortes_release_gradient = np.array([u * x, u * e, e * x])
    cortes_release_hessian = np.zeros((3, 3))
    cortes_release_hessian[0, 1] = cortes_release_hessian[1, 0] = u
    cortes_release_hessian[0, 2] = cortes_release_hessian[2, 0] = x
    cortes_release_hessian[1, 2] = cortes_release_hessian[2, 1] = e
    release_predictions("Cortes", cortes_jets, cortes_point, cortes_mode,
                        kappa=float(cortes.tauD), tau_rec=float(cortes.tauD), availability_index=1,
                        release_gradient=cortes_release_gradient,
                        release_hessian=cortes_release_hessian,
                        expected={"N": -0.01293759, "A": 0.04518570},
                        expected_excess=0.04296)


if __name__ == "__main__":
    main()
