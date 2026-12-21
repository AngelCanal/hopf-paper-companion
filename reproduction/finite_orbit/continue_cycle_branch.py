"""Amplitude-constrained periodic-orbit continuation of the frozen 72-state model.

Run with Python + NumPy + SciPy: python continue_cycle_branch.py
The family and frozen realization are local files in this folder.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import family

OUT = Path(__file__).resolve().parent
N = family.N
D = 3 * N
ARM = "fixed"
EPSILON = 0.20
MUH = 0.8361242537138069
OMEGA_H = 3.00419458459507
TARGET_MU = MUH * (1 - 0.001)
RTOL = 8e-10
ATOL = 8e-12
MAX_STEPS_PER_PERIOD = 120
MAX_NEWTON = 9


def state_jacobian(x: np.ndarray, p: dict, mu: float) -> np.ndarray:
    R, _, z = x[:N], x[N:2*N], x[2*N:]
    a, dE, dI = p["a"], p["dE"], p["dI"]
    DR, DZ = 1 / a - z, -1 - R
    W, G, V = p["W"], p["G"], p["V"]
    J = np.zeros((D, D))
    r, i, zz = slice(0, N), slice(N, 2*N), slice(2*N, 3*N)
    J[r, r] = np.diag(-dE) + (dE[:, None] * W) * DR[None, :]
    J[r, i] = -dE[:, None] * G
    J[r, zz] = (dE[:, None] * W) * DZ[None, :]
    J[i, r] = (dI[:, None] * V) * DR[None, :]
    J[i, i] = np.diag(-dI)
    J[i, zz] = (dI[:, None] * V) * DZ[None, :]
    c = 1 - a * z
    fnz = family.rhs(x, p, mu, "native")[2*N:]
    row = (a - 1) / (mu * p["tau"])
    J[zz, r] = np.diag(c * row * DR)
    J[zz, zz] = np.diag(c * (-1/(mu*p["tau"]) + row*DZ) - a*fnz)
    return J


def rhs_mu(x: np.ndarray, p: dict, mu: float) -> np.ndarray:
    f = family.rhs(x, p, mu, ARM)
    out = np.zeros(D)
    out[2*N:] = -f[2*N:] / mu
    return out


def integrate_sensitivities(x0: np.ndarray, T: float, mu: float, p: dict):
    eye = np.eye(D)
    y0 = np.r_[x0, eye.ravel(), np.zeros(D)]
    def aug(t, y):
        x = y[:D]
        Phi = y[D:D+D*D].reshape(D, D)
        s_mu = y[D+D*D:]
        J = state_jacobian(x, p, mu)
        return np.r_[family.rhs(x, p, mu, ARM), (J @ Phi).ravel(),
                     J @ s_mu + rhs_mu(x, p, mu)]
    sol = solve_ivp(aug, (0, T), y0, method="DOP853", rtol=RTOL, atol=ATOL,
                    max_step=T/MAX_STEPS_PER_PERIOD)
    if not sol.success:
        raise RuntimeError(sol.message)
    yT = sol.y[:, -1]
    return (yT[:D], yT[D:D+D*D].reshape(D, D), yT[D+D*D:],
            sol.nfev, sol.y[:D])


def hopf_phase_row(p: dict):
    J = family.jacobian(p, MUH)
    vals, vecs = np.linalg.eig(J)
    k = int(np.argmin(np.abs(vals - 1j*OMEGA_H)))
    lam, q = vals[k], vecs[:, k]
    q /= np.linalg.norm(q)
    lvals, lvecs = np.linalg.eig(J.T.astype(complex))
    ell = lvecs[:, int(np.argmin(np.abs(lvals-lam)))]
    ell /= np.dot(ell, q)
    return J, lam, q, ell


def equations(u: np.ndarray, amplitude: float, ell: np.ndarray, p: dict,
              with_jacobian: bool = False):
    x0, T, mu = u[:D], float(u[D]), float(u[D+1])
    xT, Phi, smu, nfev, _ = integrate_sensitivities(x0, T, mu, p)
    fT = family.rhs(xT, p, mu, ARM)
    phase = float(np.imag(np.dot(ell, x0)))
    amp = float(np.real(np.dot(ell, x0)) - amplitude)
    F = np.r_[xT-x0, phase, amp]
    if not with_jacobian:
        return F, nfev
    M = np.zeros((D+2, D+2))
    M[:D, :D] = Phi - np.eye(D)
    M[:D, D] = fT
    M[:D, D+1] = smu
    M[D, :D] = np.imag(ell)
    M[D+1, :D] = np.real(ell)
    return F, M, nfev


def correct(u: np.ndarray, amp: float, ell: np.ndarray, p: dict):
    total_nfev = 0
    for it in range(MAX_NEWTON):
        F, M, nfev = equations(u, amp, ell, p, True)
        total_nfev += nfev
        if np.linalg.norm(F[:D], np.inf) < 2e-10 and abs(F[-2]) < 2e-10 and abs(F[-1]) < 2e-10:
            return u, {"iterations": it, "residual_inf": float(np.linalg.norm(F, np.inf)),
                       "nfev": total_nfev}
        try:
            step = np.linalg.solve(M, -F)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"singular bordered Newton matrix at amp={amp:g}") from exc
        # Damped Newton keeps trial periods and rates in a physically modest region.
        accepted = False
        scale = 1.0
        base = np.linalg.norm(F)
        for _ in range(7):
            trial = u + scale*step
            if not (1.0 < trial[D] < 4.0 and 0.7 < trial[D+1] < 1.0):
                scale *= 0.5
                continue
            Ft, nf = equations(trial, amp, ell, p)
            total_nfev += nf
            if np.linalg.norm(Ft) < base:
                u = trial
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            raise RuntimeError(f"Newton line search stalled at amp={amp:g}, |F|={base:g}")
    F, _ = equations(u, amp, ell, p)
    raise RuntimeError(f"Newton did not converge at amp={amp:g}, |F|={np.linalg.norm(F):g}")


def floquet_check(x0: np.ndarray, T: float, mu: float, p: dict):
    y0 = np.r_[x0, np.eye(D).ravel()]
    def aug(t, y):
        x = y[:D]
        P = y[D:].reshape(D, D)
        return np.r_[family.rhs(x, p, mu, ARM),
                     (state_jacobian(x, p, mu) @ P).ravel()]
    sol = solve_ivp(aug, (0,T), y0, method="DOP853", rtol=2e-10, atol=2e-12,
                    max_step=T/180)
    Phi = sol.y[D:,-1].reshape(D,D)
    vals = np.linalg.eigvals(Phi)
    ix = int(np.argmin(np.abs(vals-1)))
    near = vals[ix]
    others = np.delete(vals, ix)
    nearest = sorted(vals, key=lambda z: abs(z-1))[:4]
    return {"success": bool(sol.success), "nfev": int(sol.nfev),
            "neutral_multiplier_nearest_1": [float(near.real), float(near.imag)],
            "neutral_multiplier_abs_error": float(abs(near-1)),
            "four_multipliers_nearest_1": [[float(z.real),float(z.imag)] for z in nearest],
            "radial_multiplier_modulus": float(np.max(np.abs(others))),
            "largest_remaining_multiplier_modulus": float(np.partition(np.abs(others), -2)[-2])}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--step',type=float,default=0.015,
                        help='amplitude increment for predictor/corrector continuation')
    args=parser.parse_args()
    p = family.construct(EPSILON)
    J, lam, q, ell = hopf_phase_row(p)
    if abs(lam.real) > 1e-8 or abs(lam.imag-OMEGA_H)>1e-7:
        raise AssertionError((lam, OMEGA_H))
    old = json.loads((OUT / "archived_failed_and_seed.json").read_text())
    seed = old["fixed_delta_0.00025_seed"]
    x0 = np.asarray(seed["x0"], float)
    T = float(seed["period"])
    mu = float(seed["mu"])
    amp0 = float(np.real(np.dot(ell, x0)))
    # Confirm the copied point is already a periodic orbit and meets the phase gauge.
    F0, _ = equations(np.r_[x0,T,mu], amp0, ell, p)
    if np.linalg.norm(F0, np.inf) > 2e-7:
        raise AssertionError(f"archived seed closure/phase failed: {np.linalg.norm(F0,np.inf)}")
    points = [{"amplitude": amp0, "mu": mu, "period": T, "x0":x0.tolist(),
               "closure_inf": float(np.linalg.norm(F0[:D],np.inf)),
               "phase_abs": abs(float(F0[-2])), "corrector": "archived converged fixed-delta=.00025 orbit"}]
    u_prev = np.r_[x0,T,mu]
    u_prevprev = None
    amp_prev = amp0
    step = args.step
    hopf_recrossings = []
    target_hit = False
    for k in range(1, 36):
        amp = amp0 + k*step
        if u_prevprev is None:
            pred = u_prev.copy()
            pred[D+1] += (TARGET_MU-mu)*step / 0.10
        else:
            dA = amp_prev - points[-2]["amplitude"]
            slope = (u_prev-u_prevprev)/dA
            pred = u_prev + slope*(amp-amp_prev)
        try:
            u, info = correct(pred, amp, ell, p)
        except Exception as exc:
            points.append({"amplitude": amp, "status": "corrector_failed", "message": str(exc)})
            break
        x0,T,mu = u[:D],float(u[D]),float(u[D+1])
        F,_ = equations(u,amp,ell,p)
        point = {"amplitude": amp, "mu": mu, "period": T, "x0":x0.tolist(),
                 "closure_inf": float(np.linalg.norm(F[:D],np.inf)),
                 "phase_abs": abs(float(F[-2])), "amplitude_abs_error": abs(float(F[-1])),
                 "corrector": info}
        points.append(point)
        if (points[-2].get("mu")-MUH)*(mu-MUH) <= 0 and len(points)>2:
            hopf_recrossings.append({"between_amplitudes": [points[-2]["amplitude"],amp],
                          "mu_values": [points[-2]["mu"],mu],
                          "crosses_hopf_mu": True})
        if abs(mu-TARGET_MU) <= 2e-6:
            target_hit = True
            target_u = u.copy()
            target_amp = amp
            break
        u_prevprev, u_prev, amp_prev = u_prev, u, amp
        if amp > 0.85:
            break
    result = {"status":"completed", "arm":ARM,"epsilon":EPSILON,
              "muH":MUH,"target_mu_at_delta_0.001":TARGET_MU,
              "seed_source":"archived fixed delta=.00025 converged orbit; initial state retained in local JSON",
              "phase_condition":"Im(ell^T x0)=0; amplitude=Re(ell^T x0)",
              "integration":{"rtol":RTOL,"atol":ATOL,"max_steps_per_period":MAX_STEPS_PER_PERIOD},
              "points":points,"hopf_mu_recrossings":hopf_recrossings,"target_reached":target_hit}
    if target_hit:
        x0,T,mu = target_u[:D],float(target_u[D]),float(target_u[D+1])
        xT,_,_,_,ys = integrate_sensitivities(x0,T,mu,p)
        f0=family.rhs(x0,p,mu,ARM)
        metrics={"endpoint_closure_inf":float(np.linalg.norm(xT-x0,np.inf)),
                 "flow_norm":float(np.linalg.norm(f0)),
                 "min_resource_b":float(np.min(p["b0"][:,None]-ys[2*N:])),
                 "max_abs_rate_deviation_RI":float(np.max(np.abs(ys[:2*N]))),
                 "floquet":floquet_check(x0,T,mu,p)}
        result["target_point"]={"amplitude":target_amp,"mu":mu,"period":T,
                                "delta_relative_to_muH":1-mu/MUH,"metrics":metrics,
                                "initial_state_deviation_R_I_z":x0.tolist()}
    # Refine the observed turning point by solving d mu / d amplitude = 0.
    valid = [pt for pt in points if "x0" in pt and "mu" in pt]
    imin = int(np.argmin([pt["mu"] for pt in valid]))
    if 0 < imin < len(valid)-1:
        left, mid, right = valid[imin-1], valid[imin], valid[imin+1]
        def state_at(pt):
            return np.r_[np.asarray(pt["x0"]), pt["period"], pt["mu"]]
        def refined_slope(A):
            frac=(A-left["amplitude"])/(right["amplitude"]-left["amplitude"])
            guess=(1-frac)*state_at(left)+frac*state_at(right)
            u, info=correct(guess,A,ell,p)
            F,M,nf=equations(u,A,ell,p,True)
            rhsA=np.zeros(D+2); rhsA[-1]=1
            tangent=np.linalg.solve(M,rhsA)
            return float(tangent[D+1]),u,info,float(np.linalg.norm(F,np.inf)),nf
        lo,hi=left["amplitude"],right["amplitude"]
        slo=refined_slope(lo)[0]; shi=refined_slope(hi)[0]
        if slo*shi < 0:
            for _ in range(12):
                sm=(lo+hi)/2
                s_mid=refined_slope(sm)[0]
                if slo*s_mid <= 0: hi,shi=sm,s_mid
                else: lo,slo=sm,s_mid
            Astar=(lo+hi)/2
            slope,u,info,resid,nf=refined_slope(Astar)
            xf,Tf,muf=u[:D],float(u[D]),float(u[D+1])
            xT,_,_,_,ys=integrate_sensitivities(xf,Tf,muf,p)
            orbit=solve_ivp(lambda t,x: family.rhs(x,p,muf,ARM),(0,Tf),xf,
                method="DOP853",rtol=2e-11,atol=2e-13,dense_output=True,
                max_step=Tf/240)
            grid=orbit.sol(np.linspace(0,Tf,1001))
            grid_fine=orbit.sol(np.linspace(0,Tf,2001))
            Rg,Ig,Zg=grid[:N],grid[N:2*N],grid[2*N:]
            Rf,If,Zf=grid_fine[:N],grid_fine[N:2*N],grid_fine[2*N:]
            effE=-0.05+0.25*Rg; effI=-0.05+0.25*Ig
            branch_margin=min(float(np.min(effE+0.2)),float(np.min(0.6-effE)),
                              float(np.min(effI+0.2)),float(np.min(0.6-effI)))
            fine_margin=min(float(np.min(-0.05+0.25*Rf+0.2)),
                            float(np.min(0.6-(-0.05+0.25*Rf))),
                            float(np.min(-0.05+0.25*If+0.2)),
                            float(np.min(0.6-(-0.05+0.25*If))) )
            foldmetrics={"closure_inf":float(np.linalg.norm(xT-xf,np.inf)),
                         "min_resource_b_dense_1001_samples":float(np.min(p["b0"][:,None]-Zg)),
                         "E_rate_deviation_minmax": [float(np.min(Rg)),float(np.max(Rg))],
                         "I_rate_deviation_minmax": [float(np.min(Ig)),float(np.max(Ig))],
                         "effective_input_minmax_E": [float(np.min(effE)),float(np.max(effE))],
                         "effective_input_minmax_I": [float(np.min(effI)),float(np.max(effI))],
                         "minimum_affine_domain_margin_dense_1001_samples":branch_margin,
                         "minimum_affine_domain_margin_dense_2001_samples":fine_margin,
                         "margin_change_1001_to_2001":fine_margin-branch_margin,
                         "floquet":floquet_check(xf,Tf,muf,p)}
            result["cycle_fold"]={"status":"refined_connected_branch_turning_point",
                "amplitude_coordinate":"Re(ell^T x0)","amplitude":Astar,"mu":muf,
                "period":Tf,"delta_from_muH":1-muf/MUH,
                "dmu_damplitude":slope,"bracket_width":hi-lo,
                "corrector":info,"bordered_residual_inf":resid,
                "metrics":foldmetrics,"initial_state_deviation_R_I_z":xf.tolist()}
        else:
            result["cycle_fold"]={"status":"turning point not bracketed by refinement interval",
                                   "neighbor_slopes":[slo,shi]}
    # Sample full branch trajectories to find where the affine source-law
    # validity interval is first left. These are dense orbit samples, not a
    # certificate between sample times.
    domain=[]
    for pt in valid:
        xx=np.asarray(pt["x0"]); pp=float(pt["period"]); mm=float(pt["mu"])
        sol=solve_ivp(lambda t,x:family.rhs(x,p,mm,ARM),(0,pp),xx,
                      method='DOP853',rtol=2e-9,atol=2e-11,dense_output=True,
                      max_step=pp/100)
        yy=sol.sol(np.linspace(0,pp,501))
        er=-0.05+0.25*yy[:N]; ir=-0.05+0.25*yy[N:2*N]
        b=p['b0'][:,None]-yy[2*N:]
        margin=min(float(np.min(er+0.2)),float(np.min(0.6-er)),
                   float(np.min(ir+0.2)),float(np.min(0.6-ir)))
        domain.append({"amplitude":pt["amplitude"],"mu":mm,
                       "minimum_affine_margin_dense_501":margin,
                       "min_resource_b_dense_501":float(np.min(b))})
    first_invalid=next((q for q in domain if q["minimum_affine_margin_dense_501"]<=0),None)
    result["domain_audit"]={"scope":"501-point dense samples on each corrected periodic orbit; polynomial vector field beyond affine interval is mathematical continuation only",
                            "first_outside_affine_source_domain":first_invalid,
                            "largest_amplitude_sampled_inside_affine_domain":max((q["amplitude"] for q in domain if q["minimum_affine_margin_dense_501"]>0),default=None),
                            "smallest_resource_b_over_all_sampled_orbits":min(q["min_resource_b_dense_501"] for q in domain),
                            "points":domain}
    result["continuation_step_amplitude"]=step
    (OUT/"continuation_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"point_count":len(points),
                      "target_reached":target_hit,"last_point":points[-1],
                      "target_point":result.get("target_point")},indent=2))


if __name__ == "__main__":
    main()
