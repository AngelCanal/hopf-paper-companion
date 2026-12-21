"""Independent three-arm Hopf audit and bounded w sensitivity.

Run from any directory with Python, NumPy, SymPy, and SciPy installed:
    python availability_and_sensitivity.py

This calculation starts from the published Chen--Miller ON-branch Hopf
condition and differentiates each full vector field.  It writes its result
beside this script; it does not depend on reproduce_hopf.py or its output.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

OUT = Path(__file__).with_name("availability_and_sensitivity.json")
a, b, theta = 6.25, 1.25, 5.0
alpha, beta = 0.2, 0.04


def w_hopf(r: float) -> float:
    P = ((1 + (a+b)*r) * (1 + beta*(1+a*r))
         * (1 + alpha + r*(a + alpha*(a+b)))
         * (alpha + alpha*(a+b)*r + beta*(1+a*r)**2))
    Q = (alpha*b*r*(1-r)*(1+a*r)
         * (1 + alpha + r*(a*a*beta*r + a*(1+beta) + alpha*(a+b))))
    return P/Q


def on_root(w: float) -> tuple[float, list[float]]:
    grid = np.linspace(1e-6, 1-1e-6, 20001)
    roots = []
    vals = [w_hopf(float(r))-w for r in grid]
    for lo, hi, flo, fhi in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if flo*fhi < 0:
            roots.append(brentq(lambda x: w_hopf(x)-w, lo, hi, xtol=2e-14))
    if len(roots) != 2:
        raise RuntimeError(f"Expected two source H2 roots at w={w}, found {roots}")
    return float(roots[-1]), [float(x) for x in roots]


r, s, d, mu, I, w_sym = sp.symbols("r s d mu I w", real=True)
sig = lambda z: 1/(1+sp.exp(-z))
common_rate = -r + sig(w_sym*s-theta+I)
common_syn = alpha*(-s+b*r*d*(1-s))
f_expr = {
    "native": sp.Matrix([common_rate, common_syn, beta/mu*(1-d-a*r*d)]),
}
# Define clock laws with the equilibrium-specific scale k substituted only
# after derivatives, so all arms use one symbolic field per functional form.
k_sym = sp.symbols("k", real=True)
f_expr["reciprocal"] = sp.Matrix([common_rate, common_syn,
    beta/mu*k_sym*d*(1-(1+a*r)*d)])
f_expr["availability"] = sp.Matrix([common_rate, common_syn,
    beta/mu*k_sym*(1/(1+a*r)-d)])
vars_ = (r, s, d)
jets = {}
for name, f in f_expr.items():
    J = f.jacobian(vars_)
    H = sp.Array([[[sp.diff(f[i], vars_[j], vars_[q]) for q in range(3)] for j in range(3)] for i in range(3)])
    T = sp.Array([[[[sp.diff(f[i], vars_[j], vars_[q], vars_[t]) for t in range(3)] for q in range(3)] for j in range(3)] for i in range(3)])
    jets[name] = (J, H, T)


def tensor_value(expr, subs):
    return np.asarray(sp.lambdify((), expr.subs(subs), "numpy")(), dtype=float)


def Bact(T, x, y): return np.einsum("ijk,j,k->i", T, x, y)
def Cact(T, x, y, z): return np.einsum("ijkl,j,k,l->i", T, x, y, z)


def analyze_weight(w: float) -> dict:
    rH, roots = on_root(w)
    sH = b*rH/(1+(a+b)*rH)
    dH = 1/(1+a*rH)
    k = 1+a*rH
    IH = float(np.log(rH/(1-rH))-w*sH+theta)
    point = {r:rH, s:sH, d:dH, I:IH, w_sym:w, mu:1.0, k_sym:k}
    js = {name:tensor_value(jets[name][0], point) for name in jets}
    hess = {name:tensor_value(jets[name][1], point) for name in jets}
    third = {name:tensor_value(jets[name][2], point) for name in jets}
    vals, vecs = eig(js["native"])
    idx = int(np.argmax(vals.imag))
    lam, q = vals[idx], vecs[:, idx]
    if lam.imag <= 0 or abs(lam.real) > 1e-8:
        raise RuntimeError(f"Invalid ON Hopf eigensystem at w={w}: {lam}")
    omega = float(lam.imag)
    q *= np.exp(-1j*np.angle(q[np.argmax(np.abs(q))]))
    q /= np.linalg.norm(q)
    pvals, pvecs = eig(js["native"].T)
    p = pvecs[:, int(np.argmin(np.abs(pvals+1j*omega)))]
    p *= np.conj(1/np.vdot(p, q))

    coefs = {}
    for name in jets:
        A, B, C = js[name], hess[name], third[name]
        g = np.vdot(p,
            Cact(C,q,q,np.conj(q))
            - 2*Bact(B,q,np.linalg.solve(A,Bact(B,q,np.conj(q))))
            + Bact(B,np.conj(q),np.linalg.solve(2j*omega*np.eye(3)-A,Bact(B,q,q))))
        coefs[name] = {"l1":float(g.real/(2*omega)),
                       "Re_G":float(g.real),
                       "omega_l1":float(g.real/2)}

    # Analytic eigenvalue sensitivity and independently centered eigenvalue FD
    jm = js["native"].copy()
    jm_dot = np.zeros_like(jm)
    jm_dot[2, :] = -jm[2, :]
    slope = float(np.vdot(p, jm_dot@q).real)
    def dominant(mu_value):
        matrix = js["native"].copy()
        matrix[2,:] /= mu_value
        ev = np.linalg.eigvals(matrix)
        return ev[np.argmax(ev.real)]
    h = 2e-5
    slope_fd = float((dominant(1+h).real-dominant(1-h).real)/(2*h))
    eigs = np.linalg.eigvals(js["native"])
    residuals = {name:float(np.max(np.abs(js[name]-js["native"]))) for name in jets}
    if max(residuals.values()) > 1e-12:
        raise RuntimeError(f"Matched-clock Jacobians differ at w={w}: {residuals}")
    if abs(slope-slope_fd) > 1e-8:
        raise RuntimeError(f"Hopf crossing check failed at w={w}: {slope}, {slope_fd}")
    def source_input_at_rate(rr: float) -> float:
        ss=b*rr/(1+(a+b)*rr)
        return float(np.log(rr/(1-rr))-w*ss+theta)
    def source_eigenvalue(rr: float, arm: str) -> complex:
        matrix=np.array([
          [-1,w*rr*(1-rr),0],
          [alpha*b/(1+(a+b)*rr),-alpha*(1+(a+b)*rr)/(1+a*rr),
           alpha*b*rr*(1+a*rr)/(1+(a+b)*rr)],
          [-beta*a/(1+a*rr),0,-beta*(1+a*rr)]],dtype=float)
        if arm != "native": matrix[2,:] *= k/(1+a*rr)
        values=np.linalg.eigvals(matrix)
        return values[int(np.argmax(values.imag))]
    input_slopes={}
    for arm in ("native","reciprocal","availability"):
        h_values={}
        for hh in (1e-5,1e-6):
            h_values[str(hh)]=float((source_eigenvalue(rH+hh,arm).real-
                source_eigenvalue(rH-hh,arm).real)/
                (source_input_at_rate(rH+hh)-source_input_at_rate(rH-hh)))
        input_slopes[arm]=h_values

    # Local physical-observable return direction: integrate one small section
    # return in each full ODE at mu=1+/-delta and compare with its cubic radial
    # prediction.  The trajectory check is added separately by the runner below.
    return {
      "w":w,"roots_all":roots,"r_H":rH,"s_H":sH,"d_H":dH,"I_H":IH,
      "k":k,"omega":omega,"eigenvalues":[[float(z.real),float(z.imag)] for z in eigs],
      "jacobian_max_abs_from_native":residuals,
      "jacobian":js["native"].tolist(),
      "resource_pole_eigenvalue_native_and_matched":float(-beta*k),
      "resource_decay_rate_native_and_matched":float(beta*k),
      "mu_crossing_slope_analytic":slope,"mu_crossing_slope_fd":slope_fd,
      "mu_crossing_slope_abs_error":abs(slope-slope_fd),"l1":coefs,
      "published_input_current_unfolding":{
        "parameter":"I at fixed published w, theta, and remaining constants",
        "units":"dRe(lambda)/dI per tau_r model-time unit per input unit",
        "centered_finite_differences_by_step":input_slopes},
      "equilibrium_checks":{
       name:np.asarray(sp.lambdify((r,s,d,mu,I,w_sym,k_sym),f,"numpy")(rH,sH,dH,1.0,IH,w,k),dtype=float).reshape(-1).tolist()
       for name,f in f_expr.items()},
    }


def near_onset_return_checks(row: dict, delta_mu: float = 0.002) -> dict:
    """Full-vector-field Poincare returns, with physical rate-equivalent radius.

    The section uses the common Hopf modes, while the reported amplitude is
    2*|q_r| times projected radius, i.e. the corresponding first-harmonic
    firing-rate amplitude.  This distinguishes local return direction from
    eventual distant trajectories or basins.
    """
    rH,sH,dH = row["r_H"],row["s_H"],row["d_H"]
    w,IH,k = row["w"],row["I_H"],row["k"]
    J = np.asarray(row["jacobian"],dtype=float)
    ev, V = eig(J)
    j = int(np.argmax(ev.imag))
    omega = float(ev[j].imag)
    q = V[:,j]
    q *= np.exp(-1j*np.angle(q[np.argmax(np.abs(q))]))
    q /= np.linalg.norm(q)
    pvals,pvec = eig(J.T)
    p = pvec[:,int(np.argmin(np.abs(pvals+1j*omega)))]
    p *= np.conj(1/np.vdot(p,q))
    radius_scale = 2*abs(q[0])
    T = 2*np.pi/omega
    period = 1.2*T
    rho_values = [0.010,0.040]
    point=np.array([rH,sH,dH])
    def section(t,x):
        z=np.vdot(p,x-point)
        return z.imag
    section.direction=1
    section.terminal=True

    def guarded_return(rhs, initial):
        # Skip event detection for the initial half-period. The accepted event
        # is therefore a positive crossing of the same phase-zero section.
        first=solve_ivp(rhs,(0,0.5*T),initial,method="DOP853",rtol=2e-12,
                        atol=2e-14,max_step=T/60)
        if not first.success:
            raise RuntimeError("Half-period integration failed before guarded event search")
        full=solve_ivp(rhs,(0.5*T,period),first.y[:,-1],events=section,
                       method="DOP853",rtol=2e-12,atol=2e-14,max_step=T/60)
        if not (first.success and full.success and len(full.t_events[0])==1):
            raise RuntimeError("No unique guarded positive section return")
        return_time=float(full.t_events[0][0])
        if not (0.5*T<return_time<1.2*T and abs(return_time/T-1)<0.05):
            raise RuntimeError(f"Accepted a non-return event: {return_time/T=}")
        x1=full.y_events[0][0]
        z1=np.vdot(p,x1-point)
        if z1.real<=0 or abs(z1.imag)>1e-8:
            raise RuntimeError("Accepted crossing is not on the positive branch of the section")
        trajectory=np.hstack((first.y,full.y))
        if not (np.all((trajectory[0]>0)&(trajectory[0]<1))
                and np.all((trajectory[1]>0)&(trajectory[1]<1))
                and np.all((trajectory[2]>0)&(trajectory[2]<1))):
            raise RuntimeError("Guarded return left the positive physical state branch")
        return first,full,return_time,x1,float(abs(z1))

    arms = {}
    rhs_by_arm={}
    primary_by_arm_radius={}
    prior_full_return_times={
        "native":{0.010:46.78883802915058,0.040:47.46156932843758},
        "reciprocal":{0.010:46.77661553459806,0.040:47.25228470688504},
        "availability":{0.010:46.764157715981455,0.040:46.986634123359266},
    }
    for name in ("native","reciprocal","availability"):
        beta_mu = beta/(1+delta_mu)
        def rhs(t,x,arm_name=name,beta_value=beta_mu):
            rr,ss,dd=x
            gain = 1/(1+np.exp(-(w*ss-theta+IH)))
            if arm_name == "native": dep=beta_value*(1-dd-a*rr*dd)
            elif arm_name == "reciprocal": dep=beta_value*k*dd*(1-(1+a*rr)*dd)
            else: dep=beta_value*k*(1/(1+a*rr)-dd)
            return (-rr+gain, alpha*(-ss+b*rr*dd*(1-ss)), dep)
        rhs_by_arm[name]=rhs
        l1=row["l1"][name]["l1"]
        cubic=omega*l1
        predicted_radius = (float(np.sqrt(-row["mu_crossing_slope_analytic"]*delta_mu/cubic))
                            if cubic < 0 else None)
        arm_rows=[]
        for rho in rho_values:
            x0=point+2*rho*q.real
            first,sol,return_time,x1,rho1=guarded_return(rhs,x0)
            if (abs(w-40.0)<1e-12 and abs(delta_mu-0.002)<1e-12
                    and abs(return_time-prior_full_return_times[name][rho])>1e-7):
                raise RuntimeError(f"Guarded return disagrees with recorded full return: {name}, {rho=}")
            primary_by_arm_radius[(name,rho)]=(return_time,rho1)
            rate_amp0=radius_scale*rho
            rate_amp1=radius_scale*rho1
            arm_rows.append({"projected_radius_start":rho,"projected_radius_return":rho1,
                "rate_first_harmonic_equivalent_start":rate_amp0,
                "rate_first_harmonic_equivalent_return":rate_amp1,
                "rate_amplitude_return_change":rate_amp1-rate_amp0,
                "return_direction":"outward" if rho1>rho else "inward",
                "section_time":return_time,
                "return_period_ratio":return_time/T,
                "state_bounds":{"r":[float(min(first.y[0].min(),sol.y[0].min())),float(max(first.y[0].max(),sol.y[0].max()))],
                    "s":[float(min(first.y[1].min(),sol.y[1].min())),float(max(first.y[1].max(),sol.y[1].max()))],
                    "d":[float(min(first.y[2].min(),sol.y[2].min())),float(max(first.y[2].max(),sol.y[2].max()))]}})
        arms[name]={"l1_sign":int(np.sign(l1)),"predicted_small_cycle_radius":predicted_radius,
            "returns":arm_rows}
    # Ten-ULP regression at the same section-aligned point and field. Raw
    # unguarded times are diagnostics; only guarded returns are asserted.
    regression={}
    for name in ("native","reciprocal","availability"):
        arm_rows=[]
        for rho in rho_values:
            on_section=point+2*rho*q.real
            index=int(np.argmax(np.abs(p.imag)*np.spacing(on_section)))
            for direction in (-np.inf,np.inf):
                perturbed=on_section.copy()
                for _ in range(10): perturbed[index]=np.nextafter(perturbed[index],direction)
                unguarded=solve_ivp(rhs_by_arm[name],(0,period),perturbed,events=section,
                    method="DOP853",rtol=2e-12,atol=2e-14,max_step=T/60)
                if not (unguarded.success and len(unguarded.t_events[0])==1):
                    raise RuntimeError(f"Ten-ULP section regression failed for {name}, {rho=}")
                t_unguarded=float(unguarded.t_events[0][0])
                _,_,t_full,x_return,r_return=guarded_return(rhs_by_arm[name],perturbed)
                t_reference,r_reference=primary_by_arm_radius[(name,rho)]
                if abs(t_full-t_reference)>1e-8 or abs(r_return-r_reference)>1e-10:
                    raise RuntimeError(f"Ten-ULP guarded returns disagree for {name}, {rho=}")
                arm_rows.append({"radius":rho,"direction":str(direction),
                    "initial_section_value":float(section(0,perturbed)),
                    "unguarded_time":t_unguarded,"guarded_return_time":t_full,
                    "guarded_return_period_ratio":t_full/T,
                    "guarded_radius":r_return,"guarded_radius_difference_from_primary":r_return-r_reference})
        regression[name]=arm_rows
    return {"mu":1+delta_mu,"delta_mu":delta_mu,
        "normal_form_radial_cubic":"omega*l1; the shared crossing slope is positive, so l1>0 predicts outward radial displacement and l1<0 predicts an attracting small cycle",
        "physical_observable":"rate-equivalent first-harmonic amplitude 2*abs(q_r)*projected radius; phase-zero initial point lies on Re(p* x)>0, Im(p* x)=0; the first half-period is integrated without event detection, then the positively oriented return is located",
        "arms":arms,"ten_ulp_initial_section_regression":regression}


if __name__ == "__main__":
    weights = [36.0, 38.0, 40.0, 42.0, 44.0]
    rows = [analyze_weight(w) for w in weights]
    zero = brentq(lambda ww: analyze_weight(ww)["l1"]["reciprocal"]["l1"], 38.0, 40.0, xtol=2e-11)
    result = {
      "title":"Three-arm Chen-Miller Hopf recalculation and secondary weight sensitivity",
      "status":"full symbolic vector-field jets; common Hopf modes; shared Jacobian, pole, frequency and mu crossing checked",
      "source":"Chen & Miller (2020), The Journal of Mathematical Neuroscience 10:15, DOI 10.1186/s13408-020-00093-w; Eq. (4)-(7), single-unit Hopf relation Eq. (11)-(13), Fig. 9; same parameter set as reproduce_hopf.py",
      "arm_definitions":{
        "native":"beta/mu * (1-d-a*r*d)",
        "reciprocal":"beta/mu * k*d*(1-(1+a*r)*d)",
        "availability":"beta/mu * k*((1+a*r)^-1-d), k=1+a*r_H"},
      "primary_w40":rows[2],"bounded_secondary_sensitivity":rows,
      "near_onset_full_ode_return_checks":near_onset_return_checks(rows[2]),
      "reciprocal_zero_w38_to_40":float(zero),
      "limits":"Only w changes across the secondary rows; each ON Hopf is recalibrated by the source Hopf condition. These are local coefficient comparisons, not a population survey.",
    }
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result,indent=2))
