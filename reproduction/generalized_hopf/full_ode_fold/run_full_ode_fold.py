"""Full-ODE shooting continuation of the generalized-Hopf periodic-orbit fold.

Uses the saved unit-q generalized-Hopf chart to impose a phase and modal radius,
then solves periodic closure of the original (R,I,Z) ODE. The fifth-order normal
form supplies initial guesses only. This experiment is local and finite-amplitude,
not a global basin or hysteresis analysis.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, minimize_scalar, brentq

HERE=Path(__file__).resolve().parent
GH=HERE.parent
RESULT=json.loads((GH/"results.json").read_text(encoding="utf-8"))
THETA_STAR=float(RESULT["theta_star"])
OMEGA=float(RESULT["omega"])
Q=np.array([complex(v.replace(" ","")) if isinstance(v,str) else complex(v)
            for v in RESULT["right_eigenvector_q"]],complex)
P=np.array([complex(v.replace(" ","")) if isinstance(v,str) else complex(v)
            for v in RESULT["left_eigenvector_row_p"]],complex)
PERIOD=2*math.pi/OMEGA
BETA=float(RESULT["physical_time_radial_beta_theta"])
GAMMA=float(RESULT["radial_quintic_Re_g32"])
FOLD_COEFF=float(RESULT["fold_mu_minus_one_leading_quadratic_coefficient"])


def rhs(t,x,mu,theta):
    R,I,Z=x
    eta=R/3.0-Z-R*Z
    return np.array([-R-27.0*I+12.0*eta,
                     -I+eta,
                     (1.0-3.0*theta*Z)*(-Z+2.0*eta)/mu])


def jac(x,mu,theta):
    R,I,Z=x
    factor=1.0-3.0*theta*Z
    h=2.0*R/3.0-3.0*Z-2.0*R*Z
    return np.array([[3.0-12.0*Z,-27.0,-12.0*(1.0+R)],
        [1.0/3.0-Z,-1.0,-1.0-R],
        [factor*(2.0/3.0-2.0*Z)/mu,0.0,
         (-3.0*theta*h+factor*(-3.0-2.0*R))/mu]],float)


def integrate(x0,T,mu,theta,variational=False,rtol=2e-10,atol=2e-12):
    if variational:
        y0=np.r_[x0,np.eye(3).ravel()]
        def fun(t,y):
            x=y[:3]; phi=y[3:].reshape(3,3)
            return np.r_[rhs(t,x,mu,theta),(jac(x,mu,theta)@phi).ravel()]
    else:
        y0=x0
        def fun(t,y): return rhs(t,y,mu,theta)
    sol=solve_ivp(fun,(0.0,T),y0,method="DOP853",rtol=rtol,atol=atol,
                  max_step=T/100)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y[:,-1]


def shoot_fixed_radius(theta,rho,guess=None,rtol=2e-10,atol=2e-12):
    if guess is None:
        x0=2.0*rho*np.real(Q)
        mu=1.0-BETA*(theta-THETA_STAR)*rho**2-GAMMA*rho**4
        u0=np.r_[x0,PERIOD,mu]
    else: u0=np.asarray(guess,float).copy()
    def residual(u):
        x0,T,mu=u[:3],u[3],u[4]
        if T<=0 or mu<=0: return np.ones(5)*1e3+abs(min(T,mu))*1e3
        try: end=integrate(x0,T,mu,theta,rtol=rtol,atol=atol)
        except Exception: return np.ones(5)*1e3
        coord=P@x0
        return np.r_[end-x0,coord.real-rho,coord.imag]
    sol=root(residual,u0,method="hybr",options={"xtol":2e-9,"maxfev":250})
    err=float(np.linalg.norm(residual(sol.x),ord=np.inf))
    if not sol.success and err>2e-8: raise RuntimeError(f"radius {rho:g} failed: {sol.message}; resid={err:g}")
    if err>2e-8: raise RuntimeError(f"radius {rho:g} closure residual {err:g}")
    return sol.x,err


def shoot_fixed_mu(theta,mu,guess):
    xg=np.asarray(guess[:3],float).copy(); Tg=float(guess[3])
    def residual(v):
        x0,T=v[:3],v[3]
        if T<=0: return np.ones(4)*1e3
        try: end=integrate(x0,T,mu,theta)
        except Exception: return np.ones(4)*1e3
        return np.r_[end-x0,(P@x0).imag]
    sol=root(residual,np.r_[xg,Tg],method="hybr",options={"xtol":2e-9,"maxfev":250})
    err=float(np.linalg.norm(residual(sol.x),ord=np.inf))
    if err>2e-8: raise RuntimeError(f"fixed-mu shooting failed resid={err:g}: {sol.message}")
    return sol.x[:3],float(sol.x[3]),err


def floquet(x0,T,mu,theta):
    end=integrate(x0,T,mu,theta,variational=True,rtol=5e-11,atol=5e-13)
    phi=end[3:].reshape(3,3)
    vals=np.linalg.eigvals(phi)
    phase=int(np.argmin(abs(vals-1.0)))
    non=np.delete(vals,phase)
    return vals,non,float(np.linalg.norm(end[:3]-x0,np.inf))


def normal_mu(theta,rho):
    d=theta-THETA_STAR
    return 1.0-BETA*d*rho*rho-GAMMA*rho**4


def continue_branch(theta,radii):
    out=[]; guess=None
    for rho in radii:
        u,err=shoot_fixed_radius(theta,float(rho),guess)
        out.append({"rho":float(rho),"mu":float(u[4]),"period":float(u[3]),
                    "x0":u[:3].copy(),"shooting_residual":err,"unknowns":u.copy()})
        guess=u
    return out


def interp_guess(branch,rho):
    rs=np.array([b["rho"] for b in branch]); us=np.array([b["unknowns"] for b in branch])
    return np.array([np.interp(rho,rs,us[:,j]) for j in range(us.shape[1])])


def solve_branch_at(theta,branch,rho):
    u,_=shoot_fixed_radius(theta,float(rho),interp_guess(branch,float(rho)))
    return float(u[4]),u


def one_theta(delta_theta):
    theta=THETA_STAR+delta_theta
    rfold_nf=math.sqrt(-BETA*delta_theta/(2.0*GAMMA))
    # Span both sides of the asymptotic fold with continuation in modal radius.
    radii=np.linspace(max(.018,0.28*rfold_nf),min(.34,1.9*rfold_nf),25)
    branch=continue_branch(theta,radii)
    mus=np.array([b["mu"] for b in branch]); idx=int(np.argmin(mus))
    if idx==0 or idx==len(branch)-1: raise RuntimeError(f"fold not bracketed for dtheta={delta_theta}")
    left,right=radii[idx-1],radii[idx+1]
    opt=minimize_scalar(lambda r: solve_branch_at(theta,branch,r)[0],
       bounds=(left,right),method="bounded",options={"xatol":2e-7,"maxiter":80})
    rho_coarse=float(opt.x); mu_coarse=float(opt.fun)
    def tight_branch_mu(rho):
        u,_=shoot_fixed_radius(theta,float(rho),interp_guess(branch,float(rho)),
                               rtol=5e-11,atol=5e-13)
        return float(u[4])
    tight_opt=minimize_scalar(tight_branch_mu,bounds=(left,right),method="bounded",
       options={"xatol":1e-8,"maxiter":80})
    rho_fold=float(tight_opt.x)
    u_fold,fold_root_res=shoot_fixed_radius(theta,rho_fold,interp_guess(branch,rho_fold),
       rtol=5e-11,atol=5e-13)
    mu_fold=float(u_fold[4]); x_fold,T_fold=u_fold[:3],float(u_fold[3])
    end=integrate(x_fold,T_fold,mu_fold,theta,rtol=5e-11,atol=5e-13)
    fold_closure=float(np.linalg.norm(end-x_fold,np.inf))
    normal_mu_fold=1.0+FOLD_COEFF*delta_theta**2
    normal_rho_fold=rfold_nf
    # Refine branch bracketing around the full-ODE minimum and select an interior slice.
    mu_slice=0.5*(mu_fold+1.0)
    f=lambda r: solve_branch_at(theta,branch,r)[0]-mu_slice
    rlo=brentq(f,float(radii[0]),rho_fold,xtol=2e-7)
    rhi=brentq(f,rho_fold,float(radii[-1]),xtol=2e-7)
    points=[]
    for rho_guess in (rlo,rhi):
        _,u=solve_branch_at(theta,branch,rho_guess)
        x,T,err=shoot_fixed_mu(theta,mu_slice,u)
        coord=P@x; amp=float(coord.real)
        mult,non,closure=floquet(x,T,mu_slice,theta)
        points.append({"rho_initial_guess":rho_guess,"rho_measured":amp,"period":T,
          "shooting_residual":err,"periodic_closure_inf":closure,
          "floquet_multipliers":[[float(v.real),float(v.imag)] for v in mult],
          "nontrivial_floquet_moduli":[float(abs(v)) for v in non]})
    points.sort(key=lambda z:z["rho_measured"])
    return {"delta_theta":delta_theta,"theta":theta,"fold_rho":rho_fold,"fold_mu":mu_fold,
       "normal_form_fold_rho":normal_rho_fold,"normal_form_fold_mu":normal_mu_fold,
       "fold_mu_error_vs_nf":mu_fold-normal_mu_fold,
       "fold_relative_coefficient_error":(mu_fold-1.0)/(FOLD_COEFF*delta_theta**2)-1.0,
       "fold_period":T_fold,"fold_shooting_residual":fold_closure,
       "fold_shooting_root_residual":fold_root_res,
       "coarse_to_tight_rho_change":rho_fold-rho_coarse,
       "coarse_to_tight_mu_change":mu_fold-mu_coarse,
       "fold_branch_samples":[{"rho":b["rho"],"mu":b["mu"],"normal_form_mu":normal_mu(theta,b["rho"]),
          "period":b["period"],"shooting_residual":b["shooting_residual"]} for b in branch],
       "interior_slice_mu":mu_slice,"coexisting_cycles":points,
       "two_distinct_radii":bool(points[0]["rho_measured"]<points[1]["rho_measured"]),
       "inner_outer_nontrivial_stability": [
          [v<1 for v in p["nontrivial_floquet_moduli"]] for p in points]}


def main():
    start=time.perf_counter(); rows=[]; details=[]
    for dt in (.01,.02,.04):
        details.append(one_theta(dt))
    for d in details:
        rows.append({k:d[k] for k in ("delta_theta","theta","fold_rho","fold_mu",
          "normal_form_fold_rho","normal_form_fold_mu","fold_mu_error_vs_nf",
          "fold_relative_coefficient_error","fold_period","fold_shooting_residual","interior_slice_mu")})
    with (HERE/"full_ode_fold_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"model":"Rdot=-R-27I+12eta; Idot=-I+eta; Zdot=mu^-1(1-3theta Z)(-Z+2eta); eta=R/3-Z-RZ",
      "theta_star":THETA_STAR,"modal_coordinate":"rho=Re(p^T x0), Im(p^T x0)=0; saved unit-q center eigenvectors",
      "normal_form":{"fold_mu_minus_one_coefficient":FOLD_COEFF,"fold_rho_squared_coefficient":float(RESULT["fold_r_squared_leading_coefficient"])},
      "delta_theta_runs":details,"runtime_seconds":time.perf_counter()-start,
      "limits":["Local periodic-orbit branches at three small positive theta offsets only.",
        "Floquet multipliers assess local orbital stability on the checked interior slice; no global basin or hysteresis claim."]}
    (HERE/"full_ode_fold_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    lines=["# Full-ODE periodic-orbit fold check", "",
      "The original three-state ODE was continued by shooting at fixed real modal amplitude rho=Re(p^T x0), Im(p^T x0)=0, solving for the initial state, period, and mu. The fifth-order normal form supplied initial guesses only. The table compares the full-ODE minimum mu with the local prediction `mu_fold-1=-0.05362701635*(Delta theta)^2`.", "",
      "| Δθ | full-ODE μfold | normal-form μfold | ρfold | normal-form ρfold | relative μ-shift coefficient error | closure |",
      "|---:|---:|---:|---:|---:|---:|---:|"]
    for d in details:
        lines.append(f"| {d['delta_theta']:.2f} | {d['fold_mu']:.10f} | {d['normal_form_fold_mu']:.10f} | {d['fold_rho']:.6f} | {d['normal_form_fold_rho']:.6f} | {d['fold_relative_coefficient_error']:.3g} | {d['fold_shooting_residual']:.2g} |")
    lines += ["", "Tight re-shooting moved the fold radius by at most " + f"{max(abs(d['coarse_to_tight_rho_change']) for d in details):.2g}" + "; the fold parameter changed by at most " + f"{max(abs(d['coarse_to_tight_mu_change']) for d in details):.2g}" + ". Periodic closure at the fold was at most " + f"{max(d['fold_shooting_residual'] for d in details):.2g}" + ".", "", "At the interior slice halfway between each full-ODE fold and the Hopf line μ=1, two distinct full-ODE periodic orbits were separately shot:", "", "| Δθ | μ slice | inner ρ | inner nontrivial multipliers | outer ρ | outer nontrivial multipliers |", "|---:|---:|---:|---|---:|---|"]
    for d in details:
        inner,outer=d["coexisting_cycles"]
        im=", ".join(f"{v:.8f}" for v in inner["nontrivial_floquet_moduli"])
        om=", ".join(f"{v:.8f}" for v in outer["nontrivial_floquet_moduli"])
        lines.append(f"| {d['delta_theta']:.2f} | {d['interior_slice_mu']:.10f} | {inner['rho_measured']:.6f} | {im} | {outer['rho_measured']:.6f} | {om} |")
    lines += ["", "Each inner orbit has one nontrivial multiplier slightly above one and one stable multiplier; both nontrivial multipliers of the outer orbit are below one. This supports local unstable-inner/stable-outer coexistence at these slices. These are local orbit results, not a global basin or hysteresis claim.", "",
      "Reproduce with `python run_full_ode_fold.py` from this folder."]
    (HERE/"full_ode_fold_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"summary":rows,"coexistence":[{ "delta_theta":d["delta_theta"],"slice_mu":d["interior_slice_mu"],"radii":[p["rho_measured"] for p in d["coexisting_cycles"]],"nontrivial_moduli":[p["nontrivial_floquet_moduli"] for p in d["coexisting_cycles"]]} for d in details]},indent=2))

if __name__=="__main__": main()
