"""Fixed-input collocation and stability check, independent of shooting.

The seed is a sinusoid from the critical mode. Shooting results are read
only after solving, to compare the period, peak-to-peak rate and multiplier.
The phase-free multiplier check uses a two-dimensional Poincare section.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import simpson, solve_bvp, solve_ivp
from scipy.linalg import null_space
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
BRANCHES = HERE.parent / "published_input_branches"


def system(model, k, current, arm):
    def row(x, a, tau):
        if arm == "N":
            return (1-a*x)/tau
        if arm == "F":
            return (k*x)*(1-a*x)/tau
        if arm == "A":
            return k*(1/a-x)/tau
        raise ValueError(arm)

    def rhs(y):
        if model == "chen":
            r,s,d = y
            return np.array([1/(1+np.exp(5-current-40*s))-r,
                             .2*(-s+1.25*r*d*(1-s)),
                             row(d,1+6.25*r,25)])
        E,x,u = y
        return np.array([(1.5*np.log1p(np.exp((3.07*u*x*E+current)/1.5))-E)/.013,
                         row(x,1+.2*u*E,.2), .3*E*(1-u)-(u-.3)/1.5])

    def equilibrium(r):
        if model == "chen":
            return np.array([r,1.25*r/(1+7.5*r),1/(1+6.25*r)])
        u = .3*(1+1.5*r)/(1+.45*r)
        return np.array([r,1/(1+.2*u*r),u])

    bracket = (.56,.62) if model == "chen" else (7.2,7.4)
    root = brentq(lambda r: rhs(equilibrium(r))[0], *bracket, xtol=1e-14)
    return rhs, equilibrium(root)


def estimate(model, anchor, arm, delta, fine):
    T0 = 2*np.pi/float(anchor["omega"])
    q = np.array([complex(float(a),float(b)) for a,b in anchor["mode_q"]])
    row = anchor["rows"][arm]
    rho = np.sqrt(-float(row["input_slope"])*delta/float(row["radial"]))
    grid = np.linspace(0,1,257 if fine else 129)
    # Solve for a normalised deviation and a free amplitude to remove the
    # trivial solution. A direct unscaled solve can collapse to equilibrium.
    departure = (q[:,None]*np.exp(2j*np.pi*grid)).real/q[0].real
    period = T0
    initial_amp = 2*rho*q[0].real
    for fraction in ([1/3,2/3,1.] if model=="chen" else [1.]):
        current = float(anchor["source"])+fraction*delta
        rhs, eq = system(model,float(anchor["k"]),current,arm)
        def normalized(s,y,p):
            return (p[0]/p[1])*rhs(eq[:,None]+p[1]*y)
        def boundary(x,y,p):
            return np.r_[x-y, rhs(eq+p[1]*x)[0]/p[1],x[0]-1]
        sol = solve_bvp(normalized,boundary,grid,departure,p=[period,initial_amp*np.sqrt(fraction)],
                        tol=3e-10 if fine else 2e-8, max_nodes=20000)
        if not sol.success:
            raise ArithmeticError((model,arm,fine,fraction,sol.message))
        departure = sol.sol(grid)
        period, amp = sol.p
        initial_amp = amp/np.sqrt(fraction)
    T = period
    cycle = eq[:,None]+amp*sol.sol(np.linspace(0,1,8193))
    amplitude = np.ptp(cycle[0])
    if not (.7*T0<T<1.3*T0 and amplitude>rho and np.all(cycle>0)
            and np.all(cycle[0 if model=="chen" else 1:]<1)):
        raise ArithmeticError("collapsed, unphysical, or wrong-period cycle")
    # Use the plane normal to the flow at the initial point. In this basis
    # the return-time correction is removed by the left projection.
    f = rhs(cycle[:,0])
    Q = null_space(f.reshape(1,-1))
    def variational(s,v):
        state = eq+amp*sol.sol(s)
        J = rhs(state[:,None]+1.e-20j*np.eye(3)).imag/1.e-20
        return (T*J@v.reshape(3,3)).ravel()
    result = solve_ivp(variational,(0,1),np.eye(3).ravel(),method="DOP853",
                       max_step=1/(250 if fine else 100),
                       rtol=2e-13 if fine else 2e-11,atol=2e-15 if fine else 2e-13)
    if not result.success:
        raise ArithmeticError(result.message)
    M = result.y[:,-1].reshape(3,3)
    eig = np.linalg.eigvals(Q.T@M@Q)
    if max(abs(eig.imag))>1.e-9:
        raise ArithmeticError("complex multipliers")
    radial, other = sorted(eig.real, key=lambda x: abs(x-1))
    # Recover very small transverse multipliers from the divergence integral.
    trace = sum(rhs(cycle+1.e-20j*v[:,None])[i].imag/1.e-20
                for i,v in enumerate(np.eye(3)))
    transverse = np.exp(T*simpson(trace,dx=1/(cycle.shape[1]-1)))/radial
    # Evaluate each mean relative to the equilibrium at this orbit's own input.
    # The second evaluation of the A residual uses the logarithmic derivative.
    def average(y):
        return simpson(y, dx=1/(cycle.shape[1]-1))
    if model=="chen":
        drive, drive_eq, index, tau, kappa = cycle[0], eq[0], 2, 25., 6.25
    else:
        drive, drive_eq, index, tau, kappa = cycle[0]*cycle[2], eq[0]*eq[2], 1, .2, .2
    availability = cycle[index]
    release = average(drive*availability)
    shift = release-drive_eq*eq[index]
    mean_shift = average(availability)-eq[index]
    excess = release-(1-average(availability))/kappa
    v = (tau/float(anchor["k"]))*rhs(cycle)[index]/availability
    balance = average(v*v/(1+v))/kappa if arm=="A" else 0.
    if max(abs(excess-balance),abs(shift-excess+mean_shift/kappa)) > 2.e-10:
        raise ArithmeticError("cycle mean identity")
    return dict(period_seconds=T*(.01 if model=="chen" else 1), rate_pp=amplitude,
                mean_release_shift=shift, mean_availability_shift=mean_shift,
                release_residual=excess, balance_rhs=balance,
                radial=radial, transverse=transverse, nodes=int(sol.x.size),
                absolute_transverse_discrepancy=abs(other-transverse),
                phase_transport_error=np.linalg.norm(M@f-f)/np.linalg.norm(f),
                boundary_error=max(abs(boundary(sol.y[:,0],sol.y[:,-1],sol.p))),
                closure=max(abs(cycle[:,0]-cycle[:,-1])),
                rms_defect=max(sol.rms_residuals))


def earlier_reference(model, arm, delta):
    """Original continuation data for the six overlapping N and A cases."""
    if model=="chen":
        data = json.loads((BRANCHES/"branch_results.json").read_text(encoding="utf-8"))
        row = next(r for r in data["matched_input_rows"] if abs(r["delta_I"]-delta)<1e-10
                   and r["arm"]=={"N":"native","A":"availability"}[arm])
        return (row["period_seconds"],row["rate_pp"],row["radial_multiplier"])
    path = BRANCHES/"cortes_high_rate/cortes_high_rate_branches.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    row = next(r for r in data["rows"] if r["arm"]==arm and abs(r["delta_I0_Hz"]-delta)<1e-10)
    return (row["period_seconds"],row["E_peak_to_peak_Hz"],row["radial_floquet_multiplier"])


def compare_shot(model, arm, delta, fine):
    """Compare only after solving. No shooting state is used to initialise a mesh."""
    data = json.loads((HERE / "shooting.json").read_text(encoding="utf-8"))
    (shot,) = [row for row in data if (row["model"], row["arm"], row["offset"]) ==
               (model, arm, delta)]
    err = {key: abs(fine[key] - shot[key]) for key in
           ("period_seconds", "rate_pp", "radial", "transverse", "mean_release_shift")}
    if arm != "F" and (model == "cortes" or abs(delta) in (2e-4, 6e-4)):
        earlier = earlier_reference(model, arm, delta)
        for key, value, tol in zip(("period_seconds", "rate_pp", "radial"), earlier,
                                   (1e-9, 2e-6, 1e-8), strict=True):
            if not abs(fine[key] - value) < tol:
                raise ArithmeticError(("original shooting comparison", model, arm, delta, key))
    return err


def main():
    anchors = json.loads((HERE/"coefficients.json").read_text(encoding="utf-8"))
    report = []
    for model, offset in (("chen",6e-4), ("cortes",6e-5)):
        for arm in "NFA":
            data = anchors[model]["rows"][arm]
            delta = -np.sign(float(data["l1"])*float(data["input_slope"]))*offset
            coarse, fine = [estimate(model,anchors[model],arm,delta,f) for f in (False,True)]
            cols = ["period_seconds","rate_pp","radial"]
            change = {k:abs(fine[k]-coarse[k]) for k in cols}
            vs_shooting = compare_shot(model, arm, delta, fine)
            spread = max(change["radial"],vs_shooting["radial"])
            resolved = abs(fine["radial"]-1)>10*spread and abs(fine["transverse"])<1
            report.append(dict(model=model,arm=arm,offset=delta,coarse=coarse,fine=fine,
                               change=change,vs_shooting=vs_shooting,
                               radial_spread=spread,resolved=bool(resolved)))
            print(model,arm,delta,fine,change,vs_shooting,flush=True)
    (HERE/"cycles.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
