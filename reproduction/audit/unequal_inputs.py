"""Two Chen–Miller populations with unequal incoming weights (Section S6.1).

Only the two off-diagonal entries change. Keep the original filter calibration
and vary a single common input. There is no adjustment of either node's bias.
"""
import json
from pathlib import Path

import mpmath as mp
from coefficients import branch, field, solve
from test_coupling import derivatives

HERE = Path(__file__).resolve().parent


def calculate():
    P = mp.matrix([[50, 51], [49, 50]]) / 100
    r0 = solve("chen")
    _, i0, k, _, _ = branch("chen", r0)

    def state(rates):
        return mp.matrix([v for r in rates for v in branch("chen", r)[0]])

    def common_jacobian(rates):
        # Restricted to the equilibrium curve. The filter resource row is
        # k*b times the native row there, even when the two rates differ.
        J = mp.matrix(6)
        for i, r in enumerate(rates):
            _, s, b = branch("chen", r)[0]
            m = 3*i
            J[m, m] = -1
            for j in range(2):
                J[m, 3*j+1] = 40 * P[i, j] * r * (1-r)
            J[m+1, m] = b*(1-s)/4
            J[m+1, m+1] = -mp.mpf(".2") - r*b/4
            J[m+1, m+2] = r*(1-s)/4
            J[m+2, m] = -k*b*b/4
            J[m+2, m+2] = -k/25
        return J

    def residual(r1, r2, current, omega):
        rates = [r1, r2]
        s = state(rates)[1::3, :]
        balance = [mp.log(r/(1-r)) + 5 - current - 40*(P*s)[i] for i,r in enumerate(rates)]
        char = mp.det(mp.j*omega*mp.eye(6) - common_jacobian(rates))
        return *balance, char.real, char.imag

    solution = mp.findroot(residual, (r0, r0, i0, mp.mpf(".135")), tol=mp.mpf("1e-36"))
    r1, r2, current, omega = solution
    rates = [r1, r2]
    J = common_jacobian(rates)
    y = state(rates)
    roots, vectors = mp.eig(J)
    pos = min(range(6), key=lambda j: abs(roots[j]-mp.j*omega))
    neg = min(range(6), key=lambda j: abs(roots[j]+mp.j*omega))
    margin = -max(roots[j].real for j in range(6) if j not in (pos,neg))
    q = vectors[:, pos] / mp.norm(vectors[:, pos])
    left = (vectors**-1)[pos, :]
    left = left / (left*q)[0]
    forcing = mp.matrix([r1*(1-r1), 0, 0, r2*(1-r2), 0, 0])
    dydI = mp.lu_solve(J, -forcing)
    # Differentiate the equilibrium Jacobian at fixed P and k.
    slope = mp.diff(lambda t: (left*common_jacobian([r1+t*dydI[0],r2+t*dydI[3]])*q)[0].real, 0)
    if not (margin > 0 and slope < 0 and omega > 0 and abs(roots[pos]-mp.j*omega) < 1e-32):
        raise ArithmeticError("the crossing is not an isolated transverse Hopf pair")
    result = dict(P=P.tolist(), k=k, input=current, rates=rates, omega=omega,
                  slope=slope, other_mode_margin=margin)
    for law in "NFA":
        local = field("chen", law, current, k)

        def full(x):
            values = []
            for i in range(2):
                node = local(x[3*i:3*i+3, :])
                activation = sum(P[i,j]*x[3*j+1] for j in range(2))
                node[0] = 1/(1+mp.exp(5-current-40*activation)) - x[3*i]
                values.extend(node)
            return mp.matrix(values)

        first, B, C = derivatives(full, y)
        direct = mp.matrix([list(first(mp.eye(6)[:,i],1)) for i in range(6)]).T
        mismatch = mp.mnorm(direct-J, mp.inf)
        if mp.norm(full(y)) > 1e-32:
            raise ArithmeticError((law, "equilibrium residual"))
        if law == "N":
            result["native_max_real_part"] = max(v.real for v in mp.eig(direct, left=False, right=False))
            result["native_jacobian_difference_inf"] = mismatch
            continue
        if mismatch > 1e-32:
            raise ArithmeticError((law, "Jacobian mismatch", mismatch))
        qc = q.conjugate()
        mean = -mp.lu_solve(J, B(q,qc))
        harmonic = mp.lu_solve(2*mp.j*omega*mp.eye(6)-J, B(q,q))
        g = (left*(C(q,q,qc) + 2*B(q,mean) + B(qc,harmonic)))[0]
        result[law] = {"l1":g.real/(2*omega), "jacobian_difference_inf":mismatch}
    return result


if __name__ == "__main__":
    with mp.workdps(50):
        out = json.dumps(calculate(), default=lambda z: mp.nstr(z, 29), indent=2)
    print(out)
    (HERE/"unequal_inputs.json").write_text(out+"\n", encoding="utf-8")
