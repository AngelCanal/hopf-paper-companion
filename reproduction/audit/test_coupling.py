"""Regression test of the synchronous scaling using the full coupled fields.

Two small matrices exercise a negative transverse eigenvalue and asymmetric
node weights within a symmetric matrix. The symbolic proof for all admissible
sizes is checked separately by identities.py.
"""
import mpmath as mp
from coefficients import audit, branch, field


def derivatives(fun, eq):
    def direction(v,n):
        return mp.matrix([mp.diff(lambda t:fun(eq+t*v)[j],0,n) for j in range(len(eq))])

    def B(u,v):
        return (direction(u+v,2)-direction(u-v,2))/4

    def C(x,y,z):
        return (direction(x+y+z,3)-direction(x+y,3)-direction(y+z,3)-direction(x+z,3)
                +direction(x,3)+direction(y,3)+direction(z,3))/6
    return direction,B,C


def verify(P, arm, anchor):
    n = len(P)
    y, current, k, _, _ = branch("chen",anchor["state"][0])
    eq = mp.matrix(list(y)*n)
    local = field("chen",arm,current,k)

    def fun(v):
        out = []
        for j in range(n):
            state = v[3*j:3*j+3,:]
            values = local(state)
            activation = sum(P[j][l]*v[3*l+1] for l in range(n))
            values[0] = 1/(1+mp.exp(5-current-40*activation))-state[0]
            out.extend(list(values))
        return mp.matrix(out)

    first,B,C = derivatives(fun,eq)
    J = mp.matrix([list(first(mp.eye(3*n)[:,i],1)) for i in range(3*n)]).T
    spectrum,V = mp.eig(J,right=True)
    W = V**-1
    omega = anchor["omega"]
    index = min(range(3*n),key=lambda j:abs(spectrum[j]-1j*omega))
    if sum(mp.re(v)>-mp.mpf("1e-10") for v in spectrum)!=2:
        raise ArithmeticError("unexpected additional modes")
    q = V[:,index]/mp.norm(V[:,index])
    left = W[index,:]/(W[index,:]*q)[0]
    qc = q.conjugate()
    v11 = -mp.lu_solve(J,B(q,qc))
    v20 = mp.lu_solve(2j*omega*mp.eye(3*n)-J,B(q,q))
    l1 = mp.re((left*(C(q,q,qc)+2*B(q,v11)+B(qc,v20)))[0])/(2*omega)
    err = abs(n*l1-anchor["rows"][arm]["l1"])
    if err>=mp.mpf("1e-24"):
        raise ArithmeticError((n,arm,err))
    print("n =",n,arm,"full field",mp.nstr(l1,12),"scaling residual",mp.nstr(err,4))


if __name__=="__main__":
    with mp.workdps(46):
        anchor = audit("chen")
        for matrix in ([[0,1],[1,0]],[[3,2,1],[2,1,3],[1,3,2]]):
            P = [[mp.mpf(t)/sum(row) for t in row] for row in matrix]
            for arm in "NFA":
                verify(P,arm,anchor)
