"""Exact coefficient signs on the two retuned slices of Section S5.

Use the right eigenvector with resource deficit component one. Compute
Re(G21) directly with the spectral projector, without a unit-norm square root.
All arithmetic takes place over Q(t)[j] with j^2 = -X. The shifted numerators
have one sign change. The two older Sturm scripts use other normalisations.
"""
from pathlib import Path
import json
import sympy as sp

HERE = Path(__file__).resolve().parent


def compute(slice_name):
    K, t = sp.field("t", sp.QQ)
    one, zero = K.one, K.zero
    a = 3*one
    if slice_name == "long_recovery":
        D = 20*one
        X = 37+t
        control = "X/400"
    elif slice_name == "transition":
        D = 1+t
        X = (181*D**2)/20
        control = "D"
    else:
        raise ValueError(slice_name)
    h = 1+(a-1)*(D-1)**2/(1+X)
    w = a*(a+2*D-h)/D
    g = a*(X+D**2)*(X+a-(a-1)*D)/(D**2*(1+X))
    alpha = ((a-h)*(X-h)+2*h*(a-1)*D)/(2*(X+h**2))

    # Each pair represents x + j*y. j is the positive imaginary eigenvalue.
    def pair(x, y=0):
        return (K(x), K(y))

    def add(*terms):
        return (sum(v[0] for v in terms), sum(v[1] for v in terms))

    def times(s, v):
        return (s*v[0], s*v[1])

    def mul(u, v):
        return (u[0]*v[0]-X*u[1]*v[1], u[0]*v[1]+u[1]*v[0])

    def bar(v):
        return (v[0], -v[1])

    def div(u, v):
        return times(1/(v[0]**2+X*v[1]**2), mul(u, bar(v)))

    j = pair(0, 1)
    J = [[D*(-1+w/a), -D*g, -D*w],
         [D/a, -D, -D],
         [(a-1)/a, zero, -a]]

    def apply(u, shift=pair(0)):
        return [add(mul(shift, x), *(times(c, y) for c, y in zip(row, u)))
                for x, row in zip(u, J)]

    def solve(s, b):
        # Cramer's rule for (s I - J) x = b.
        def det(c):
            vals = []
            for i in range(3):
                l, r = (i+1) % 3, (i+2) % 3
                vals.append(mul(c[i][0], add(mul(c[l][1], c[r][2]),
                                              times(-1, mul(c[r][1], c[l][2])))))
            return add(*vals)
        cols = [[add(pair(-J[l][i]), s if l == i else pair(0)) for l in range(3)]
                for i in range(3)]
        den = det(cols)
        return [div(det(cols[:i]+[b]+cols[i+1:]), den) for i in range(3)]

    q = [pair(a*a/(a-1), a/(a-1)), div(pair(D,D), times(a-1, pair(D,1))), pair(1)]
    qc = [bar(x) for x in q]
    if apply(q) != [mul(j,x) for x in q]:
        raise ArithmeticError("right vector")

    def left(u):
        # The last row of the rank-one projector q p* equals p*, since q_z=1.
        return div(apply(apply(u, pair(h)), j)[2], mul(times(2,j),pair(h,1)))

    if left(q) != pair(1) or left(qc) != pair(0):
        raise ArithmeticError("projection")

    def native_B(u, v):
        cross = add(mul(u[0], v[2]), mul(v[0], u[2]))
        return [times(s, cross) for s in (-D*w, -D, 1-a)]

    def coefficient(theta):
        def B(u, v):
            result = native_B(u, v)
            if theta:
                result[2] = add(result[2], times(-a, add(mul(u[2], apply(v)[2]),
                                                         mul(v[2], apply(u)[2]))))
            return result
        c = [pair(0)]*3
        if theta:
            c[2] = times(-a, add(times(2, mul(q[2], native_B(q, qc)[2])),
                                 mul(qc[2], native_B(q, q)[2])))
        v0 = solve(pair(0), B(q, qc))
        v2 = solve(times(2,j), B(q,q))
        vec = [add(u, times(2,v), z) for u, v, z in zip(c, B(q,v0), B(qc,v2))]
        return left(vec)[0]

    def signs(poly):
        return "".join("+" if v > 0 else "-" if v < 0 else "0"
                       for v in reversed(poly.to_dense()))

    def record(value):
        if value.denom.LC < 0:
            raise ArithmeticError("negative leading denominator")
        return {"numerator": str(value.numer), "denominator": str(value.denom),
                "numerator_signs": signs(value.numer), "denominator_signs": signs(value.denom)}

    result = {"variable": "t = X-37" if slice_name=="long_recovery" else "t = D-1",
              "control": control, "crossing_slope": record(alpha)}
    if slice_name == "long_recovery":
        expected = (X*(X-160)**2+2637*X+289200)/(X**3+3*X**2+1447*X+522729)
        if alpha != expected:
            raise ArithmeticError("slope at D=20")
    else:
        if not all(set(result["crossing_slope"][term+"_signs"])=={"+"}
                   for term in ("numerator","denominator")):
            raise ArithmeticError("slope on transition slice")

    for arm, theta in (("N",0),("F",1)):
        value = coefficient(theta)
        data = record(value)
        if slice_name == "long_recovery":
            pattern = "+"*8+"-"
            lo,hi = ("77.95420","77.95421") if arm=="N" else ("9.03504","9.03505")
            points = [400*sp.Rational(x)-37 for x in (lo,hi)]
        else:
            pattern = "-"*6+"+"*10 if arm=="N" else "+"*15+"-"
            lo,hi = ("1.671","1.672") if arm=="N" else ("18.825","18.826")
            points = [sp.Rational(x)-1 for x in (lo,hi)]
        if (data["numerator_signs"]!=pattern or set(data["denominator_signs"])!={"+"}):
            raise ArithmeticError((slice_name, arm, data))
        values = [value.numer.evaluate(0, sp.QQ.convert(point)) for point in points]
        if values[0]*values[1]>=0 or (values[0]>0)!=(pattern[0]=="+"):
            raise ArithmeticError("root not bracketed")
        data.update(bracket=[lo,hi], endpoint_signs=[1 if x>0 else -1 for x in values])
        result[arm] = data
    return result


if __name__ == "__main__":
    report = {name:compute(name) for name in ("long_recovery","transition")}
    text = json.dumps(report,indent=2)
    print(text)
    (HERE/"slices.json").write_text(text+"\n",encoding="utf-8")
