"""Relate the local amplitude equation to the orbits and mean release.

This uses the same fixed-input collocation as cycles.py. In the Chen–Miller
plot each law is sampled at the same six absolute input distances. The largest
distance is already available in cycles.json, along with the Cortés comparison.
"""
import json
from math import log, pi, sqrt
from pathlib import Path
from cycles import estimate, compare_shot

HERE = Path(__file__).resolve().parent
DISTANCES = (1e-5, 4e-5, 1e-4, 2e-4, 4e-4, 6e-4)


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def local(model, anchor):
    tau, kappa, j = (25, 6.25, 2) if model=="chen" else (0.2, 0.2, 1)
    q = [complex(*map(float, pair)) for pair in anchor["mode_q"]]
    omega = float(anchor["omega"])
    excess = 2*(tau*omega*abs(q[j]))**2/kappa
    terms = {}
    for arm, row in anchor["rows"].items():
        slope, l1 = float(row["input_slope"]), float(row["l1"])
        shift = -float(row["mean_state"])/kappa
        residual = excess if arm=="A" else 0
        terms[arm] = {
            "mean_displacement_term":shift, "balance_residual":residual,
            "release_per_radius_squared":shift+residual,
            "release_per_excursion_squared":(shift+residual)/(4*abs(q[0]))**2,
            "excursion_per_sqrt_distance":4*abs(q[0])*sqrt(abs(slope/(omega*l1))),
            "log_radial_per_signed_offset":-4*pi*slope/omega,
        }
    ratio = terms["F"]["excursion_per_sqrt_distance"]/terms["A"]["excursion_per_sqrt_distance"]
    target = sqrt(abs(float(anchor["rows"]["A"]["l1"])/float(anchor["rows"]["F"]["l1"])))
    if abs(ratio-target)>1e-13:
        raise ArithmeticError("the filters must have the same frequency and slope")
    return {"laws":terms, "limiting_excursion_ratio":ratio}


def measure(model, anchor, dist, endpoints):
    points = {}
    for arm in "NFA":
        row = anchor["rows"][arm]
        delta = dist if float(row["l1"])*float(row["input_slope"])<0 else -dist
        if dist==abs(endpoints[arm]["offset"]):
            if endpoints[arm]["offset"]!=delta:
                raise ArithmeticError("inconsistent signed input")
            coarse, fine = (endpoints[arm][key] for key in ("coarse","fine"))
        else:
            coarse, fine = (estimate(model,anchor,arm,delta,s) for s in (False,True))
        keys = ("period_seconds","rate_pp","radial","mean_release_shift","release_residual")
        differences = {k:abs(fine[k]-coarse[k]) for k in keys}
        shooting = compare_shot(model, arm, delta, fine)
        spread = max(differences["radial"],shooting["radial"])
        if not (abs(fine["radial"]-1)>10*spread and 0<fine["transverse"]<1 and
                0<fine["radial"] and max(differences.values())<2e-6 and
                fine["boundary_error"]<1e-9 and fine["phase_transport_error"]<1e-8):
            raise ArithmeticError((model,arm,delta,fine,differences))
        points[arm] = {"offset":delta, "fine":fine, "refinement":differences,
                       "shooting":shooting, "log_radial":log(fine["radial"]),
                       "release_per_excursion_squared":fine["mean_release_shift"]/fine["rate_pp"]**2}
    ratio = points["F"]["fine"]["rate_pp"]/points["A"]["fine"]["rate_pp"]
    print(model,dist,"F/A excursion ratio",ratio,flush=True)
    return {"distance":dist, "laws":points, "excursion_ratio":ratio}


def main():
    anchors, cycles = read("coefficients.json"), read("cycles.json")
    report = {}
    for model in ("chen","cortes"):
        anchor = anchors[model]
        data = local(model,anchor)
        endpoints = {r["arm"]:r for r in cycles if r["model"]==model}
        distances = DISTANCES if model=="chen" else (6e-5,)
        data["orbits"] = [measure(model,anchor,d,endpoints) for d in distances]
        report[model] = data
    (HERE/"observables.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
