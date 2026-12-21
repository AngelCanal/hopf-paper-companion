"""Probe local Chen--Miller return edges at mu=.99 and .95, D=10.

Run with: python run_far_hopf_edges.py
All attempted cells and integration or bracket failures are retained.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
import probe_pulse_map as m

OUT = Path(__file__).resolve().parent
rows = []
D = 10.0
for mu in (.99, .95):
    rho = {arm: math.sqrt(-m.alpha_prime * (mu - 1) / (m.omega * m.l1[arm]))
           for arm in m.l1}
    A = m.jac(m.xH, "native", mu)
    B = np.array([m.rH * (1-m.rH), 0.0, 0.0])
    aug = np.zeros((4,4)); aug[:3,:3] = A; aug[:3,3] = B
    gain = float(abs(np.vdot(m.p, expm(aug*D)[:3,3])))
    for arm in ("native", "fixed"):
        row = {"mu":mu,"delta":1-mu,"duration_model_time":D,
               "duration_seconds":D*.01,"arm":arm,"period_model_time":m.period,
               "rho_cubic":rho[arm],"projection_gain_gD":gain,
               "linear_cubic_pulse_amplitude":rho[arm]/gain,
               "status":"pending","sampled_amplitudes":[],"growth_34_brackets":[],
               "growth_56_brackets":[],"failure_reason":""}
        samples=[]
        for c in np.round(np.arange(.25,4.0001,.1),8):
            try:
                dat=m.crossings(arm,mu,D,float(c*rho[arm]/gain))
                samples.append({"c":float(c),"success":bool(dat["success"]),
                    "growth_34":dat.get("growth_34"),"growth_56":dat.get("growth_56"),
                    "positive_crossings":int(len(dat["rs"])),"failure_reason":"" if dat["success"] else
                    f"only {len(dat['rs'])} positive-oriented crossings"})
            except Exception as exc:
                samples.append({"c":float(c),"success":False,"growth_34":None,"growth_56":None,
                    "positive_crossings":0,"failure_reason":f"{type(exc).__name__}: {exc}"})
        row["sampled_amplitudes"]=samples
        def brackets(which):
            result=[]
            for left,right in zip(samples[:-1],samples[1:]):
                if left["success"] and right["success"] and left[which]*right[which]<0:
                    result.append([left["c"],right["c"]])
            return result
        br34,br56=brackets("growth_34"),brackets("growth_56")
        row["growth_34_brackets"]=br34; row["growth_56_brackets"]=br56
        roots34=[]; roots56=[]; tight_roots=[]
        for lo,hi in br34:
            try: roots34.append(float(brentq(lambda c:m.crossings(arm,mu,D,c*rho[arm]/gain)["growth_34"],lo,hi,xtol=2e-8)))
            except Exception as exc: row["failure_reason"] += f" growth34[{lo},{hi}]: {exc};"
        for lo,hi in br56:
            try:
                root=float(brentq(lambda c:m.crossings(arm,mu,D,c*rho[arm]/gain)["growth_56"],lo,hi,xtol=2e-8))
                roots56.append(root)
                tight_roots.append(float(brentq(lambda c:m.crossings(arm,mu,D,c*rho[arm]/gain,
                    rtol=8e-14,atol=8e-16,max_step=m.period/120)["growth_56"],lo,hi,xtol=2e-8)))
            except Exception as exc: row["failure_reason"] += f" growth56[{lo},{hi}]: {exc};"
        row["growth_34_roots_c"]=roots34; row["growth_56_roots_c"]=roots56
        row["tight_growth_56_roots_c"]=tight_roots
        if roots34 or roots56:
            row["status"]="root_found_for_at_least_one_window"
        else:
            row["status"]="no_bracket_in_sampled_valid_amplitudes"
            row["failure_reason"] += "No adjacent valid sampled amplitudes changed sign in either window."
        if roots56:
            c56=roots56[0]; amp=c56*rho[arm]/gain; detail=m.crossings(arm,mu,D,amp)
            row.update({"edge_amplitude_from_5to6":amp,"edge_ratio_to_rho_over_g_5to6":c56,
                "relative_window_sensitivity":abs(roots34[0]-c56)/c56 if roots34 else None,
                "tight_relative_sensitivity":abs(tight_roots[0]-c56)/c56,
                "section_log_growth_at_edge_5to6":detail["growth_56"],
                "section_radii_at_edge":detail["rs"].tolist(),
                "sections_model_time":detail["ts"].tolist(),
                "pulse_offset_modal_amplitude":float(abs(np.vdot(m.p,detail["x0"]-m.xH)))})
        if roots34:
            c34=roots34[0]
            row.update({"edge_amplitude_from_3to4":c34*rho[arm]/gain,
                "edge_ratio_to_rho_over_g_3to4":c34})
        rows.append(row)

payload={"source":"Chen-Miller published ON Hopf, same positive rectangular pulse and section method as boundary_edges.csv",
 "purpose":"small further-from-Hopf probe; a failed bracket is unresolved and does not imply absence of a local edge",
 "mu_values":[.99,.95],"duration_model_time":D,"duration_seconds":D*.01,
 "section_windows":"log radial increment from crossings 3->4 and 5->6",
 "solver":"DOP853, rtol=3e-12, atol=3e-14; tight check rtol=8e-14, atol=8e-16, max_step=period/120",
 "uniqueness_claim":False,"rows":rows}
(OUT/"far_hopf_edges.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
with (OUT/"far_hopf_edges.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for row in rows:
    print(row["mu"],row["arm"],row["status"],row.get("edge_amplitude_from_5to6"),row["failure_reason"])
