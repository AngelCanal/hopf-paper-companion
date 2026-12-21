"""Evaluate the exact-tensor family on a frozen descriptive (D,nu) grid."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from family import parameters, coefficients, quadratic_range

OUT=Path(__file__).resolve().parent
A=3.0
DGRID=np.linspace(.5,25.,70)
NUGRID=np.linspace(.1,90.,96)
NEAR_ZERO=1e-10
rows=[]
class_counts={"both_supercritical":0,"both_subcritical":0,"native_super_fixed_sub":0,"native_sub_fixed_super":0}
status_counts={"positive_gain_transverse":0,"positive_gain_nontransverse":0,"positive_gain_reverse_mu":0,"positive_gain_near_zero_l1":0,"gain_ineligible":0}
preserve={"exact_interval":0,"endpoint_absL_plus_absQ_bound":0,"resource_row_norm_bound":0,"exact_interior_sign_flip_with_same_sign_endpoints":0}
all_valid=0
with threadpool_limits(limits=1):
    for D in DGRID:
        for nu in NUGRID:
            p=parameters(A,float(D),float(nu))
            legal=bool(p["w"]>0 and p["g"]>0)
            row={"D":float(D),"nu":float(nu),"X":p["X"],"gain_legal":legal}
            if not legal:
                status_counts["gain_ineligible"]+=1; row["status"]="gain_ineligible"; rows.append(row); continue
            c=coefficients(p)
            row.update({"alpha_prime":c["alpha_prime"],"l1_native":c["l1_native"],"l1_fixed":c["l1_fixed"],"L":c["L"],"Q":c["Q"],"max_noncritical_realpart":-p["h"],"status":"eligible"})
            if abs(c["alpha_prime"])<1e-9:
                row["status"]="nontransverse"; status_counts["positive_gain_nontransverse"]+=1
            elif c["alpha_prime"]<0:
                row["status"]="reverse_mu_crossing"; status_counts["positive_gain_reverse_mu"]+=1
            else:
                status_counts["positive_gain_transverse"]+=1
            if abs(c["l1_native"])<=NEAR_ZERO or abs(c["l1_fixed"])<=NEAR_ZERO:
                row["status"]="near_zero_l1"; status_counts["positive_gain_near_zero_l1"]+=1
            else:
                all_valid+=1
                sn=c["l1_native"]<0; sf=c["l1_fixed"]<0
                label={(True,True):"both_supercritical",(False,False):"both_subcritical",
                       (True,False):"native_super_fixed_sub",(False,True):"native_sub_fixed_super"}[(sn,sf)]
                row["category"]=label; class_counts[label]+=1
                qr=quadratic_range(c["l1_native"],c["L"],c["Q"])
                if qr["preserves_positive_exactly"] or qr["preserves_negative_exactly"]: preserve["exact_interval"]+=1
                if abs(c["L"])+abs(c["Q"])<abs(c["l1_native"]): preserve["endpoint_absL_plus_absQ_bound"]+=1
                if c["bound"]["preserves_by_norm_bound"]: preserve["resource_row_norm_bound"]+=1
                if c["l1_native"]*c["l1_fixed"]>0 and qr["sign_change_exactly"]:
                    preserve["exact_interior_sign_flip_with_same_sign_endpoints"]+=1
                row.update({"theta_min":qr["minimum"],"theta_max":qr["maximum"],"theta_vertex":qr["interior_vertex"][0] if qr["interior_vertex"] else ""})
            rows.append(row)

with (OUT/"phase_grid.csv").open("w",newline="",encoding="utf-8") as f:
    fields=sorted({k for r in rows for k in r})
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

examples=[]
for D,nu,label in [(1.,4.,"D1_preservation_example_X4"),(1.,8.,"D1_reversal_X8"),
                   (1.,20.,"D1_same_sign_X20"),(20.,5.,"D20_preservation_nu5"),
                   (20.,20.,"published_D20_s2000"),(20.,10.,"prior_D20_anchor_X4000"),
                   (1.75,9.05,"nonmonotone_theta_witness_D7_4"),
                   (1.67112720727,9.05,"native_transition_near_root"),
                   (18.825363591,9.05,"fixed_transition_near_root")]:
    p=parameters(A,D,nu); c=coefficients(p); qrange=quadratic_range(c["l1_native"],c["L"],c["Q"])
    examples.append({"label":label,"D":D,"nu":nu,"X":p["X"],"h":p["h"],"w":p["w"],"g":p["g"],
                     "alpha_prime":c["alpha_prime"],"l1_native":c["l1_native"],"l1_fixed":c["l1_fixed"],
                     "L":c["L"],"Q":c["Q"],"decomposition_terms":c["decomposition_terms"],
                     "theta_interval":qrange,"preservation_bound":c["bound"]})
summary={"grid":{"a":A,"D_min":float(DGRID.min()),"D_max":float(DGRID.max()),"D_count":len(DGRID),
                  "nu_min":float(NUGRID.min()),"nu_max":float(NUGRID.max()),"nu_count":len(NUGRID),
                  "points":len(rows),"near_zero_threshold":NEAR_ZERO,"purpose":"descriptive finite grid; not a zero-surface completeness proof"},
         "status_counts":status_counts,"eligible_sign_class_counts":class_counts,
         "preservation_grid_coverage":preserve,"examples":examples,
         "coefficient_order":["direct_delta_C","mean_h11","native_second_harmonic","cross_second_harmonic","quadratic_self_second_harmonic"],
         "theorem_scope":"Exact implicit zero surfaces are defined by the standard B/C-resolvent algorithm in family.py; only D=1 and the fixed-nu slice receive algebraic root-count certificates."}
(OUT/"unified_study_results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k!="examples"},indent=2))
