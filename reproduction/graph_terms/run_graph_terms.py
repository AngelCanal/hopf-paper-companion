"""Decompose Proposition 1 across eligible frozen 24-node heterogeneous graphs.

Reads only the frozen graph_prediction artifacts and existing continuation_core tensor
operators. Writes reproducible row-level CSV, aggregate JSON, and a short report here.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
GRAPH = HERE.parent / "graph_prediction"
sys.path.insert(0, str(GRAPH))
import continuation_core as core  # existing Jacobian/tensor operators
import run_graph_prediction as study  # existing parameter reconstruction

ARCH = np.load(GRAPH / "new_modal_archive.npz")
DRAWS = np.load(GRAPH / "frozen_graph_draws.npz")
RESULTS = json.loads((GRAPH / "graph_prediction_results.json").read_text(encoding="utf-8"))
RAW = RESULTS["raw_rows"]
# At epsilon=.20 the stored analysis marks eligible rows as valid_reversal or
# valid_same_sign. The 21 unstable-spectrum rows are preempted before a stable Hopf.
ELIGIBLE = {(int(r["cell_index"]), int(r["graph_index"])): r for r in RAW
            if np.isclose(r["e"], .20) and r["status"] in ("valid_reversal", "valid_same_sign")}


def modal_map():
    out = {}
    for i, row in enumerate(ARCH["condition_ids"]):
        ci, gi, seed, e = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        if np.isclose(e, .20):
            out[(ci, gi)] = (seed, ARCH["eigenvalues"][i], ARCH["right_q"][i],
                             ARCH["left_p"][i], ARCH["mu"][i], ARCH["tracked_lambda"][i])
    return out


def as_num(z):
    return float(np.real(z))


def main():
    modals = modal_map()
    if len(ELIGIBLE) != 27:
        raise AssertionError(f"Expected 27 stored eligible endpoints, found {len(ELIGIBLE)}")
    rows = []
    max_closure = 0.0
    for (ci, gi), stored in sorted(ELIGIBLE.items()):
        seed, eigs, q, pleft, mu, lam_pair = modals[(ci, gi)]
        if seed != int(stored["seed"]):
            raise AssertionError("modal archive seed does not match stored endpoint row")
        draw = {name: DRAWS[f"c{ci}_g{gi}_{name}"] for name in
                ("P", "xi_EE", "xi_IE", "xi_EI", "h_E", "h_I", "h_rec", "h_kappa")}
        pmodel = study.parameters(draw, .20)
        J = core.jacobian(pmodel, float(mu))
        omega = float(lam_pair[1])
        lam = complex(float(lam_pair[0]), omega)
        bn, bf, dc = core.tensor_actions(pmodel, float(mu), J)
        dB = lambda x, y: bf(x, y) - bn(x, y)
        eye = np.eye(J.shape[0], dtype=complex)
        # Proposition 1 vector terms in manuscript order.
        R0_Bqqbar = np.linalg.solve(J.astype(complex), bn(q, np.conj(q)))
        R2_dBqq = np.linalg.solve(2j*omega*eye-J, dB(q, q))
        R2_BNqq = np.linalg.solve(2j*omega*eye-J, bn(q, q))
        vterms = [
            dc(q, q, np.conj(q)),
            -2*dB(q, R0_Bqqbar),
            bn(np.conj(q), R2_dBqq),
            dB(np.conj(q), R2_BNqq),
            dB(np.conj(q), R2_dBqq),
        ]
        term_names = ["deltaC_direct", "mean_resolvent", "second_harmonic_BN_left",
                      "second_harmonic_deltaB_left", "second_harmonic_deltaB_self"]
        vals = [as_num(np.dot(pleft, v)/(2*omega)) for v in vterms]
        # Stored endpoint coefficients are independently recomputed from actual B/C actions.
        endpoint = core.l1_coefficients(J, lam, q, bn, bf, dc)
        delta_stored = float(stored["l1_fixed"] - stored["l1_native"])
        delta_terms = float(sum(vals))
        closure = delta_terms - delta_stored
        max_closure = max(max_closure, abs(closure))
        row = {
            "cell_index": ci, "graph_index": gi, "seed": seed,
            "degree": int(stored["degree"]), "topology": stored["topology"],
            "epsilon": .20, "mu_H": float(mu), "omega": omega,
            "status": stored["status"], "eligible": True,
            "l1_native_stored": float(stored["l1_native"]),
            "l1_fixed_stored": float(stored["l1_fixed"]),
            "l1_native_recomputed": float(endpoint["l1_native"]),
            "l1_fixed_recomputed": float(endpoint["l1_fixed"]),
            "delta_l1_stored": delta_stored,
            **{name: val for name, val in zip(term_names, vals)},
            "delta_l1_terms_sum": delta_terms,
            "closure_error": closure,
            "max_noncritical_realpart": float(stored["max_noncritical_realpart"]),
            "crossing_slope": float(stored["crossing_slope"]),
            "left_condition_norm": float(stored["left_condition_norm"]),
        }
        if max(abs(endpoint["l1_native"]-stored["l1_native"]),
               abs(endpoint["l1_fixed"]-stored["l1_fixed"]), abs(closure)) > 2e-8:
            raise AssertionError(f"stored endpoint closure failed for {(ci,gi)}: {row}")
        rows.append(row)

    fields = list(rows[0])
    with (HERE / "proposition1_terms_eligible.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    terms = ["deltaC_direct", "mean_resolvent", "second_harmonic_BN_left",
             "second_harmonic_deltaB_left", "second_harmonic_deltaB_self"]
    by_cell = {}
    for ci in range(4):
        rr = [r for r in rows if r["cell_index"] == ci]
        label = f"degree{rr[0]['degree']}_{rr[0]['topology']}"
        by_cell[label] = {"n": len(rr), "reversals": sum(r["status"] == "valid_reversal" for r in rr),
          "same_sign": sum(r["status"] == "valid_same_sign" for r in rr),
          "term_mean": {t: float(np.mean([r[t] for r in rr])) for t in terms},
          "term_median": {t: float(np.median([r[t] for r in rr])) for t in terms},
          "term_mean_abs": {t: float(np.mean([abs(r[t]) for r in rr])) for t in terms},
          "mean_delta_l1": float(np.mean([r["delta_l1_stored"] for r in rr])),
          "mean_native_l1": float(np.mean([r["l1_native_stored"] for r in rr])),
          "mean_fixed_l1": float(np.mean([r["l1_fixed_stored"] for r in rr]))}
    # Outcome-stratified summaries diagnose whether the shift terms themselves
    # distinguish reversals, or whether the native endpoint lies on the other
    # side of a similar signed shift.
    by_cell_and_outcome = {}
    for ci in range(4):
        rr_cell = [r for r in rows if r["cell_index"] == ci]
        label = f"degree{rr_cell[0]['degree']}_{rr_cell[0]['topology']}"
        by_cell_and_outcome[label] = {}
        for outcome in ("valid_reversal", "valid_same_sign"):
            rr = [r for r in rr_cell if r["status"] == outcome]
            if not rr:
                continue
            by_cell_and_outcome[label][outcome] = {
              "n": len(rr),
              "term_mean": {t: float(np.mean([r[t] for r in rr])) for t in terms},
              "term_mean_abs": {t: float(np.mean([abs(r[t]) for r in rr])) for t in terms},
              "mean_delta_l1": float(np.mean([r["delta_l1_stored"] for r in rr])),
              "mean_native_l1": float(np.mean([r["l1_native_stored"] for r in rr])),
              "mean_fixed_l1": float(np.mean([r["l1_fixed_stored"] for r in rr])),
              "mean_native_margin_abs": float(np.mean([abs(r["l1_native_stored"]) for r in rr]))}
    aggregate = {
      "scope": "All stored eligible 24-node heterogeneous graphs at epsilon=.20; 48-graph factorial design.",
      "eligible_n": len(rows), "reversal_n": sum(r["status"] == "valid_reversal" for r in rows),
      "same_sign_n": sum(r["status"] == "valid_same_sign" for r in rows),
      "preempted_n": 21,
      "preemption_note": "21/48 have unstable noncritical spectrum at the common Hopf; Proposition 1 term diagnosis is conditional on eligible stable Hopf endpoints.",
      "term_names": terms,
      "overall_term_mean": {t: float(np.mean([r[t] for r in rows])) for t in terms},
      "overall_term_median": {t: float(np.median([r[t] for r in rows])) for t in terms},
      "overall_term_mean_abs": {t: float(np.mean([abs(r[t]) for r in rows])) for t in terms},
      "overall_delta_l1_mean": float(np.mean([r["delta_l1_stored"] for r in rows])),
      "overall_delta_l1_median": float(np.median([r["delta_l1_stored"] for r in rows])),
      "maximum_absolute_closure_error": max_closure,
      "by_cell": by_cell,
      "by_cell_and_outcome": by_cell_and_outcome,
      "normalization": "Unit Euclidean q and transpose-left p with p^T q=1; each term is Re(p^T term)/(2 omega).",
      "caveat": "Exploratory retrospective decomposition of this designed frozen cohort, not a held-out prediction test or prevalence estimate. Signed means can cancel across graphs; inspect per-graph CSV and mean absolute terms."
    }
    (HERE / "proposition1_terms_summary.json").write_text(json.dumps(aggregate, indent=2)+"\n", encoding="utf-8")
    report = ["# Proposition 1 terms across eligible heterogeneous graphs", "",
      "The decomposition uses the 27 of 48 frozen 24-node (72-state) graphs whose 20% heterogeneous endpoint has a simple common Hopf pair, positive crossing slope, and stable noncritical spectrum. The remaining 21 are spectrally preempted; they are excluded from this nonlinear term diagnosis because no stable Hopf onset is present.", "",
      "The signed terms below sum to the endpoint shift `l1_fixed - l1_native`. The mean column can conceal cancellation; the mean-absolute column gives a scale comparison. `second_harmonic_BN_left`, `second_harmonic_deltaB_left`, and `second_harmonic_deltaB_self` are three separate terms from expanding the second-harmonic resolvent contribution.", "",
      "| Cohort | n (reversal / same sign) | ΔC direct mean / mean abs | Mean resolvent mean / mean abs | 2ω BN-left mean / mean abs | 2ω ΔB-left mean / mean abs | 2ω ΔB-self mean / mean abs | mean Δl1 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, x in by_cell.items():
        v = x["term_mean"]; a = x["term_mean_abs"]
        report.append(f"| {label} | {x['n']} ({x['reversals']} / {x['same_sign']}) | {v[terms[0]]:.3g} / {a[terms[0]]:.3g} | {v[terms[1]]:.3g} / {a[terms[1]]:.3g} | {v[terms[2]]:.3g} / {a[terms[2]]:.3g} | {v[terms[3]]:.3g} / {a[terms[3]]:.3g} | {v[terms[4]]:.3g} / {a[terms[4]]:.3g} | {x['mean_delta_l1']:.3g} |")
    report += ["", "## Outcome-stratified check", "", "Reversals require the positive net correction to carry a negative native coefficient across zero. The rows below compare mean native, fixed, and correction coefficients within each degree/topology cell. They are descriptive and the degree-2 eligible counts are very small.", "", "| Cohort / outcome | n | mean native l1 | mean fixed l1 | mean Δl1 | mean |native l1| |", "|---|---:|---:|---:|---:|---:|"]
    for label, groups in by_cell_and_outcome.items():
        for outcome, x in groups.items():
            report.append(f"| {label} / {outcome.removeprefix('valid_')} | {x['n']} | {x['mean_native_l1']:.3g} | {x['mean_fixed_l1']:.3g} | {x['mean_delta_l1']:.3g} | {x['mean_native_margin_abs']:.3g} |")
    report += ["", "The aggregate term signature does not by itself explain the symmetric-versus-directed reversal-frequency gap: in the eligible degree-4 cells, the signed mean Δl1 is similar (0.000786 symmetric, 0.000717 directed), as are the individual term means. The separation is in the native endpoint's location/sign relative to this correction and the resulting zero crossing, not a large topology-specific change in a single Proposition 1 term. This is retrospective explanation, not a graph-level reversal predictor."]
    report += ["", f"Pooled signed mean (mean absolute value): " + "; ".join(f"{t} {aggregate['overall_term_mean'][t]:.4g} ({aggregate['overall_term_mean_abs'][t]:.4g})" for t in terms) + f". Maximum endpoint closure error: {max_closure:.3g}.", "",
      "This is a retrospective mechanistic accounting. The fixed graph cohort and modal archive already identify which graphs reverse; the decomposition does not predict reversal in a new graph. The 21/48 preemptions are a Jacobian-level spectral outcome, distinct from the 16 eligible same-sign outcomes, which are nonlinear criticality outcomes.", "",
      "See `proposition1_terms_eligible.csv` for each graph and `proposition1_terms_summary.json` for full precision and cohort splits. Reproduce with `python run_graph_terms.py` from this folder."]
    (HERE / "proposition1_terms_report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in aggregate.items() if k not in ("by_cell",)}, indent=2))

if __name__ == "__main__": main()
