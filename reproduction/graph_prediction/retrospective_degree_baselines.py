"""Recompute degree-only baselines from the 48 graph endpoints at 20% heterogeneity.

Run from the paper folder with Python 3.10+:
    python reproduction/graph_prediction/retrospective_degree_baselines.py

This derives a one-row-per-graph CSV from the retained full prediction JSON,
then reports degree-only eligibility and multiclass majority baselines. These
are descriptive baselines fitted and scored on the same 48 outcomes, not
prospective predictors.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = json.loads((HERE / "graph_prediction_results.json").read_text(encoding="utf-8"))
rows = source["prediction_rows"]
if len(rows) != 48:
    raise ValueError(f"Expected 48 graph outcomes, found {len(rows)}")

classes = ("preempted", "eligible_same_sign", "eligible_reversal")
truth_by_degree: dict[int, Counter] = defaultdict(Counter)
eligibility_by_degree: dict[int, Counter] = defaultdict(Counter)
topology_counts: Counter = Counter()
for row in rows:
    truth = row["target_class"]
    if truth not in classes:
        raise ValueError(f"Unexpected or unresolved class in retrospective baseline: {truth}")
    degree = int(row["degree"])
    truth_by_degree[degree][truth] += 1
    eligibility_by_degree[degree]["eligible" if row["target_eligible"] else "preempted"] += 1
    topology_counts[(degree, row["topology"], truth)] += 1

# A rule learned from these same data: each degree receives its modal binary
# eligibility label and modal multiclass outcome (ties broken alphabetically).
degree_prediction = {}
for degree in sorted(truth_by_degree):
    bcounts = eligibility_by_degree[degree]
    ccounts = truth_by_degree[degree]
    degree_prediction[degree] = {
        "eligibility": sorted(bcounts, key=lambda x: (-bcounts[x], x))[0],
        "multiclass": sorted(ccounts, key=lambda x: (-ccounts[x], x))[0],
    }

output_rows = []
for row in rows:
    degree = int(row["degree"])
    pred = degree_prediction[degree]
    pred_eligible = pred["eligibility"] == "eligible"
    output_rows.append({
        "cell_index": row["cell_index"],
        "graph_index": row["graph_index"],
        "seed": row["seed"],
        "degree": degree,
        "topology": row["topology"],
        "actual_class": row["target_class"],
        "actual_eligible": row["target_eligible"],
        "actual_reversal": row["target_reversal"],
        "degree_only_eligibility_prediction": pred["eligibility"],
        "degree_only_eligibility_correct": pred_eligible == bool(row["target_eligible"]),
        "degree_only_multiclass_prediction": pred["multiclass"],
        "degree_only_multiclass_correct": pred["multiclass"] == row["target_class"],
        "spectral_secant_multiclass_prediction": row["spectral_secant_class_prediction"],
        "spectral_secant_correct": row["spectral_secant_class_prediction"] == row["target_class"],
    })

def binary_counts(predict_eligible: bool):
    truth = "eligible" if predict_eligible else "preempted"
    return sum((r["actual_eligible"] is (truth == "eligible")) for r in output_rows)

summary = {
    "source": "graph_prediction_results.json prediction_rows (48 graph-level outcomes at e=.20)",
    "scope": "retrospective resubstitution baselines; not prospective prediction",
    "topology_by_actual_class": {
        f"degree{d}_{topology}": {c: topology_counts[(d, topology, c)] for c in classes}
        for d, topology in ((2, "symmetric"), (2, "directed"), (4, "symmetric"), (4, "directed"))
    },
    "degree_only_eligibility": {
        "rule": "modal eligibility outcome within each degree, estimated and scored on the same 48 outcomes",
        "prediction_by_degree": {str(d): degree_prediction[d]["eligibility"] for d in degree_prediction},
        "correct": sum(r["degree_only_eligibility_correct"] for r in output_rows),
        "n": 48,
        "accuracy": sum(r["degree_only_eligibility_correct"] for r in output_rows) / 48,
        "confusion_actual_rows_predicted_columns": {
            truth: {pred: sum((r["actual_eligible"] == (truth == "eligible")) and
                              (r["degree_only_eligibility_prediction"] == pred)
                              for r in output_rows) for pred in ("preempted", "eligible")}
            for truth in ("preempted", "eligible")
        },
    },
    "degree_only_multiclass": {
        "rule": "modal outcome class within each degree, estimated and scored on the same 48 outcomes",
        "prediction_by_degree": {str(d): degree_prediction[d]["multiclass"] for d in degree_prediction},
        "correct": sum(r["degree_only_multiclass_correct"] for r in output_rows),
        "n": 48,
        "accuracy": sum(r["degree_only_multiclass_correct"] for r in output_rows) / 48,
        "comparison_spectral_secant_correct": sum(r["spectral_secant_correct"] for r in output_rows),
        "comparison_spectral_secant_n": 48,
    },
    "actual_overall_class_counts": dict(Counter(r["actual_class"] for r in output_rows)),
}

with (HERE / "retrospective_degree_baselines_48.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
    writer.writeheader()
    writer.writerows(output_rows)
(HERE / "retrospective_degree_baselines_48.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
