"""Prospective model-only pulse check at a duration absent from edge tables.

Run from the paper folder with Python 3.10+ and SciPy:
    python reproduction/pulse_boundary/prospective_model_pulse.py

The protocol is fixed in source: mu=.999, D=7.5 model units (75 ms), common
ON equilibrium, the model-only cubic-radius/linear-projection amplitude
estimator, and 5-to-6 positively oriented section-return growth. This runner
does not read or fit any local-edge CSV/JSON.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import probe_pulse_map as model

OUT = Path(__file__).resolve().parent
MU = 0.999
DURATION = 7.5
FACTORS = (0.8, 1.0, 1.25)
RTOL = 3e-12
ATOL = 3e-14

# Model-only estimator from the shared Hopf data and linear pulse response.
alpha_prime = model.alpha_prime
omega = model.omega
rho = {arm: math.sqrt(-alpha_prime * (MU - 1) / (omega * model.l1[arm]))
       for arm in ("native", "fixed")}
A = model.jac(model.xH, "native", MU)
B = np.array([model.rH * (1 - model.rH), 0.0, 0.0])
aug = np.zeros((4, 4))
aug[:3, :3] = A
aug[:3, 3] = B
v_D = expm(aug * DURATION)[:3, 3]
g_D = abs(np.vdot(model.p, v_D))
predicted_edges = {arm: rho[arm] / g_D for arm in rho}
center_amplitude = math.sqrt(predicted_edges["native"] * predicted_edges["fixed"])
amplitude_design = [
    ("between_predicted_edges_low", 0.8 * center_amplitude, 0.8),
    ("between_predicted_edges_center", center_amplitude, 1.0),
    ("between_predicted_edges_high", 1.25 * center_amplitude, 1.25),
    ("below_both_control", 0.8 * min(predicted_edges.values()), None),
    ("above_both_control", 1.25 * max(predicted_edges.values()), None),
]

rows = []
for design_label, amplitude, factor in amplitude_design:
    for arm in ("native", "fixed"):
        measured = model.crossings(arm, MU, DURATION, amplitude, n=6,
                                   rtol=RTOL, atol=ATOL,
                                   max_step=model.period / 80)
        if measured.get("success"):
            growth = float(measured["growth_56"])
            observed = "outward" if growth > 0 else "inward" if growth < 0 else "neutral"
        else:
            growth = None
            observed = "failure_fewer_than_six_crossings"
        projected_radius = g_D * amplitude
        predicted_drift = alpha_prime * (MU - 1) + omega * model.l1[arm] * projected_radius**2
        predicted = "outward" if predicted_drift > 0 else "inward" if predicted_drift < 0 else "neutral"
        rows.append({
            "arm": arm,
            "amplitude_design": design_label,
            "design_status": ("exploratory_control_added_after_primary"
                              if design_label.endswith("_control")
                              else "primary_prespecified_before_trajectories"),
            "factor_of_geometric_mean_estimate": factor,
            "mu": MU,
            "duration_model_time": DURATION,
            "duration_ms": DURATION * 10,
            "pulse_amplitude": amplitude,
            "model_only_estimated_edge_native": predicted_edges["native"],
            "model_only_estimated_edge_fixed": predicted_edges["fixed"],
            "linear_projection_gain": g_D,
            "predicted_hopf_radius": rho[arm],
            "predicted_radial_drift_sign": predicted,
            "observed_5_to_6_log_radial_growth": growth,
            "observed_radial_direction": observed,
            "section_crossings": int(len(measured.get("rs", []))),
            "integration_success": bool(measured.get("success")),
            "solver_rtol": RTOL,
            "solver_atol": ATOL,
        })

result = {
    "status": "completed",
    "protocol": {
        "selection": "the estimator and three primary between-estimate amplitudes were fixed before trajectories; no test-duration edge outcome was used",
        "test_duration_model_time": DURATION,
        "test_duration_ms": DURATION * 10,
        "prior_edge_calibration_durations_model_time": [2.5, 5.0, 10.0, 20.0],
        "unfolding_mu": MU,
        "primary_amplitudes": "three levels fixed before trajectories: 0.8/1.0/1.25 times the geometric mean between predicted edges",
        "exploratory_controls": "below-both and above-both amplitudes were added after observing the three primary outcomes",
        "estimator": "rho_j=sqrt(-alpha_prime*(mu-1)/(omega*l1_j)); Ahat_j=rho_j/|p* v_D|; v_D is the shared linear response to a rectangular input over D",
        "primary_outcome": "log radial growth from positively oriented Poincare section crossing 5 to crossing 6 after pulse offset",
        "section": "Im[p^*(x-x_H)]=0 with positive section velocity; radius |p^*(x-x_H)|",
        "integrator": "DOP853, rtol=3e-12, atol=3e-14, max_step=Hopf_period/80",
        "arms_and_amplitudes": len(rows),
        "controls": "two separately labeled controls; exploratory levels added after primary outcomes",
        "long_horizon_endpoint_fate": "not measured; this check targets local radial direction only",
    },
    "model_only_estimates": {"rho": rho, "projection_gain": g_D, "predicted_edge_amplitudes": predicted_edges,
                             "common_geometric_mean_amplitude": center_amplitude},
    "outcomes": rows,
    "interpretation": "The predicted sign pattern and every mismatch/failure are retained below. This tests local radial predictions of the specified model; it does not validate biological relevance or identify a global basin boundary.",
}
(OUT / "prospective_model_pulse.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
with (OUT / "prospective_model_pulse.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(json.dumps(result, indent=2))
