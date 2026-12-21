"""Check selected numerical and exact results reported in the manuscript."""

from collections import Counter
from decimal import Decimal, localcontext
import csv
from fractions import Fraction
import json
import math


def read_result(root, name):
    return json.loads((root / "reproduction" / name).read_text(encoding="utf-8"))


def expect(label, observed, expected, *, tolerance=None):
    matches = (
        observed == expected
        if tolerance is None
        else math.isclose(float(observed), expected, rel_tol=0, abs_tol=tolerance)
    )
    if not matches:
        raise ValueError(f"{label}: expected {expected!r}, obtained {observed!r}")


def check_three_clocks(root):
    comparison = read_result(root, "affine_families/availability_clock_comparison.json")
    clocks = comparison["logistic_case_a2_D1_X1"]["clocks"]
    for arm, exact in zip(("native", "reciprocal_fixed", "availability_fixed"),
                          ("-194/1485", "14/135", "2371/5940")):
        expect(f"{arm} logistic coefficient", clocks[arm]["l1_tensor_evaluation"],
               float(Fraction(exact)), tolerance=1e-10)
        expect(f"{arm} logistic Jacobian difference", clocks[arm]["jacobian_max_abs_difference"],
               0, tolerance=1e-12)
    certificate = read_result(root, "generalized_hopf/exact_l2_sign.json")
    expect("Exact quintic sign", certificate["sign"], "negative")


def check_anchors(root):
    chen = read_result(root, "open_loop/chen_miller_hopf/availability_and_sensitivity.json")["primary_w40"]
    roots = read_result(root, "cortes_tm_clock_factorial/availability/availability_results.json")["roots"]
    high_rate = max(roots, key=lambda row: row["E_Hz"])
    chen_coefficients = chen["l1"]
    cortes_coefficients = high_rate["l1_invariant_under_uniform_time_rescaling"]
    for name, result, values in (
        ("Chen–Miller", [chen_coefficients[key]["l1"] for key in ("native", "reciprocal", "availability")],
         (1.20406925, 0.21293159, -1.86468360)),
        ("Cortés high-rate", [cortes_coefficients[key] for key in ("N", "F", "A")],
         (0.001345539, 0.000840893, -0.001736906)),
    ):
        for arm, actual, expected in zip(("N", "F", "A"), result, values):
            expect(f"{name} {arm} coefficient", actual, expected, tolerance=1e-7)
        print(f"{name} l1 (N, F, A) = {', '.join(f'{value:+.9g}' for value in result)}")


def check_theory(root):
    check_three_clocks(root)
    long_recovery = read_result(root, "affine_families/D20/d20_classification.json")
    isolation = long_recovery["criticality_root_isolation"]
    expect("D=20 reciprocal Sturm bracket", isolation["fixed_clock"]["interval"], [903, 904])
    expect("D=20 native Sturm bracket", isolation["native"]["interval"], [7795, 7796])
    retuned = read_result(root, "unified_clock_family/transition_slice_exact.json")
    shifted = read_result(root, "audit/slices.json")
    for arm in "NF":
        long = shifted["long_recovery"][arm]
        family = shifted["transition"][arm]
        expect(f"D=20 {arm} numerator", long["numerator_signs"], "+"*8+"-")
        expect(f"D=20 {arm} denominator", long["denominator_signs"], "+"*9)
        expect(f"Transition {arm} numerator", family["numerator_signs"],
               "-"*6+"+"*10 if arm=="N" else "+"*15+"-")
        expect(f"Transition {arm} denominator", family["denominator_signs"], "+"*15)
        key = "native" if arm=="N" else "fixed"
        sturm = retuned[key+"_roots_D_1_20"]["isolating_intervals"][0]
        lo, hi = map(Fraction,family["bracket"])
        expect(f"Independent {arm} root brackets", lo < Fraction(sturm["lo"]) <
               Fraction(sturm["hi"]) < hi, True)
    for clock in ("native", "fixed"):
        expect(f"Retuned {clock} root count", retuned[f"{clock}_roots_D_1_20"]["count_1_20"], 1)
    coverage = read_result(root, "unified_clock_family/unified_study_results.json")["preservation_grid_coverage"]
    expect("Grid points passing the interval test", coverage["exact_interval"], 3585)
    expect("Grid points passing the coefficient bound", coverage["endpoint_absL_plus_absQ_bound"], 990)
    normal_form = read_result(root, "generalized_hopf/results.json")
    expect("Generalized Hopf l2", normal_form["kuznetsov_l2_Re_G32_over_12omega"],
           -0.036773475785, tolerance=1e-10)


def check_graph_counts(root):
    graph_data = read_result(root, "graph_prediction/graph_prediction_results.json")
    counts = Counter(row["target_class"] for row in graph_data["prediction_rows"])
    expect("Factorial endpoint classes", counts,
           {"eligible_reversal": 11, "eligible_same_sign": 16, "preempted": 21})
    confusion = graph_data["predictor_confusion"]["secant"]
    expect("Sign-only secant TP, FP, TN, FN", [confusion[k] for k in ("TP", "FP", "TN", "FN")],
           [10, 13, 3, 1])
    rows = graph_data["prediction_rows"]
    # The binary diagnostic is conditional on actual endpoint eligibility.
    # Only the three-class rule uses the predicted margin and can abstain.
    binary = Counter()
    full_on_eligible = Counter()
    for row in rows:
        native, fixed = row["secant_native_prediction"], row["secant_fixed_prediction"]
        opposite = native * fixed < 0
        expect("Signs of extrapolated coefficients", row["secant_reversal_prediction"], opposite)
        # The archived manifest lists the last two tests in the opposite order.
        # Verify that this cannot change any of the reported secant decisions.
        expect("No competing abstention and pre-emption",
               row["spectral_margin_secant_prediction"] <= 0 and
               min(abs(native), abs(fixed)) <= 1e-5, False)
        if not row["support_ok_at_0_and_010"]:
            label = "unresolved"
        elif row["spectral_margin_secant_prediction"] <= 0:
            label = "preempted"
        elif min(abs(native), abs(fixed)) <= 1e-5:
            label = "unresolved"
        else:
            label = "eligible_reversal" if opposite else "eligible_same_sign"
        expect("Three-class secant decision", row["spectral_secant_class_prediction"], label)
        if row["target_eligible"]:
            binary[row["target_reversal"], opposite] += 1
            full_on_eligible[row["target_class"], label] += 1
    expect("Sign-only decisions on eligible graphs", binary,
           {(True, True): 10, (True, False): 1, (False, True): 13, (False, False): 3})
    expect("Three-class decisions on eligible graphs", full_on_eligible, {
        ("eligible_reversal", "eligible_reversal"): 9,
        ("eligible_reversal", "unresolved"): 1,
        ("eligible_reversal", "preempted"): 1,
        ("eligible_same_sign", "eligible_reversal"): 13,
        ("eligible_same_sign", "eligible_same_sign"): 3,
    })
    expect("Correct margin classifications", sum(
        (r["spectral_margin_secant_prediction"] > 0) == r["target_eligible"] for r in rows), 46)
    expect("Correct multiclass secant calls", sum(
        r["target_class"] == r["spectral_secant_class_prediction"] for r in rows), 32)
    expect("Multiclass abstentions", sum(
        r["spectral_secant_class_prediction"] == "unresolved" for r in rows), 1)
    baseline = read_result(root, "graph_prediction/retrospective_degree_baselines_48.json")
    expect("Degree eligibility", baseline["degree_only_eligibility"]["correct"], 45)
    expect("Degree multiclass", baseline["degree_only_multiclass"]["correct"], 36)
    print("Three-class secant: 32/48 correct overall, 12/27 correct on eligible graphs (9/11 reversals).")
    print("Sign-only secant given eligibility: 13/27 correct (10/11 reversals).")


def check_graphs(root):
    check_graph_counts(root)
    terms = read_result(root, "graph_terms/proposition1_terms_summary.json")
    expect("Number of eligible graph decompositions", terms["eligible_n"], 27)
    expect("Lyapunov term decomposition closure", terms["maximum_absolute_closure_error"],
           0, tolerance=1e-10)


def check_intervals(root, estimates):
    enclosures = read_result(root, "audit/intervals.json")
    with localcontext() as context:
        context.prec = 90
        for model in ("chen", "cortes"):
            cert, d = enclosures[model], estimates[model]
            lo, hi = map(Decimal, cert["bracket"])
            expect(model + " native root bracket", lo < Decimal(d["state"][0]) < hi, True)
            ends = [list(map(Decimal, x)) for x in cert["endpoint_residuals"]]
            expect(model + " endpoint signs", any(aa[1] < 0 < bb[0] for aa, bb in (ends, ends[::-1])), True)
            for arm in "NFA":
                point = d["rows"][arm]
                compare = {k: d[k] for k in ("source", "omega", "k", "transverse", "projection")}
                compare.update({k: point[k] for k in ("input_slope", "l1")})
                compare.update(zip(("cubic", "mean", "harmonic"), point["terms"], strict=True))
                for key in (*compare, "source_derivative", "hopf_derivative"):
                    l, u = map(Decimal, cert[arm][key])
                    label = f"{model} {arm} {key}"
                    expect(label+" sign resolved", l*u > 0 and 0 <= u-l < Decimal("2e-24"), True)
                    if key in compare:
                        expect(label+" independent estimate enclosed", l <= Decimal(compare[key]) <= u, True)
    print("Both root brackets and all six rational interval checks passed.")


def check_shot(label, shot, orbit, errors, mesh_change):
    """Recompute discrepancies from the two raw solutions, including F."""
    for key, tol in (("period_seconds", 1e-10), ("rate_pp", 1e-7), ("radial", 1e-10),
                     ("transverse", 1e-10), ("mean_release_shift", 1e-10)):
        discrepancy = abs(shot[key] - orbit[key])
        expect(label+" recorded difference in "+key, errors[key], discrepancy, tolerance=1e-17)
        expect(label+" shooting agreement for "+key, discrepancy < tol, True)
    spread = max(mesh_change, errors["radial"])
    expect(label+" resolved multiplier", abs(orbit["radial"] - 1) > 10 * spread, True)
    return spread


def shooting_results(root):
    data = read_result(root, "audit/shooting.json")
    index = {(r["model"], r["arm"], r["offset"]): r for r in data}
    expected = {(model, arm, -d if arm == "A" else d) for model, grid in (
        ("chen", (1e-5, 4e-5, 1e-4, 2e-4, 4e-4, 6e-4)), ("cortes", (6e-5,)))
        for arm in "NFA" for d in grid}
    expect("Shooting count", len(data), 21)
    expect("Shooting input grid", set(index), expected)
    anchors = read_result(root, "audit/coefficients.json")
    for (model, arm, offset), shot in index.items():
        label = f"{model} {arm} {offset}"
        expect(label+" shooting input", shot["current"],
               float(anchors[model]["source"]) + offset, tolerance=1e-12)
        rate, c, h = shot["initial_state"]
        expect(label+" section state", rate > 0 and 0 < c < 1 and h > 1 and
               (model != "chen" or rate < 1), True)
        expect(label+" closure", 0 <= shot["closure"] < 1e-11 and
               0 <= shot["scaled_closure"] < 1e-11 and shot["phase_transport_error"] < 1e-9, True)
        expect(label+" nontrivial shot", shot["rate_pp"] > 1e-3 and shot["period_seconds"] > 0, True)
        expect(label+" shooting stability", (shot["radial"]-1)*offset > 0 and
               0 < shot["transverse"] < 1, True)
    return index


def check_audit(root):
    results = read_result(root, "audit/coefficients.json")
    check_intervals(root, results)
    pair = read_result(root, "audit/unequal_inputs.json")
    expect("Two-node weights", [list(map(float, r)) for r in pair["P"]],
           [[.50, .51], [.49, .50]])
    expect("Original calibration", pair["k"], float(results["chen"]["k"]), tolerance=1e-14)
    expect("Common two-node crossing", pair["input"], -.07015197, tolerance=5e-9)
    for r, value in zip(pair["rates"], (.60428022, .57799436), strict=True):
        expect("Two-node equilibrium rate", r, value, tolerance=5e-9)
    expect("Filter input slope", pair["slope"], -.13106788, tolerance=5e-9)
    expect("Remaining four modes", pair["other_mode_margin"], .18800759, tolerance=5e-9)
    expect("Native mode at filter crossing", pair["native_max_real_part"], 5.15785e-5,
           tolerance=5e-11)
    expect("Native Jacobian differs", float(pair["native_jacobian_difference_inf"])>1e-3, True)
    for law, value in (("F", .10693660), ("A", -.93202988)):
        expect("Unequal inputs "+law, pair[law]["l1"], value, tolerance=5e-9)
        expect(law+" Jacobian", float(pair[law]["jacobian_difference_inf"])<1e-30, True)
    cycles = read_result(root, "audit/cycles.json")
    shots = shooting_results(root)
    expect("Collocation coverage", sorted((r["model"], r["arm"]) for r in cycles),
           [(m, a) for m in ["chen", "cortes"] for a in "AFN"])
    for model, slopes, signs, projection in (
        ("chen", (-.17210796924568, -.13112950915505), (1.20406925338, .21293159168, -1.86468360382), .00153905930),
        ("cortes", (-7.62920195544, -6.42513642838), (.001345538713, .000840892861, -.001736906306), .00001012444535),
    ):
        d = results[model]
        expect(model+" coordinate projection", d["projection"], projection, tolerance=2e-11)
        expect(model+" direct filter test", [float(t["l1_direct"])>0 for t in d["direct_tests"]], [False, True])
        expect(model+" noncritical eigenvalue", float(d["transverse"])<0, True)
        expect(model+" precision refinement", float(d["max_change_40_75_dps"])<1e-28, True)
        for arm, coeff in zip("NFA",signs):
            row = d["rows"][arm]
            expect(f"{model} {arm} independent l1", row["l1"], coeff, tolerance=2e-11)
            expect(f"{model} {arm} crossing", row["input_slope"], slopes[arm!="N"], tolerance=2e-9)
            cycle = next(r for r in cycles if r["model"]==model and r["arm"]==arm)
            expect(f"{model} {arm} branch side", cycle["offset"]*coeff>0, True)
            expect(f"{model} {arm} radial sign", (cycle["fine"]["radial"]-1)*coeff>0, True)
            expect(f"{model} {arm} convergence", cycle["resolved"] and cycle["radial_spread"]<1e-8, True)
            expect(f"{model} {arm} closure", cycle["fine"]["closure"]<1e-10, True)
            expect(f"{model} {arm} boundary", cycle["fine"]["boundary_error"]<1e-10, True)
            expect(f"{model} {arm} phase return", cycle["fine"]["phase_transport_error"]<2e-8, True)
            target_m = {"chen": (1.0098420, 1.0078342, .9926669),
                        "cortes": (1.0002963, 1.0002486, .9997498)}
            expect(f"{model} {arm} radial value", cycle["fine"]["radial"],
                   target_m[model]["NFA".index(arm)], tolerance=6e-8)
            expect(f"{model} {arm} input offset", abs(cycle["offset"]),
                   6e-4 if model=="chen" else 6e-5, tolerance=1e-14)
            shot = shots[model, arm, cycle["offset"]]
            spread = check_shot(f"{model} {arm}", shot, cycle["fine"], cycle["vs_shooting"],
                                abs(cycle["fine"]["radial"]-cycle["coarse"]["radial"]))
            expect(f"{model} {arm} Table S2 spread", cycle["radial_spread"], spread)
    print("Both brackets, six input slopes, six Hopf coefficients and six radial multipliers verified.")


def check_observables(root):
    results = read_result(root, "audit/observables.json")
    shots = shooting_results(root)
    maxima = Counter()
    min_distance = float("inf")
    for model, target, limits in (
        ("chen", (2.95925592, 2.91627874), (-.19999868, .04067006)),
        ("cortes", (1.43720217, 1.44196403), (-.01293759, .04518570)),
    ):
        data = results[model]
        expect(model+" limiting excursion ratio", data["limiting_excursion_ratio"], target[0],
               tolerance=1e-7)
        expect(model+" finite excursion ratio", data["orbits"][-1]["excursion_ratio"], target[1],
               tolerance=2e-6)
        expected = [1e-5,4e-5,1e-4,2e-4,4e-4,6e-4] if model=="chen" else [6e-5]
        expect(model+" input distances", [r["distance"] for r in data["orbits"]], expected)
        for arm in "NFA":
            expect(f"{model} {arm} release limit", data["laws"][arm]["release_per_radius_squared"],
                   limits[arm=="A"], tolerance=1e-7)
            for entry in data["orbits"]:
                p = entry["laws"][arm]
                fine = p["fine"]
                label = f"{model} {arm} {p['offset']}"
                expect(label+" offset", p["offset"], (-1 if arm=="A" else 1)*entry["distance"])
                expect(label+" release balance", fine["release_residual"], fine["balance_rhs"],
                       tolerance=1e-10)
                expect(label+" stability", (fine["radial"]-1)*p["offset"]>0 and
                       0<fine["transverse"]<1, True)
                expect(label+" mesh convergence", p["refinement"]["radial"]<1e-8 and
                       p["refinement"]["mean_release_shift"]<1e-9, True)
                shot = shots.pop((model, arm, p["offset"]))
                check_shot(label, shot, fine, p["shooting"], p["refinement"]["radial"])
                for key, value in p["shooting"].items():
                    maxima[key] = max(maxima[key], value)
                min_distance = min(min_distance, abs(fine["radial"]-1))
    expect("Every independent shot compared", len(shots), 0)
    print("Release balances and stability verified at 21 signed inputs, including seven F shots.")
    print("Maximum shooting differences:", dict(maxima))
    print("Minimum |m-1|:", min_distance)


def check_circuits(root):
    check_anchors(root)
    check_audit(root)
    check_observables(root)
    chen = read_result(root, "published_input_branches/branch_results.json")["matched_input_rows"]
    cortes = read_result(root, "published_input_branches/cortes_high_rate/cortes_high_rate_branches.json")["rows"]
    for label, rows, arm, multiplier in (
        ("Chen–Miller", chen, "native", "radial_multiplier"),
        ("Cortés", cortes, "N", "radial_floquet_multiplier"),
    ):
        expect(f"{label} matched-input cycle count", len(rows), 6)
        expect(f"{label} native/availability cycle stability",
               all((row[multiplier] > 1) == (row["arm"] == arm) for row in rows), True)


def check_orbits(root):
    ring = read_result(root, "finite_orbit/ring_crossing.json")
    expect("Ring size", ring["nodes"], 24)
    expect("Ring parameter", ring["X"], 8)
    end = ring["checkpoints"][-1]
    for name, value, tol in (("e", .20, 1e-12), ("mu_H", .836124254, 5e-10),
                             ("slope", 1.271394, 5e-7), ("l1_F", .0010750482, 5e-11),
                             ("l1_N", -.0029294893, 5e-11)):
        expect("Frozen ring "+name, end[name], value, tolerance=tol)
    branch = read_result(root, "finite_orbit/continuation_results.json")
    expect("Independent crossing vs continuation", end["mu_H"], branch["muH"], tolerance=1e-10)
    target = branch["target_mu_at_delta_0.001"]
    expect("Fixed offset on the subcritical side", target, .999*end["mu_H"], tolerance=1e-10)
    seed = branch["points"][0]["mu"]
    expect("Smaller orbit", seed, .99975*end["mu_H"], tolerance=1e-10)
    fold = read_result(root, "finite_orbit/fold_refinement.json")["fold"]
    expect("Target below connected fold", target < fold["mu"] < seed < end["mu_H"], True)
    expect("Relative distance from the Hopf point to the fold (%)",
           100*(1-fold["mu"]/end["mu_H"]), .039713, tolerance=5e-7)
    expect("72-state fold mu", fold["mu"], 0.835792204642, tolerance=2e-8)
    expect("72-state fold amplitude", fold["amplitude"], 0.463166, tolerance=5e-6)
    expect("Fold affine margin at 2001 sample times",
           fold["minimum_affine_domain_margin_dense_2001"], 0.024856, tolerance=5e-6)
    expect("Minimum availability at the fold", fold["min_resource_b_dense_2001"],
           0.257774, tolerance=5e-6)
    domain = branch["domain_audit"]
    points = domain["points"]
    expect("Coarse branch sample count", len(points), 36)
    expect("Resource positive at all sampled times",
           min(p["min_resource_b_dense_501"] for p in points) > 0, True)
    outside = [p for p in points if p["minimum_affine_margin_dense_501"] < 0]
    expect("Samples outside the affine interval", len(outside), 19)
    expect("Exits occur beyond the fold amplitude",
           all(p["amplitude"] > fold["amplitude"] for p in outside), True)
    first = min(outside, key=lambda p: p["amplitude"])
    expect("First sampled exit, amplitude", first["amplitude"], 0.55743, tolerance=5e-6)
    expect("First sampled exit, mu", first["mu"], 0.835889, tolerance=5e-7)
    continuation = read_result(root, "generalized_hopf/full_ode_fold/full_ode_fold_results.json")
    expect("Generalized Hopf full-ODE fold count", len(continuation["delta_theta_runs"]), 3)
    for row in continuation["delta_theta_runs"]:
        expect("Two cycles on the local coexistence slice", row["two_distinct_radii"], True)


def check_pulses(root):
    pulse = read_result(root, "pulse_boundary/prospective_model_pulse.json")
    outcomes = pulse["outcomes"]
    expect("75-ms trajectories", len(outcomes), 10)
    for row in outcomes:
        expect("Section crossings", row["section_crossings"], 6)
        expect("75-ms radial direction", row["observed_radial_direction"], row["predicted_radial_drift_sign"])
    search = read_result(root, "pulse_boundary/far_hopf_edges.json")
    failed = sorted(r["arm"] for r in search["rows"] if r["mu"]==.95 and r.get("failure_reason"))
    expect("Unresolved searches at mu=0.95", failed, ["fixed","native"])
    same = read_result(root, "pulse_boundary/out_of_duration_check.json")["results"]
    expect("100-ms same-duration outcomes", {r["arm"]:r["status"] for r in same},
           {"native":"OFF","fixed":"ON"})


def check_figures(root):
    for name in ("Figure_1", "Figure_2", "Figure_3", "Figure_S1"):
        path = root / "figures" / (name+".pdf")
        expect(f"{name} vector file", path.stat().st_size>5000 and path.read_bytes().startswith(b"%PDF-"), True)
    with (root/"figures"/"step.csv").open(newline="", encoding="utf-8") as file:
        points = list(csv.DictReader(file))
    sample = min(points, key=lambda row: abs(float(row["ms"])-36.90462))
    for key, target in zip(("ms","N","F","A","A_minus_F"),
                           (36.90462,.26039385,.26513605,.28206046,.0169244)):
        expect(f"Figure 3 half-time {key}", sample[key], target, tolerance=1e-5 if key=="ms" else 1e-7)
    # Halving the drive gives b1 = 2 b0 / (1 + b0). Time is in milliseconds.
    b0 = float(points[0]["A"])
    b1 = 2 * b0 / (1 + b0)
    weight = math.sqrt(b0) / (math.sqrt(b0) + math.sqrt(b1))
    peak_time = -250 * b0 * math.log(weight)
    peak_gap = (math.sqrt(b1) - math.sqrt(b0))**2
    expect("Time of maximum A-F separation (ms)", peak_time, 44.0, tolerance=0.05)
    expect("Maximum A-F separation", peak_gap, 0.01719, tolerance=5e-6)
    expect("Fraction of maximum at half-time", float(sample["A_minus_F"]) / peak_gap,
           0.985, tolerance=5e-4)
    expect("Peak on the Figure 3 grid", max(float(row["A_minus_F"]) for row in points),
           peak_gap, tolerance=1e-7)


def check_quick(root):
    check_audit(root)
    check_three_clocks(root)
    check_anchors(root)
    check_graph_counts(root)


CHECKS = {
    "quick": check_quick,
    "theory": check_theory,
    "graphs": check_graphs,
    "circuits": check_circuits,
    "orbits": check_orbits,
    "pulses": check_pulses,
    "figures": check_figures,
}
