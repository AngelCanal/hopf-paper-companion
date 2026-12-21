"""Compare the nine LaTeX tables with the output of reproduce.py all.

The parser expects the simple table layout of this study. A changed heading,
row count or column count requires review. This is a check on transcription
and rounding. The independent scientific checks run in reproduce.py.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import json
from pathlib import Path
import re


LABELS = ("orbits", "terms", "roots", "finite", "limits", "weight", "cohort", "factorial", "pulse")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_tables(directory):
    text = "\n".join((directory / f"{name}.tex").read_text(encoding="utf-8")
                     for name in ("main", "supplement"))
    require(re.findall(r"\\label\{tab:([^}]+)\}", text) == list(LABELS), "Unexpected table labels")
    tables = {}
    for name in LABELS:
        table = text.split(r"\label{tab:" + name + "}", 1)[1].split(r"\bottomrule", 1)[0]
        body = table.split(r"\midrule", 1)[1].replace(r"\addlinespace", "")
        tables[name] = [[cell.strip().replace("$", "").replace(r"\!", "") for cell in line.split("&")]
                        for line in body.split(r"\\") if line.strip()]
    return tables


def compare(directory, tex=None):
    def read(name):
        return json.loads((directory / "reproduction" / name).read_bytes())

    counts = Counter()

    def check(label, printed, values, *, upper_last=False):
        for i, (entry, value) in enumerate(zip(printed, values, strict=True)):
            displayed = Decimal(re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", entry))
            actual = Decimal(str(value))
            tolerance = Decimal(10) ** displayed.as_tuple().exponent / 2
            if upper_last and i == len(printed) - 1:
                ok = 0 <= actual <= displayed
            else:
                ok = abs(displayed - actual) <= tolerance
            require(ok, f"Table {label}, entry {entry}, computed {actual}")
            counts[label] += 1

    if tex is None:
        source = Path(__file__).resolve().parent / "tables" / "printed.json"
        printed = json.loads(source.read_text(encoding="utf-8"))
        require(printed["format_version"] == 1, "Unknown printed table format")
        tables = printed["tables"]
        require(tuple(tables) == LABELS, "Unexpected printed table labels")
    else:
        tables = parse_tables(tex)
    coefficients = read("audit/coefficients.json")
    cycles = read("audit/cycles.json")
    for j, model in enumerate(("chen", "cortes")):
        m = coefficients[model]
        keys = ("source", "k", "omega", "transverse", "period_seconds", "condition_J", "condition_second")
        check("S1", [row[j + 1] for row in tables["roots"]], m["state"] + [m[k] for k in keys])
        for i, arm in enumerate("NFA", start=3 * j):
            row = m["rows"][arm]
            cycle = next(z for z in cycles if (z["model"], z["arm"]) == (model, arm))
            f = cycle["fine"]
            for label in ("orbits", "terms", "finite"):
                require(tables[label][i][1] == arm, f"Unexpected law in {label} row {i+1}")
            printed = tables["orbits"][i]
            require((f["radial"]-1)*float(row["l1"])>0 and abs(f["transverse"])<1,
                    f"Orbit stability in {model} {arm}")
            check("1", printed[2:], [row["input_slope"], row["l1"], cycle["offset"],
                                     f["rate_pp"], 1000*f["period_seconds"], f["radial"]])
            check("2", tables["terms"][i][2:], row["terms"] + [row["l1"], row["cancellation"]])
            residual = f["release_residual"]
            if arm!="A":
                require(abs(residual)<2e-14 and tables["finite"][i][4]=="0",
                        "Nonzero mean release balance for N or F")
            check("S2", tables["finite"][i][2:],
                  [cycle["offset"], 1e4*f["mean_availability_shift"], 1e4*residual,
                   1e4*f["mean_release_shift"], f["transverse"], cycle["radial_spread"]], upper_last=True)

    obs = read("audit/observables.json")["chen"]
    limit = obs["laws"]
    require(tables["limits"][0][0]=="Limit","Missing limiting row")
    check("S3",tables["limits"][0][1:],
          [obs["limiting_excursion_ratio"]] +
          [limit[a]["log_radial_per_signed_offset"] for a in "FA"] +
          [1e3*limit[a]["release_per_excursion_squared"] for a in "NFA"])
    for row, item in zip(tables["limits"][1:], obs["orbits"], strict=True):
        points = item["laws"]
        check("S3",row,
              [1e5*item["distance"],item["excursion_ratio"]] +
              [points[a]["log_radial"]/points[a]["offset"] for a in "FA"] +
              [1e3*points[a]["release_per_excursion_squared"] for a in "NFA"])

    weights = read("open_loop/chen_miller_hopf/availability_and_sensitivity.json")
    for row, w in zip(tables["weight"], weights["bounded_secondary_sensitivity"], strict=True):
        check("S4", row, [w["w"], w["r_H"], w["I_H"]] +
              [w["l1"][arm]["l1"] for arm in ("native", "reciprocal", "availability")])

    cohorts = read("hopf_robustness/ensemble_results.json")["summaries"]
    for row in tables["cohort"]:
        kind = row[0].split(",")[0].lower()
        cases = sorted((s for s in cohorts if s["cohort"].startswith(kind)), key=lambda s: s["case_index"])
        for entry, case in zip(row[1:], cases, strict=True):
            n = case["eligible_non_near_zero"]
            expected = f"{case['reversals']}/{n}" if n else "--- (0 eligible)"
            require(case["all_graphs"] == 24 and entry == expected, f"S5 {kind} {entry} vs {expected}")
            counts["S5"] += 1

    by_cell = read("graph_prediction/graph_prediction_results.json")["by_cell"]
    for row in tables["factorial"]:
        kind, degree = row[0].lower().split(", ")
        cell = by_cell[degree.replace(" ", "") + "_" + kind]
        n, rev = cell["eligible_n"], cell["eligible_reversals"]
        check("S6", row[1:], [rev, n - rev, cell["n"] - n, n, cell["median_signed_transverse_margin_all"]])

    pulse = directory / "reproduction/pulse_boundary/prospective_model_pulse.csv"
    with pulse.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    for row, native, fixed in zip(tables["pulse"], samples[::2], samples[1::2], strict=True):
        require((native["arm"], fixed["arm"]) == ("native", "fixed") and
                native["pulse_amplitude"] == fixed["pulse_amplitude"], "Pulse rows do not match")
        growth = "observed_5_to_6_log_radial_growth"
        check("S7", row[1:], [native["pulse_amplitude"], native[growth], fixed[growth]])
    sizes = [6, 6, 10, 6, 7, 5, 2, 4, 5]
    require([len(tables[t]) for t in LABELS] == sizes, "Unexpected number of rows")
    require(sum(counts.values()) == 243, "Unexpected number of cells")
    print("Verified 243 entries in nine tables against", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory generated by reproduce.py all")
    parser.add_argument("--tex", type=Path,
                        help="read main.tex and supplement.tex instead of the bundled printed table values")
    args = parser.parse_args()
    if args.tex is not None:
        require(args.tex.is_dir(), "Provide --tex with the location of main.tex and supplement.tex")
    info = json.loads((args.run / "run.json").read_bytes())
    require(info["group"] == "all" and info["checks_passed"], "A successful full run is required")
    compare(args.run, args.tex)
