"""Reproduce the manuscript's calculations in a separate working directory."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from check_results import CHECKS


ROOT = Path(__file__).resolve().parent
REPRO = "reproduction/"
D1 = REPRO + "affine_families/D1/"
D20 = REPRO + "affine_families/D20/"
LOGISTIC = REPRO + "curved_clock/"
UNIFIED = REPRO + "unified_clock_family/"
BAUTIN = REPRO + "generalized_hopf/"
ROBUSTNESS = REPRO + "hopf_robustness/"
PREDICTION = REPRO + "graph_prediction/"
FINITE_ORBIT = REPRO + "finite_orbit/"
CHEN = REPRO + "open_loop/chen_miller_hopf/"
CORTES = REPRO + "cortes_tm_clock_factorial/"
BRANCHES = REPRO + "published_input_branches/"
PULSES = REPRO + "pulse_boundary/"
THREE_CLOCKS = REPRO + "affine_families/availability_clock_comparison.py"
CHEN_HOPF = CHEN + "availability_and_sensitivity.py"
CORTES_HOPF = CORTES + "availability/availability_clock.py"
AUDIT = REPRO + "audit/"
SCALAR = REPRO + "affine_families/derive_scalar_availability_boundary.py"
VERIFY = tuple((AUDIT + name + ".py",) for name in (
    "identities", "coefficients", "test_intervals", "intervals", "test_coupling",
    "unequal_inputs", "shooting", "cycles"
))

GROUPS = {
    "quick": (
        *VERIFY,
        (SCALAR,),
        (LOGISTIC + "verify_scalar_logistic_family.py",),
        (D1 + "check_d1_hopf.py",),
        (THREE_CLOCKS,),
        (BAUTIN + "exact_l2_sign.py",),
        (CHEN_HOPF,),
        (CORTES_HOPF,),
        (PREDICTION + "retrospective_degree_baselines.py",),
    ),
    "theory": (
        (SCALAR,),
        (D1 + "check_d1_hopf.py",),
        (D1 + "derive_equal_leak.py",),
        (D20 + "derive_d20_classification.py",),
        (D20 + "verify_general_D_hopf.py",),
        (THREE_CLOCKS,),
        (LOGISTIC + "verify_logistic_hopf.py",),
        (LOGISTIC + "verify_scalar_logistic_family.py",),
        (LOGISTIC + "derive_scalar_jet_sensitivity.py",),
        (UNIFIED + "audit_radial_normalization.py",),
        (UNIFIED + "exact_transition_slice_fast.py",),
        (AUDIT + "slices.py",),
        (UNIFIED + "exact_theta_nonmonotone_witness.py",),
        (UNIFIED + "run_unified_study.py",),
        (ROBUSTNESS + "verify_exact_theta_motif.py",),
        (BAUTIN + "compute_bautin.py",),
        (BAUTIN + "exact_l2_sign.py",),
    ),
    "graphs": (
        (ROBUSTNESS + "run_ensemble.py",),
        (ROBUSTNESS + "verify_homogeneous_spectral_formula.py",),
        (ROBUSTNESS + "audit_nonnormal_spectrum.py",),
        (PREDICTION + "archive_prior_modes.py",),
        (PREDICTION + "run_graph_prediction.py",),
        (PREDICTION + "retrospective_degree_baselines.py",),
        (REPRO + "graph_terms/run_graph_terms.py",),
    ),
    "circuits": (
        (CHEN + "reproduce_hopf.py",),
        (CHEN_HOPF,),
        (CORTES + "cortes_tm_clock_factorial.py",),
        (CORTES + "independent_check/independent_check.py",),
        (CORTES_HOPF,),
        ("hopf_revision_check.py", "."),
        (BRANCHES + "run_published_branches.py",),
        (BRANCHES + "collocation_crosscheck.py",),
        (BRANCHES + "cortes_high_rate/run_cortes_branches.py",),
        *VERIFY,
        (AUDIT + "observables.py",),
    ),
    "orbits": (
        (BAUTIN + "full_ode_fold/run_full_ode_fold.py",),
        (FINITE_ORBIT + "ring_crossing.py",),
        (FINITE_ORBIT + "continue_cycle_branch.py", "--step", "0.015"),
        (FINITE_ORBIT + "refine_fold.py",),
    ),
    "pulses": (
        (PULSES + "run_boundary_map.py",),
        (PULSES + "out_of_duration_check.py",),
        (PULSES + "run_far_hopf_edges.py",),
        (PULSES + "prospective_model_pulse.py",),
    ),
    "figures": (
        ("figures/paper.py",),
    ),
}


# Only these two numerical inputs are needed for a full run. They fix the
# specific 72-state example and provide its independently checked orbit seed.
INPUTS = (FINITE_ORBIT + "frozen_realization.npz", FINITE_ORBIT + "archived_failed_and_seed.json")


def sources_only(directory, names):
    return [name for name in names
            if name == "__pycache__" or
            ((Path(directory)/name).is_file() and not name.endswith(".py"))]


def prepare_run(output, group):
    if output is None:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="hopf-", dir=runs))
    else:
        work = output.resolve()
        if any(work.is_relative_to(ROOT / d) for d in ("reproduction", "figures", "manuscript")):
            raise ValueError("Choose an output directory outside the source trees")
        if work.exists():
            raise ValueError("Choose a new directory. Existing data will not be overwritten.")
        work.mkdir(parents=True)

    ignore = (sources_only if group == "all" else
              shutil.ignore_patterns("__pycache__", "*.pyc", "*.pdf", "*.png"))
    shutil.copytree(ROOT / "reproduction", work / "reproduction", ignore=ignore)
    shutil.copytree(ROOT / "figures", work / "figures", ignore=ignore)
    if group == "all":
        for path in INPUTS:
            shutil.copy2(ROOT / path, work / path)
    shutil.copy2(ROOT / "hopf_revision_check.py", work)
    (work / "logs").mkdir()
    return work


def run_command(work, index, arguments, env):
    script, *options = arguments
    log_path = work / "logs" / f"{index:02d}-{Path(script).stem}.log"
    print(f"[{index:02d}] {' '.join(arguments)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, script, *options],
            cwd=work,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise SystemExit(f"{script} failed (exit {result.returncode}). See {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*GROUPS, "all"], default="quick", nargs="?")
    parser.add_argument("--output", type=Path, help="New directory for inputs, results, and logs")
    options = parser.parse_args()
    try:
        work = prepare_run(options.output, options.group)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Working directory {work}", flush=True)
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(work / ".matplotlib"),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    if options.group == "all":
        names = tuple(name for name in GROUPS if name != "quick")
    else:
        names = (options.group,)
    commands = [command for name in names for command in GROUPS[name]]
    metadata = {
        "group": options.group, "python": sys.version.split()[0], "platform": sys.platform,
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "sympy", "mpmath", "matplotlib", "threadpoolctl")},
        "numerical_inputs": list(INPUTS) if options.group == "all" else "included reference files",
        "commands": commands, "checks_passed": False,
    }
    report = work / "run.json"
    report.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    for index, command in enumerate(commands, start=1):
        run_command(work, index, command, env)

    try:
        for name in names:
            if name in CHECKS:
                CHECKS[name](work)
    except ValueError as error:
        raise SystemExit(f"Result check failed. {error}") from error
    metadata["checks_passed"] = True
    report.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Finished {options.group}. Results and logs are in {work}", flush=True)


if __name__ == "__main__":
    main()
