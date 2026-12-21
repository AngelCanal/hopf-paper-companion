# Reproducing the results

## Installation

The reference calculations used Python 3.14.0 on Windows. The six direct dependencies are pinned in [requirements.txt](requirements.txt). For PowerShell, from the repository root:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py quick
```

On Linux or macOS with Python 3.14 installed:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py quick
```

Use this environment’s interpreter for the commands below (`python`). No calculation needs a network connection after installation. By default the runner writes to a new subdirectory of `runs/`. Use `--output` to name a new directory; an existing one is never overwritten.

## Choose a calculation

| Command | What it runs |
| --- | --- |
| `python reproduce.py quick` | Central coefficient signs, interval bounds, orbit checks, unequal couplings and selected symbolic and graph checks |
| `python reproduce.py circuits` | Native, reciprocal and availability laws in both source circuits; 21 shooting and collocation comparisons |
| `python reproduce.py theory` | Symbolic examples, coefficient conversion, sign boundaries and the degree-five sign |
| `python reproduce.py graphs` | The two network designs, endpoint classifications and error counts |
| `python reproduce.py orbits` | The full-system fold in one retuned family and a separate continuation in a 72-state ring |
| `python reproduce.py pulses` | Pulse boundaries, finite-time returns and unresolved searches |
| `python reproduce.py figures` | Figures 1–3 and S1 and `figures/step.csv`, using stored results |
| `python reproduce.py all --output full-run` | All six analysis groups in dependency order, starting from the model code and two network inputs |

## Check the tables

Run `python verify_tables.py full-run` after a successful full run. [tables/printed.json](tables/printed.json) contains the rows transcribed from the article and supplement, including printed precision. The extraction keeps the values as printed in the manuscript, before comparison with the simulation output. The script compares all 243 entries in Tables 1–2 and S1–S7 with the numerical output. It tests rounding, count ratios and the reported upper bounds on multiplier changes. To check a separately held copy of `main.tex` and `supplement.tex` instead, run `python verify_tables.py full-run --tex path/to/latex`.

## Inputs and numerical methods

The full run reads two numerical inputs: the [frozen network](reproduction/finite_orbit/frozen_realization.npz) and its [orbit seed and failed shot](reproduction/finite_orbit/archived_failed_and_seed.json). The continuation verifies the seed before proceeding. The scripted seeds regenerate the graph ensembles. Individual groups also read stored results from other groups. JSON and CSV files hold numerical values; NPZ files hold generated networks and mode arrays.

For the source circuits, see [Chen and Miller (2020)](https://doi.org/10.1186/s13408-020-00093-w) and [Cortés et al. (2013)](https://doi.org/10.1073/pnas.1316071110). One model time unit is 10 ms in Chen–Miller; Cortés uses seconds. The Chen–Miller input is dimensionless, whereas the tabulated Cortés input offsets are in Hz.

- **Local signs and orbits.** [coefficients.py](reproduction/audit/coefficients.py) differentiates the equations at the crossing. [intervals.py](reproduction/audit/intervals.py) encloses the local coefficient signs with outward rounding. [shooting.py](reproduction/audit/shooting.py) integrates the state and variational equations without reading a saved solution. [cycles.py](reproduction/audit/cycles.py) solves a separate collocation problem; [observables.py](reproduction/audit/observables.py) extends the comparison to all 21 orbits. A positive or negative first Lyapunov coefficient describes local onset, not the fate of an arbitrary finite pulse.
- **Networks.** [unequal_inputs.py](reproduction/audit/unequal_inputs.py) checks the two coupled Chen–Miller populations. The separate [48-graph comparison](reproduction/graph_prediction) has 11 reversals, 16 equal-sign cases and 21 pre-emptions. Its three-class rule classified 32 of 48 outcomes correctly. The binary check assumes true eligibility is known. Rule selection followed inspection of the endpoints; the degree-only comparison also reuses outcomes.
- **Finite excursions.** In the [ring continuation](reproduction/finite_orbit), 19 of the 36 sampled orbits leave the affine range. Interpret those points only as a continuation of the polynomial equations. The [pulse analysis](reproduction/pulse_boundary) distinguishes a 100 ms endpoint from a return measured at 75 ms and retains the two unresolved searches at 0.95.

[check_results.py](check_results.py) gives the tolerances used for each group. Floating-point last digits, eigenvector phase and mesh may vary by platform. If a check fails, keep the run directory. The numbered log identifies the calculation, and `run.json` records its environment.
