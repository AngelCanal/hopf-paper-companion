# Identical linear responses and opposite Hopf criticality in recurrent circuits with synaptic depression

Which quantity relaxes after a change in firing rate: synaptic availability or its reciprocal? In the Chen–Miller circuit the two choices give the same equilibrium and linear response at calibration. The availability filter predicts a stable oscillation at onset. The reciprocal filter predicts an unstable one. This repository contains the equations, generated data and Python code for that comparison and the other results in the paper. No patient recordings or external datasets are needed.

## Start with the short run

From the repository root, using Python 3.14 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python reproduce.py quick
```

In the Chen–Miller ON circuit, the first Lyapunov coefficients should be about +0.213 for the reciprocal filter (F) and −1.865 for the availability filter (A). The opposite signs distinguish subcritical from supercritical onset. The short run also checks the higher-rate Cortés circuit and compares nearby periodic orbits by shooting and collocation.

## Figures and tables

```sh
python reproduce.py figures
python reproduce.py all --output full-run
python verify_tables.py full-run
```

`figures` redraws Figures 1–3 and S1 from the stored results. `all` recalculates the results, including the figures, from the model code and two saved inputs for the network continuation. The table check compares 243 entries in nine article and supplement tables with that run. It works without the manuscript source.

Each run prints its output directory. In that directory, `run.json` lists the commands, package versions and check outcome; `logs/` holds the output from each script. Follow [REPRODUCE.md](REPRODUCE.md) for individual analyses, Windows instructions and numerical tolerances. When citing the code, give the paper and the commit you used.
