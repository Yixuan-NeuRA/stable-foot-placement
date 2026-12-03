# Stable foot placement in young adults, older adults and Parkinson's disease

Code for *Stable foot placement: a target for each step from pendulum mechanics, without fitted weights* (Yixuan He,
Matthew A. Brodie, Juno Kim, Sjoerd M. Bruijn, Jaap H. van Dieën, Stephen R. Lord, Yoshiro Okubo).

The stable foot placement (SFP) is the extrapolated centre of mass at toe-off plus the walker's mean toe-off margin over
the preceding steps. The code estimates the foot placement weights the participants share (linear mixed model) and
compares the SFP with the foot placement regression of Wang and Srinivasan (2014) by the number of steps available, in
ten people with Parkinson's disease (first and last training session), ten matched older adults and ten young adults.

## Data

Download `sfp_v2_tracking_100Hz.csv.gz` and `sfp_v2_blocks.csv` from https://doi.org/10.5281/zenodo.23555054 into
`data/`, or set `SFP_DATA` to the folder that holds them.

## Running

```
pip install -r requirements.txt
python run_all.py
```

Python 3.11. A full run takes about 30-45 minutes, most of it the mixed models of `v8.py`, and writes to `results/`.
Use the pinned versions: with statsmodels 0.15 the AP mixed models of `v8.py` end at slightly different estimates.

| script | output |
|---|---|
| `steps.py` | gait events and per-step variables |
| `compare.py` | SFP and the regression under each updating scheme |
| `analyses.py` | margin, velocity term, obstacle crossings |
| `groups.py` | Tables 1 and 2 |
| `robust_wilcoxon.py` | velocity term under each processing variant |
| `spe_groups.py`, `spe_variability.py` | SPE between groups and against step variability |
| `weights_icc.py` | fitted velocity weights between and within walkers; pooled median with bootstrap CI |
| `crossings.py` | Table 3: steady steps, obstacle crossings, recovery and R² of foot placement control |
| `supplement.py` | supplementary analyses |
| `v8.py` | mixed model of the shared weights; SFP and the regression by the number of steps available, per participant; pendulum-prior regression; offset rules; recovery base rate |
| `figure1.py`, `figures.py` | Figures 1-3 |

## Licence

Code MIT, data CC BY 4.0. Please cite the Zenodo record.
