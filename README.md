# Shared forcing or coupling? Learning, distilling and analysing a hybrid network model of dengue synchrony in Thailand

Code and data for a hybrid mechanistic–machine-learning model of dengue haemorrhagic fever (DHF) in Thailand's
13 health regions, 2003–2022. The model couples regions through human movement, learns corrections to laboratory
temperature curves for *Aedes aegypti* from surveillance data, distils them into closed-form expressions, and uses the
result to ask what synchronizes dengue epidemics across Thailand.

> **Status:** manuscript in preparation. Repository: https://github.com/adamu9981/dengue-synchrony-thailand. Please cite this repository (see `CITATION.cff`) until the paper is published.

## Framework

1. **Learn**: a 13-region host–vector model (humans S–E–I–R with waning cross-protection; mosquitoes aquatic–S–E–I).
   Biting, extrinsic incubation, development, aquatic survival and transmission probabilities follow laboratory thermal
   curves (Mordecai et al. 2017; Huber et al. 2018). Egg-laying and adult mortality are the laboratory curves multiplied
   by neural-network corrections bounded between ⅓ and 3×. Regions are coupled by a residence-time matrix
   `P = (1 − s) I + s W`, with destination shares `W` from WorldPop migration flows and travel share `s` profiled (1–10%).
2. **Distil**: the learned corrections are replaced by closed-form formulas found by sparse regression and selected by BIC
   (egg-laying: quadratic in log rainfall with a temperature interaction; mortality: cubic in temperature).
3. **Prove / compute**: periodic basic reproduction number, master stability function and counterfactual experiments.

## Neural-network stage

Egg-laying (temperature, rainfall) and adult mortality (temperature) are represented by small multilayer perceptrons
inside the ODE right-hand side (a universal differential equation), as bounded corrections to the laboratory curves,
and trained end to end through the solver on the monthly case data with JAX. The trained networks are then distilled
into closed-form formulas. `results/model_comparison.csv` compares the three stages:

| Model | Parameters | Training NLL | BIC | Test corr. | Test MAE | Interannual sync. |
|---|---|---|---|---|---|---|
| Baseline (laboratory curves, gravity movement) | 20 | 12,387.7 | 24,927.7 | 0.51 | 184.8 | 0.93 |
| Hybrid (neural-network corrections, migration movement) | 689 | 12,340.8 | 29,928.1 | 0.62 | 135.9 | 0.62 |
| Distilled (closed-form corrections, migration movement) | 39 | 12,353.5 | 25,004.0 | 0.62 | 136.5 | 0.63 |
| Observed | | | | | | 0.52 |

The distilled formulas reproduce the networks' corrections on the observed climate with R² = 0.70 (egg-laying) and
0.56 (mortality); they agree closely at 24–32 °C, where most observations lie, and differ at rare cool temperatures.

## Main results (distilled model, 2% travel)

| | Value |
|---|---|
| Test correlation, 2017–2019 (mean over regions, log scale) | 0.62 (baseline with lab curves only: 0.51) |
| Test MAE, cases per month | 136.5 (baseline: 184.8) |
| Periodic R0, whole network | 4.33 |
| Seasonal synchrony: fitted / climate calendars shifted (E5) | 0.96 / 0.44 (observed 0.91) |
| Interannual synchrony: fitted / no travel (E2) / no travel and no shared anomalies | 0.63 / 0.27 / 0.13 (observed 0.52) |

Climate sets the dengue season; whether large and small epidemic years coincide across regions depends jointly on
shared seasonal forcing, human movement and shared climate anomalies. See `results/` for tables and figures.

## Repository layout

| Path | Contents |
|---|---|
| `baseline_model.py` | Thermal curves, positivity-preserving semi-implicit integrator, likelihood helpers |
| `hybrid_model.py` | Network model, learned and distilled corrections, attention-based movement (alternative) |
| `hybrid_setup.py` | Data loading, priors, likelihood; settings via environment variables |
| `fit_baseline2.py`, `continue_fit.py` | Step 1: mechanistic baseline |
| `hybrid_init.py`, `hybrid_init2.py`, `hybrid_train.py`, `final_init.py` | Steps 2–4: hybrid training |
| `val_eval.py`, `prof_eval.py`, `cf_any.py` | Travel profile scoring and quick decompositions |
| `distil_init.py`, `nll_only.py` | Step 6: distillation and refit |
| `final_report.py`, `experiments.py`, `theory_R0.py`, `theory5.py`, `theory_msf.py` | Final results, experiments E1–E6, R0 and stability |
| `make_figures.py` | Draws every figure of the paper (EPS, PDF and 600-dpi PNG) into `figures/` |
| `baseline_parameters.npy` | Fitted parameters of the mechanistic baseline (laboratory curves, gravity movement) |
| `bundle.npz` | Model input: daily temperature and rainfall index by region (2002–2022), monthly DHF cases (2003–2022), populations, distances |
| `W_mig.npy` | Destination shares between health regions from WorldPop migration flows |
| `dB_fit.pkl` | Fitted parameters of the final distilled model (2% travel) |
| `network_model_parameters.pkl` | Trained hybrid model with neural-network corrections (2% travel), before distillation |
| `data/` | Derived regional tables (see `data/README.md`) |
| `notebooks/` | Google Colab notebooks: climate download, baseline, final model, forecasting benchmark (each runs with *Runtime → Run all*) |
| `benchmark/` | Forecasting benchmark 2017–2019 against seasonal average, SARIMA, SARIMAX, LSTM and GCN-LSTM (see its README) |
| `results/` | Result tables (CSV/JSON) produced by the analysis scripts |
| `figures/` | Paper figures produced by `make_figures.py` |

## Quick start

```bash
pip install -r requirements.txt
export FIX_W=1 MIG_PRIOR=1 LAM_C=50 FIX_S=0.02 PHI_TERMS=1,u2,t,tu2 MU_TERMS=1,t,t2,t3 PFILE=dB_fit.pkl
python final_report.py      # fit/test statistics and figure
python experiments.py       # experiments E1–E6 (several minutes)
python theory_R0.py         # periodic R0, network and each region alone
python theory_msf.py        # master stability function along the annual cycle
python make_figures.py      # all paper figures -> figures/ (EPS, PDF and PNG)
```

`make_figures.py` recomputes the model fits from the stored parameters and reads the result files written by the
scripts above (it looks in the current folder first, then in `results/`). The travel-profile tables in `results/` come
from repeated `val_eval.py` runs (step 5 of the pipeline), which take several hours, so they are stored.

Or open `notebooks/03_final_model.ipynb` in Google Colab and choose *Runtime → Run all* (no uploads needed).

## Data sources

- **Dengue**: monthly DHF cases by province, 2003–2022, Bureau of Epidemiology, Department of Disease Control, Thailand,
  as compiled by Suttirat et al. (2026), *PLoS Negl. Trop. Dis.* 20(7): e0014590, data at doi:10.5281/zenodo.21053822.
  Longer series 1968–2018 (descriptive analysis only): García-Carreras et al. (2022), *PLoS Biol.* 20(3): e3001160.
- **Climate**: NASA POWER daily data (https://power.larc.nasa.gov), province centroids, population-weighted to regions.
- **Movement**: WorldPop 2005–2010 internal migration flows, Sorichetta et al. (2016), *Sci. Data* 3: 160066 (CC BY 4.0).
- **Thermal curves**: Mordecai et al. (2017), *PLoS Negl. Trop. Dis.* 11(4): e0005568; Huber et al. (2018), *PLoS Negl. Trop. Dis.* 12(5): e0006451.

Please cite these sources when using the data. Check the licence of each original dataset before redistribution.

## Authors

Adamu Yusha'u, Department of Mathematics, King Mongkut's University of Technology Thonburi (KMUTT), Bangkok, Thailand;
Department of Mathematical Sciences, Sa'adu Zungur University, Gadau, Nigeria.

## Acknowledgement

Supported by the Petchra Pra Jom Klao Ph.D. Research Scholarship, KMUTT (grant no. 41/2568).
