# PAIRS

**Imperfect AI predictions across data sources reduce uncertainty in individualized treatment decisions**

Code for the All of Us analyses and the simulation study of this article. PAIRS (prediction-powered treatment-effect
inference with reweighted data sources) narrows the confidence
intervals of population, subgroup and individualized treatment effects estimated in a study cohort. It uses
predictions on external health records that have the same covariates but no outcomes, reweighted to the study cohort.

## What is included

- Code only. No participant-level data, intermediate files or results of the All of Us analyses are included, as the
  All of Us Data User Code of Conduct and the Data and Statistics Dissemination Policy require. The aggregate results
  are reported in the article and its Supplementary Information.
- The simulation study uses no All of Us data and runs on any computer (see "Simulation demo" below).
- The real-data analyses run only on the All of Us Researcher Workbench, with Controlled Tier access.

## Layout

| Folder | Content | Article |
|---|---|---|
| `kidney/population` | cohorts (CDR v8 study cohort and source 1; CDR v9 source 2), overlap-weighted Kaplan-Meier cohort-only estimate, predictors (TabICL, LightGBM), transport weights, PP estimate | kidney outcome; Figs 2-3 |
| `kidney/subgroup_and_individual` | prespecified subgroups, individualized estimates along the CKD-PC risk score, decision groups | Fig. 3 |
| `cvd/population`, `cvd/subgroup_and_individual` | the same for MACE (individualized along the PREVENT risk score) | Figs 2 and 4 |
| `weight/population`, `weight/subgroup_and_individual` | the same for weight loss (individualized along log baseline BMI) | Figs 2 and 5 |
| `simulation` | coverage simulations: population effects (six scenarios, and three with censoring before the horizon, one of them MACE-like), kidney-scale population, subgroup and individualized effects, and the standardized change | Fig. 6; Supplementary Note 1 |
| `paper_tables` | supplementary tables computed from the outputs above: baseline characteristics, covariate balance, missing data, Cox comparison, MCID sensitivity, implied coverage, predictor benchmark, TARGET reporting, calendar-year sensitivity, enrolment timing; the summary data (Supplementary Data 1-2, individualized intervals) | Supplementary Information, Extended Data, Supplementary Data |
| `prs_sensitivity` | polygenic-score coordinates for the individualized analysis (sensitivity analysis) | Supplementary Information |

Each folder has its own README with the design, the steps and the files it writes.

## Terms in the code and in the article

| Code | Article |
|---|---|
| noPP | cohort-only estimate |
| labelled cohort | study cohort |
| unlabelled episodes; source 1 (CDR v8), source 2 (CDR v9) | external records from sources 1 and 2 |
| episode | initiator |
| controls (`source_controls`) | prediction differences |
| balance gate | balance criteria |
| design columns, design matrix | variables in the propensity score model |
| fixed transport-weight variance (`fixed`) | PP estimate |
| honest transport-weight variance (`honest`) | residualized PP estimate |
| G3 transport | transport weights with the follow-up guard (Methods) |
| risk-localized, individual | individualized estimate |
| tier 1 / tier 2 / tier 3 | conclusive difference / beyond the MCID / no large difference |

## Simulation demo (no All of Us access needed)

The simulation imports the production estimators of `kidney/population` and `kidney/subgroup_and_individual`
unchanged, so keep the folder layout of this repository. Requirements: Python 3.12 and the packages in
`requirements-simulation.txt` (NumPy, pandas, SciPy, scikit-learn, db-dtypes and google-cloud-bigquery; the
individualized simulation imports the BigQuery client through the kidney code but sends no query).

```
python3 -m venv pairs-env
source pairs-env/bin/activate
pip install -r requirements-simulation.txt
cd simulation
mkdir -p results
python -B run_simulation.py aoulike 20 4      # main scenario: 20 replicates, 4 worker processes
python -B summarize.py                        # writes results/summary.csv and prints the table
```

`run_simulation.py <scenario> <replicates> <workers>` writes one row per replicate to
`results/replicates_<scenario>.csv` (cohort-only and PP estimates with their standard errors, predictor R2, effective
sample sizes of the reweighted sources). `summarize.py` reports, per scenario, the coverage of the 95% intervals, bias,
mean standard error over the empirical standard deviation and the claimed and real narrowing of the PP interval.
In a fresh environment with only these packages, the demo took about 2 minutes on 4 CPU cores of the All of Us
Workbench and printed the true effect (3.066 percentage points) and, for the cohort-only, PP and residualized PP
estimates, the coverage, bias, SE/SD and narrowing. With 20 replicates the coverages are noisy (Monte Carlo standard error about 5 percentage points); the
article uses 1,000 replicates for this scenario and 400 for the others. A rerun skips replicates that are already in
the results file, so a scenario can be extended.

Full simulation study (Fig. 6 and Supplementary Note 1), from `simulation/` (16 worker processes):

```
python -B run_simulation.py aoulike 1000 16
python -B run_simulation.py noshift 400 16
python -B run_simulation.py strong 400 16
python -B run_simulation.py large 400 16
python -B run_simulation.py outcome_shift 400 16
python -B run_simulation.py outcome_shift_mild 400 16
python -B summarize.py
python -B run_simulation_extensions.py censor_same 400 16
python -B run_simulation_extensions.py censor_longer 400 16
python -B run_simulation_extensions.py macelike 400 16
python -B run_simulation_extensions.py summarize
python -B run_simulation_individual.py kidney 400 16
python -B run_simulation_individual.py kidney_strong 400 16
python -B run_simulation_individual.py kidney_outcome_shift_mild 400 16
python -B summarize_individual.py
python -B standardized_change.py
```

One replicate of the individualized simulation (14,000 study-cohort initiators) takes about 2 minutes on one
core. The scenarios, the data-generating process and the seeds are described in `simulation/README.md`.

## Using the estimators on other data

The estimators are functions on NumPy arrays and do not need All of Us. `simulation/run_simulation.py` (function
`one_rep`) is a complete worked example on synthetic data: replace its data-generating step with your own arrays.

1. Cohort-only estimate. With follow-up time in days, the event indicator, the arm `a` (1 target drug, 0 comparator),
   target weights `w` (for example overlap weights from your propensity score) and the horizon `tau`,
   `estimation_core.km(time, event, a, w, tau)` (in `kidney/population`) returns the risk difference `theta`
   (comparator minus target), its influence contributions (one per row) and the two arm risks;
   `estimation_core.summary(theta, infl, person)` adds the person-clustered standard error, the 95% CI and the two-sided
   P value. For a binary outcome without censoring, `one_rep` computes the overlap-weighted difference and its
   contributions directly.
2. Predictions. Predict the influence contributions from the predictor features `Z` (baseline covariates and summaries
   of follow-up measurements) with any models: out of fold for the cohort rows (matrix `F`, one column per model)
   and for the external rows (matrix `G`). `kidney/population/predict.py` shows the cross-fitting of the article (five
   person folds per arm; LightGBM and TabICL).
3. Transport weights and controls. Put the arrays in a dict `d` with the keys `A`, `Z`, `person_id` and `ow_feature`
   (cohort rows; `ow_feature` is the overlap weight) and `A_pool`, `Z_pool`, `person_pool`, `ow_feature_pool` and
   `source_pool` (external rows; `source_pool` codes the source), and call
   `prediction_powered.source_controls(d, F, G, source, names, honest=False)` for each source, with `names` the
   column names of `Z`. It fits the transport weights of each arm (`transport.guarded_transport`) and returns the
   controls (the prediction differences of the article), the transport diagnostics (the column `valid` is the
   validity check) and the transports. Features named in `EGFR_VALUE_FEATURES` of `config.py` are the value summaries
   that enter the transport only through the follow-up guard;
   set this list, `BIN_FEATURES` and the gates (`SMD_GATE`, `SMD_TOLERANCE`, `TRANSPORT_AUC_GATE`, `VALID_AUC`,
   `VALID_SMD`, `GUARD_Z`, `GUARD_MAX`) for your features.
4. PP estimate. `prediction_powered.pp_estimate(d, components, y, theta)`, with the controls of the valid sources,
   the cohort influence contributions `y` and the cohort-only estimate `theta`, returns the PP estimate and its
   person-clustered standard error; the 95% CI is the estimate plus or minus 1.96 standard errors. With `honest=True`
   in step 3 it gives the residualized PP estimate.
5. Subgroup and individualized effects. Multiply the weights by a subgroup indicator (after refitting the propensity
   score in the subgroup) or by a kernel along a risk score, repeat step 1, and rescale the population predictions
   with `local_estimation.localized_controls` (in `kidney/subgroup_and_individual`). The individualized simulation,
   `simulation/run_simulation_individual.py`, runs these steps with the production code.

## Real-data analyses (All of Us Researcher Workbench)

Requirements:
- An authorized All of Us user with Controlled Tier access and a Controlled Tier workspace with the CDR v8
  (C2024Q3R9) and v9 (C2025Q4R6) datasets. Set `CDR_LABELLED`, `INDEX_LABELLED`, `CDR_UNLABELLED` and
  `INDEX_UNLABELLED` in `kidney/population/config.py`, `cvd/population/config.py` and `weight/population/config.py`
  to the dataset names of your workspace.
- A Workbench app with a GPU for TabICL (we used 16 vCPUs and one NVIDIA T4).
- Three Python environments, called by the `run_all.sh` scripts: the default `python3` of the Workbench
  (`requirements-analysis.txt`), `~/eval_env` for LightGBM (`requirements-lightgbm.txt`) and `~/tab_env` for TabICL
  and the predictor benchmark (Python 3.11; `requirements-tabular-models.txt`).

Run order (each script can be started from any directory):

```
bash kidney/population/run_all.sh                 # about 1 hour
bash kidney/subgroup_and_individual/run_all.sh    # about 35 minutes; needs the population run
bash cvd/population/run_all.sh                    # about 1 hour
bash cvd/subgroup_and_individual/run_all.sh       # about 50 minutes
bash weight/population/run_all.sh                 # about 1 hour
bash weight/subgroup_and_individual/run_all.sh
python3 paper_tables/supplement_tables.py         # from this folder; see paper_tables/README.md for the others
bash prs_sensitivity/run_all.sh                   # about 2 hours; needs the six runs above
```

Row-level intermediate files are written to `~/<outcome>_population_work`, `~/<outcome>_subgroup_and_individual_work`
and `~/prs_work` on the Workbench virtual machine and stay there. The `results/` folders receive aggregate tables only,
in which counts of 1 to 20 are withheld or coarsened. Before you publish any output, check it against the All of Us
Data and Statistics Dissemination Policy.

## Environments

| Environment | Used for | Versions |
|---|---|---|
| default `python3` | cohorts, estimators, transport, subgroups, individualized analyses, tables, simulation | Python 3.12.13, NumPy 2.4.3, pandas 2.3.3, SciPy 1.17.1, scikit-learn 1.8.0, google-cloud-bigquery 3.41.0, db-dtypes 1.4.3, PyArrow 23.0.1 |
| `~/eval_env` | LightGBM predictor | as above, plus LightGBM 4.6.0 |
| `~/tab_env` | TabICL predictor; predictor benchmark | Python 3.11.17, NumPy 2.4.6, pandas 3.0.5, SciPy 1.17.1, scikit-learn 1.9.0, PyArrow 26.0.0, LightGBM 4.7.0, TabICL 2.1.1, PyTorch 2.10.0, TabPFN 8.5.0, TabDPT 1.2.0, rtdl-revisiting-models 0.0.2 |

The pretrained TabICL, TabPFN and TabDPT weights are downloaded from their public releases on first use.

## Licence

To be added at publication, when the code is archived in a DOI-minting repository.

## Acknowledgement

We gratefully acknowledge All of Us participants for their contributions, without whom this research would not have
been possible. We also thank the National Institutes of Health's All of Us Research Program for making available the
participant data examined in this study.
