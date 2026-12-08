# paper_tables

Supplementary tables of the paper that the analysis folders do not write themselves. The scripts read the final
folders `kidney/`, `cvd/` and `weight/` (population and subgroup_and_individual) and, for the first two, their row-level
work directories on the VM (`~/<outcome>_population_work`, `~/<outcome>_subgroup_and_individual_work`). They write
aggregate tables only, and change nothing in the analysis folders.

- `supplement_tables.py`: baseline characteristics, covariate balance, missing data, covariate concepts, and the full
  local and subgroup estimates.
- `cox_comparison.py`: the comparison with Cox regression (one global hazard ratio against the local estimates).
- `benefit_thresholds.py`: the decision groups of the individualized effects with a lower and a higher minimal
  clinically important difference (MCID).
- `implied_coverage.py`: the implied coverage of every PP interval with fixed transport weights, relative to the honest
  variance.
- `predictor_benchmark.py`: the out-of-fold R2 of eight further machine-learning and tabular foundation models for the
  predictions of the PP estimator, alone and combined with the two predictors of the analysis (LightGBM and TabICL).
- `target_reporting.py`: TARGET reporting items 10-12: how follow-up ended in each arm, and the share of missing
  baseline values by drug.
- `calendar_year_sensitivity.py`: the population effects with the overlap weights post-stratified on the calendar year
  of initiation (cohort-only and PP with fixed transport weights), a sensitivity analysis for calendar time.
- `enrolment_timing.py`: the share of study-cohort initiators who enrolled in All of Us after their index date and,
  for the kidney outcome and MACE, the share whose first type 2 diabetes record falls after it (Methods, Study design).
- `summary_data.py`: the summary data of the article, written to `PAIRS_summary_data/` next to `paper_tables/`:
  Supplementary Data 1 (covariate concepts and the SMD of every design column), Supplementary Data 2 (every
  individualized and subgroup estimate), the 81 anchors of the main coordinate of every comparison with the coordinate
  on its original scale, the three estimates with 95% CIs and the decision group of each interval
  (`individualized_intervals.csv`), and the mean and SD of each coordinate (`coordinate_scale.csv`). It needs the
  outputs of `supplement_tables.py`.

## How to run

From `AoU_GLP1_analysis/`:

    python3 paper_tables/supplement_tables.py
    python3 -B paper_tables/cox_comparison.py
    python3 -B paper_tables/benefit_thresholds.py
    python3 -B paper_tables/implied_coverage.py
    ~/tab_env/bin/python -B paper_tables/predictor_benchmark.py
    python3 -B paper_tables/target_reporting.py
    python3 -B paper_tables/calendar_year_sensitivity.py kidney
    python3 -B paper_tables/calendar_year_sensitivity.py cvd
    python3 -B paper_tables/calendar_year_sensitivity.py weight
    python3 -B paper_tables/enrolment_timing.py
    python3 -B paper_tables/summary_data.py

The first two run in about 10 to 15 seconds each, `benefit_thresholds.py` in about a minute and `implied_coverage.py` in
a few seconds; `target_reporting.py` and `summary_data.py` take under a minute each. `calendar_year_sensitivity.py` refits the
transports of every comparison and takes a few minutes per comparison; it reads the row-level work directories
`~/<outcome>_population_work` and imports the analysis code of `<outcome>/population` unchanged. `enrolment_timing.py` takes about a minute (one
BigQuery query for each of the kidney outcome and MACE). They need pandas, numpy, scipy and pyarrow, plus `db_dtypes` for the date columns of the cohort tables; `benefit_thresholds.py` also imports the analysis
code of the three subgroup_and_individual folders. The default `python3` of the workbench has all of these.

`predictor_benchmark.py` runs in the GPU environment `~/tab_env` (Python 3.11, scikit-learn 1.9, TabPFN 8.5 with the v2
regressor checkpoint in `~/.cache/tabpfn`, TabICL 2.1, TabDPT 1.2 with its weights from Hugging Face, rtdl-revisiting-models
0.0.2, PyTorch 2.10) and needs a CUDA GPU. On one T4 it took about 4.5 hours (fitting time: TabPFN 2.0 h, FT-Transformer
2.1 h, TabDPT 13 min, the scikit-learn models 15 min). It caches the out-of-fold predictions of each new model (row
level) in `~/predictor_benchmark_work/` and reuses them; with model names as arguments it runs only those.

## Outputs (`paper_tables/results/`)

| File | Content | Used in |
|---|---|---|
| `baseline_characteristics.csv` | labelled cohort by comparison and arm, unweighted | Supplementary Tables (baseline characteristics) |
| `covariate_balance_summary.csv` | per comparison: design columns, max and mean absolute SMD, columns with absolute SMD of 0.10 or more, before and after overlap weighting | Supplementary Table (balance) |
| `covariate_balance.csv` | SMD of every design column before and after overlap weighting | Supplementary Data 1 |
| `missing_data.csv` | share of missing values of 18 continuous baseline covariates | Supplementary Table (missing data) |
| `covariate_concepts.csv` | concept sets of the propensity score with their OMOP concept ids | Supplementary Data 1 |
| `local_effects.csv` | every local estimate: the 81-anchor grid of the main coordinate and the nine-anchor estimates of every coordinate and bandwidth | Supplementary Data 2 |
| `subgroup_levels.csv` | every subgroup-level estimate, fixed and honest transport weights | Supplementary Data 2 |
| `cox_comparison.csv` | per main analysis: the overlap-weighted hazard ratio, the hazard ratios in the two halves of the horizon, the tests of proportional hazards over time and along the main coordinate, the population and local comparisons with the effect the hazard ratio implies | Supplementary Note (comparison with Cox regression) |
| `cox_local.csv` | per anchor of the 81-point grid: the local estimate (cohort-only and PP), the effect the global hazard ratio implies at the local comparator risk, and their difference | Supplementary Note (comparison with Cox regression) |
| `benefit_thresholds.csv` | per main analysis, threshold set (main, lower, higher) and estimate (noPP, PP fixed, PP honest): the MCID, the share with a conclusive difference (tier 1), the four decision groups and the events prevented per 1,000 | Supplementary Note (sensitivity analyses) |
| `implied_coverage.csv` | every PP interval with fixed transport weights (population effects of every target, subgroup levels, the 81 anchors of the main coordinate): the ratio of the fixed to the honest standard error and the implied coverage | Supplementary Note (sensitivity analyses: honest transport weights) |
| `predictor_benchmark.csv` | per main analysis (weight loss: the 15% target) and predictor set: out-of-fold R2 of each single model, of the stack of LightGBM and TabICL, of that stack plus each other model, and of all ten; fitting time of the new models | Fig. 2e-g; Supplementary Table (predictor benchmark) |
| `target_followup_end.csv` | per comparison and arm: initiators, median follow-up and how follow-up ended (outcome, death, switch, end of observation, administrative end, horizon), counts and shares | Supplementary Table (end of follow-up) |
| `calendar_year_sensitivity_<outcome>.csv` | per main analysis (weight loss: the 15% target): SMD of the index year and effective sample size ratio with the overlap and the year-stratified weights, share of the weight dropped, cohort-only and PP estimates (fixed transport weights) with 95% CIs and narrowing under both weights, sources used, and the check against the published PP estimate | Supplementary Note (sensitivity analyses) |
| `enrolment_timing.csv` | per main analysis (weight loss: the 15% target) and arm (comparator, target, both): share of initiators with no All of Us survey before the index date; for the kidney outcome and MACE, share whose first type 2 diabetes record is after the index date | Methods (Study design) |
| `target_missing_by_drug.csv` | share of missing values of the continuous baseline covariates by drug, for every comparison the drug is part of | Supplementary Table (missing values) |

`summary_data.py` writes `PAIRS_summary_data/` (README with the data dictionary, `supplementary_data_1/`,
`supplementary_data_2/`, `individualized_intervals.csv`, `coordinate_scale.csv`).

## Definitions

- **SMD:** the difference of the arm means, divided by the square root of the mean of the two within-arm variances. It
  is computed on the standardized design matrix of the propensity score, the same definition the balance gate of the
  analysis code uses.
- **Weight-loss design:** the cohort, design matrix and overlap weights are the same for the three weight-loss
  targets. The script checks this.
- **Baseline characteristics:**
  - laboratory values and vital signs are the most recent in the 730 days before or on the index date;
  - race and ethnicity: Hispanic of any race; the other groups are non-Hispanic;
  - follow-up is the time to the outcome or censoring, capped at 1,095 days.
- **Comparison with Cox regression** (`cox_comparison.py`), for the ten main analyses (weight loss: the 15% target),
  on the study cohort with its overlap weights and follow-up capped at the horizon:
  - Cox regression with Breslow ties and a person-cluster sandwich variance (the convention of
    `estimation_core.cluster_se`); the implementation was checked against `statsmodels` PHReg;
  - proportional hazards over time: a treatment effect beta0 + beta1 log(t); along the main coordinate: the product of
    treatment and coordinate;
  - implied effect at a local comparator risk R0: R1 = 1 - (1 - R0)^HR. The local estimates are recomputed with the
    analysis code (`km_arm`) and checked against `decision_grid.csv`;
  - joint test at the 10th, 50th and 90th percentile anchors, fixed before the analysis; Holm adjustment over the ten
    analyses for each test.
- **Lower and higher MCIDs** (`benefit_thresholds.py`), for the ten main analyses (weight loss: the 15% target):
  - half and one and a half times the main MCID of each outcome: kidney outcome and MACE 0.5 and 1.5 percentage points
    (main 1), weight loss 2.5 and 7.5 (main 5);
  - twice the MCID bounds the no-large-difference group, as in the main analysis;
  - the groups are computed by each outcome's `benefit.py` (run in its own process, with the MCID replaced). With the
    main thresholds the output must equal `benefit.csv`; the script asserts this.
- **Implied coverage** (`implied_coverage.py`): 2 Phi(1.96 SE_fixed / SE_honest) - 1, the coverage of the interval with
  fixed transport weights if the honest standard error is the true standard deviation of the estimate; the local anchors
  use the ratio of the CI widths. It is not an observed coverage, as the truth is unknown in real data.
- **Predictor benchmark** (`predictor_benchmark.py`), for the ten main analyses (weight loss: the 15% target):
  - targets, predictor features, person folds, per-arm training on the other four folds, clipping to the 0.25 and
    99.75% quantiles of the training targets and R2 over all cohort episodes are those of each outcome's
    `population/predict.py`; the LightGBM and TabICL out-of-fold predictions are read from the production runs;
  - models: ridge regression (RidgeCV, standardized features), random forest and ExtraTrees (500 trees, minimum leaf 5,
    a third of the features per split), histogram gradient boosting (learning rate 0.05, early stopping), multilayer
    perceptron (256 and 128 units, early stopping, standardized features), TabPFN v2 (8 estimators), TabDPT (8
    ensembles, the whole training set as context, inputs reduced to its 128 features by PCA, the package default) and
    FT-Transformer (rtdl default architecture with 2 blocks, quantile-normal features, early stopping on 10%);
    targets standardized for the neural and foundation models;
  - combinations: least squares with an intercept on the out-of-fold predictions, fitted per arm on four folds and
    applied to the fifth;
  - rule fixed before the run: a model adds to LightGBM and TabICL if it raises the stacked R2 by 0.01 or more.
- **Calendar-year sensitivity** (`calendar_year_sensitivity.py`), for the ten main analyses (weight loss: the 15%
  target): calendar year enters the propensity score but is balanced only through the overlap weights. Within each
  arm the overlap weights are rescaled so that the weighted distribution of the index year equals the pooled
  overlap-weighted distribution of both arms; years present in one arm only get weight zero. The cohort-only estimate
  and its influence contributions are recomputed with `estimation_core.km`. The PP estimate reuses the production
  predictions and transports (fixed transport weights, the sources that pass the validity check) with the new
  influence contributions: the prediction differences do not depend on the cohort weights, so no model is refitted.
  The script first reproduces the published cohort-only and PP estimates.
- **Enrolment timing** (`enrolment_timing.py`): an initiator enrolled after the index date if the covariate
  `preindex_survey_rows` (All of Us survey records before the index date) is zero, so the person had to survive until
  enrolment. The type 2 diabetes records use the concept set of the cohort query (`rank1_ids` in
  `<outcome>/population/cohort.py`, read from the source text) on CDR version 8; the eligibility criterion does not
  require the first record to precede the index date.

## Disclosure

All of Us Data and Statistics Dissemination Policy:

- A share that rests on 1 to 20 episodes is shown as `<=20`.
- Within the race and ethnicity block of an arm, a block that has such a cell has its other cells coarsened. They are
  computed from a count rounded to the nearest 10 (at least 30) and marked `~`, so the withheld cell cannot be
  recovered by subtraction.
- Count columns copied from the analysis folders keep their existing disclosure control. The script asserts that no
  count of 1 to 20 is written.
- The Cox comparison writes estimates and P values only, no counts.
- The threshold sensitivity writes shares only. A row in which a decision group rests on 1 to 20 episodes is withheld
  entirely, as the four groups add up to 100%.
- The implied coverage writes ratios and percentages only, no counts.
- The predictor benchmark writes R2 values and fitting times only.
- The calendar-year sensitivity writes estimates, SMDs and shares only, no counts.
- The enrolment timing writes shares only; a share resting on 1 to 20 initiators, or whose complement does, is withheld.
- The TARGET tables follow the rules above: a count of 1 to 20 is written as `<=20`, and the other reasons of the same
  arm are coarsened to `~`.
- The summary data contain estimates, shares and numbers of design columns only; person and event counts are removed,
  and the script stops if a count column remains.
