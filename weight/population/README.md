# Weight-loss population analysis: noPP and prediction-powered estimates

Probability of reaching a weight-loss target within 1 year (365 days) of starting an anti-obesity drug, as a difference
target minus comparator in percentage points (positive favours the target drug; columns named `ARR_pct` hold this
difference), for three targets and four comparisons:

| Comparison | Target drug (A = 1) | Comparator drug (A = 0) |
|---|---|---|
| `SEMAGLUTIDE_vs_LIRAGLUTIDE` | semaglutide | liraglutide |
| `SEMAGLUTIDE_vs_DULAGLUTIDE` | semaglutide | dulaglutide |
| `SEMAGLUTIDE_vs_PHENTERMINE` | semaglutide | phentermine |
| `LIRAGLUTIDE_vs_PHENTERMINE` | liraglutide | phentermine |

| Target | Event |
|---|---|
| `ge5` | first recorded weight at or below 95% of the baseline weight (>= 5% weight loss) |
| `ge10` | first recorded weight at or below 90% of the baseline weight (>= 10%) |
| `ge15` | first recorded weight at or below 85% of the baseline weight (>= 15%) |

Each comparison x target is one analysis (`config.ANALYSES`, 12 analyses). The pipeline (new-user episodes,
propensity-score design, unlabelled sources, predictors, shift correction, PP estimator) is that of the final kidney
and cardiovascular population analyses of this project; the cohort, eligibility and outcomes are those of the
September 2026 final weight-loss analysis.

## Design

- **Eligible cohort** (`cohort.py`): adults (18-100 years) with binary sex whose first exposure to one of six study
  drugs (semaglutide, liraglutide, dulaglutide, exenatide, tirzepatide, phentermine; RxNorm ingredients with their
  descendants; a single study drug on that day) is the index date, 2013-03-31 to 2023-03-31 and inside the observation
  period, All of Us CDR v8; the arms of a comparison are the persons whose index drug is its target or its comparator.
  - Baseline weight w0: the latest weight in the 90 days before the index date (else, with a height and a recorded BMI,
    BMI x height^2); height: the latest in the 730 days before; BMI = w0 / height^2, else the latest recorded BMI in the
    90 days before. Obesity at baseline (BMI >= 30) is required. Units and plausible ranges as in the September 2026
    code.
  - Type 2 diabetes is neither required nor excluded: a recording on or before the index date is the covariate
    `t2d_pre`.
  - Follow-up ends at the earliest of index + 1095 days, 2024-09-30, the comparator's start of the target drug, death
    and the end of the observation period; the estimand is read at day 365.
  - Baseline covariates: those of the final cardiovascular cohort code (kidney and cardiovascular history, labs,
    drugs, utilization, socioeconomic and survey items; corrected uACR units), the weight-related roots of the
    September 2026 code (pregnancy, cachexia, depression, hyper- and hypothyroidism, malignancy, antipsychotics,
    glucocorticoids, other anti-obesity drugs, bariatric surgery), steatotic liver disease, polycystic ovary syndrome,
    osteoarthritis, anorexia and bulimia nervosa and antidepressants; baseline weight, its lag before the index date,
    height and BMI. Drug windows end the day before the index date, so no study drug enters the history of a new user;
    DPP-4 inhibitors, sulfonylureas and oral combinations are diabetes-treatment history here.
- **Labelled cohort**: eligible episodes of persons with whole-genome sequencing data
  (`cb_search_person.has_whole_genome_variant = 1`) whose baseline weight was measured within `LABELLED_W0_DAYS` = 30
  days before the index date. The weight-loss outcome is a percentage of the baseline weight, so the labels are those
  anchored to a contemporaneous baseline. Genetic data are used only to define this cohort.
- **noPP estimate**: the cohort code's own analysis, run on the labelled cohort (`build_cohort.py labelled`):
  - design matrix (imputation, indicators, scaling) learned in the labelled cohort;
  - propensity score: L2-penalized logistic regression with the penalty of the September 2026 weight code, the
    smallest C of the grid whose overlap weights pass the balance gate (max |SMD| < 0.10 and ESS fraction >= 0.25); the
    study drugs entered the market in different years, and the cross-validated log-loss choice leaves calendar time
    imbalanced. Probabilities clipped to [0.01, 0.99];
  - overlap weights, with the balance and effective-sample-size checks of the cohort code;
  - weighted Kaplan-Meier probability of reaching each target by day 365 and its influence contributions;
  - person-cluster standard error; 95% CI = estimate +/- 1.96 SE.
- **Unlabelled data** (same drug as the arm; outcomes are never built or used):
  1. the other eligible CDR v8 episodes: persons without whole-genome data, or with a baseline weight measured 31 to
     90 days before the index date;
  2. CDR v9 episodes indexed inside the study window: new participants, and participants who were not eligible in v8.
     Persons with an eligible episode in the same arm are removed.

  Their design matrix is replayed with the labelled cohort's fitted imputation, indicators and scaler. Their
  overlap-weight feature comes from the labelled propensity-score model. CDR v9 follow-up is cut at the v8 data end,
  as for a labelled episode with the same index date.
- **Predictors**: LightGBM and TabICL. They are cross-fitted by person (5 folds, separately per arm) and predict each
  row's influence contribution to the noPP estimate. Predictor features are:
  - the propensity-score features with one meaning in both CDR versions, without the baseline-weight lag (it defines
    the labelled cohort) and without record counts (numbers of condition, drug and procedure records follow the data
    volume of a CDR version; their presence indicators stay);
  - 29 post-index summaries up to the end of follow-up: recorded weights relative to w0 (number of weight days, first
    and last day, minimum ratio and its day, last ratio overall, in days 1-91, 92-182, 183-273, 274-365 and after day
    365), per biomarker (HbA1c, glucose, triglycerides, HDL, LDL and total cholesterol, systolic blood pressure) the
    number of test days and the last value, death, months with a visit, last visit month and the follow-up window;
  - the overlap weight.

  The post-index weights are close to the outcome; they are predictor inputs only, and the outcome of an unlabelled
  episode is never built.
- **Distribution shift**: each unlabelled source is reweighted to the labelled cohort, separately per arm
  (`transport.py`).
  - Weights: a density ratio from cross-fitted classifiers, clipping, and entropy balancing on the balance set.
  - Balance set: every predictor feature except the post-index value summaries (weight ratios and the day of the
    minimum, last biomarker values, death), so the measurement-process summaries (numbers of weight and test days,
    first and last weight day, visits, window) are in it; quintile indicators of the index year, age, baseline eGFR
    and BMI, the window, the visit months, the last visit, the number of weight days and the first and last weight
    day; the overlap weight with its quintile indicators.
  - Gates on the balance set: max |SMD| <= 0.05 and classifier AUC <= 0.55.
  - Value summaries that stay imbalanced after weighting (|z| > 2.5, or a weighted |SMD| above 0.08) are added to the
    balance set (at most 6), and the weights are recomputed.
  - Validity of every source: weighted classifier AUC <= 0.60 and max |SMD| <= 0.10 on all predictor features in both
    arms. A source is borrowed from only when it is valid in both arms (column `sources` of `pp.csv` and the final
    tables); with no valid source the PP estimate is the noPP estimate.
- **PP estimate** (`prediction_powered.py`): the noPP estimate minus the jointly optimal combination of the controls of
  the valid sources and both predictors; person-cluster standard error; 95% CI = estimate +/- 1.96 SE. Two variance
  conventions on the same transports:
  - main analysis, **fixed transport weights**: the transport weights are treated as fixed; the control is the
    prediction;
  - sensitivity analysis, **honest transport weights**: the control is the prediction minus its weighted projection on
    the balance set, so the standard error also accounts for the weights being estimated.

## How to run

On the All of Us workbench (a GPU is needed for TabICL):

```
bash weight/population/run_all.sh
```

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python3 build_cohort.py labelled` | CDR v8 cohort with outcomes; per analysis the noPP analysis of the labelled cohort (design matrix, propensity score, overlap weights, influence contributions), predictor features, folds, and the features of unlabelled source 1 | ~6 min |
| 2 | `python3 build_cohort.py unlabelled` | CDR v9 cohort without outcomes; unlabelled candidates with features through the labelled fit | ~12 min |
| 3 | `python3 prepare_analysis.py` | labelled cohort and unlabelled pool per analysis | ~1 min |
| 4 | `~/eval_env/bin/python predict.py lightgbm`, `~/tab_env/bin/python predict.py tabicl` | cross-fitted predictions | ~6 + ~25 min |
| 5 | `python3 prediction_powered.py` | transport, PP estimate, final tables | ~18 min |

Row-level intermediate files are written to `~/weight_population_work` and logs to `~/weight_population_work/logs`.
All of them stay on the workbench.

## Files

| File | Content |
|---|---|
| `config.py` | data sources, study windows, comparisons, targets, seeds, labelled-cohort rule, feature lists and method constants |
| `cohort.py` | cohort construction, outcomes, post-index extracts and the design-matrix and propensity-score code (executed by `build_cohort.py`) |
| `estimation_core.py` | estimation functions of the cohort code: propensity-score helpers, overlap-weight balance, weighted Kaplan-Meier risks with influence contributions, person-cluster standard errors, effect summary |
| `features.py` | design-matrix replay, harmonized predictor features, overlap-weight feature, post-index weight and biomarker summaries, person folds, reporting helpers |
| `build_cohort.py`, `prepare_analysis.py`, `predict.py`, `prediction_powered.py` | steps 1-5 |
| `transport.py` | shift correction (weights, balance set, value guard, checks) |
| `results/` | aggregate results (counts from 1 to 20 are shown as `<=20`) |


## Reproducibility

- Inputs: only the All of Us CDR v8 and v9 BigQuery datasets named in `config.py`.
  - Step 2 checks the data end of both versions; the unlabelled windows are shifted by the gap between them.
- Seeds: the propensity-score fit uses the cohort code's seed; person folds, prediction models and transport use the
  seeds in `config.py`. Predictor package versions are saved with the results.
- Rows are sorted by episode before any model is fitted, and same-day measurements are summarized per day, so the
  post-index summaries do not depend on the order in which BigQuery returns rows.
- TabICL runs on a GPU, whose arithmetic is not guaranteed to be bit-for-bit repeatable. A rerun from empty work
  directories on the same machine (2026-10-22) reproduced every result file of this folder and of
  `weight/subgroup_and_individual` exactly (24 of 24 files), including the PP files that depend on the TabICL
  predictions.
