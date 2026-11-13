# Cardiovascular population analysis (MACE4): noPP and prediction-powered estimates

Effect of the first-named drug class on major adverse cardiovascular events (MACE4), as a 3-year absolute risk
difference (ARR = risk of the comparator arm - risk of the target arm; positive favours the target arm), for three
comparisons:

| Comparison | Target arm (A = 1) | Comparator arm (A = 0) |
|---|---|---|
| `GLP1_vs_DPP4_SU` | GLP-1 receptor agonists | DPP-4 inhibitors or sulfonylureas |
| `GLP1_vs_SGLT2` | GLP-1 receptor agonists | SGLT2 inhibitors |
| `SGLT2_vs_DPP4_SU` | SGLT2 inhibitors | DPP-4 inhibitors or sulfonylureas |

The pipeline (new-user episodes, propensity-score design, unlabelled sources, predictors, shift correction, PP
estimator) is that of the final kidney population analysis of this project; the eligibility and the outcome are those
of the September 2026 final CVD analysis.

## Design

- **Eligible cohort** (`cohort.py`): adults (18-100 years) with type 2 diabetes and binary sex who newly start a drug of
  the comparison, index date 2013-03-31 to 2023-03-31 and inside the observation period, All of Us CDR v8.
  - Excluded: a qualifying MACE4 event on or before the index date, or an acute (inpatient or emergency) encounter
    linked to a MACE4 component that spans the index date.
  - Outcome, MACE4: acute myocardial infarction, stroke, heart failure or coded sudden cardiac death recorded in an
    inpatient or emergency visit (visit concepts 262, 9201 and 9203 with descendants), linked by visit id, or by date
    when the visit id is missing; the event date is the condition date. The concept rules are those of the September
    2026 code (for example, old myocardial infarction and rheumatic heart failure are not events).
  - Follow-up ends at the earliest of index + 1095 days, 2024-09-30, treatment switch, death and the end of the
    observation period.
  - Baseline covariates: those of the final kidney cohort code (with its corrected uACR units, cardiovascular history
    and blood-pressure drugs), plus
    - the cardiovascular layer of the September 2026 final CVD code: hyperlipidaemia, hypertension, obesity and prior
      myocardial infarction (condition concepts 432867, 320128, 433736 and 4329847 with descendants), antiplatelet,
      lipid-modifying, vitamin-K-antagonist, factor-Xa-inhibitor and direct-thrombin-inhibitor drugs, a recorded
      atherosclerotic cardiovascular disease history (any time, and within 365 days) and prior revascularization;
    - further cardiovascular risk factors and markers of diabetes severity: diabetic neuropathy and retinopathy,
      chronic obstructive pulmonary disease, sleep apnoea, tobacco or nicotine dependence, hypoglycaemia,
      cardiomyopathy, heart valve disorder (condition concepts 376112, 4174977, 255573, 313459, 437264 and 4209423,
      24609, 321319, 4281749 with descendants) and systemic glucocorticoids (ATC H02AB).
  - Baseline eGFR is a covariate, not an eligibility criterion.
- **Labelled cohort**: eligible episodes of persons with whole-genome sequencing data
  (`cb_search_person.has_whole_genome_variant = 1`). Genetic data are used only to define this cohort; no genetic
  variable enters the propensity score, the outcome or the predictors.
- **noPP estimate**: the cohort code's own analysis, run on the labelled cohort (`build_cohort.py labelled`):
  - design matrix (imputation, indicators, scaling) learned in the labelled cohort;
  - propensity score: L2-penalized logistic regression, penalty selected by 5-fold cross-validation in the labelled
    cohort, probabilities clipped to [0.01, 0.99];
  - overlap weights, with the balance and effective-sample-size checks of the cohort code;
  - weighted Kaplan-Meier 3-year risks and their influence contributions;
  - person-cluster standard error; 95% CI = estimate +/- 1.96 SE.
- **Unlabelled data** (same drug class as the arm; outcomes are never built or used):
  1. eligible episodes of persons without whole-genome data;
  2. CDR v9 episodes indexed inside the study window: new participants, and participants who were not eligible in v8.
     Persons with an eligible episode in the same arm are removed.

  Their design matrix is replayed with the labelled cohort's fitted imputation, indicators and scaler. Their
  overlap-weight feature comes from the labelled propensity-score model. CDR v9 follow-up is cut at the v8 data end,
  as for a labelled episode with the same index date.
- **Predictors**: LightGBM and TabICL. They are cross-fitted by person (5 folds, separately per arm) and predict each
  row's influence contribution to the noPP estimate. Predictor features are:
  - the propensity-score features with one meaning in both CDR versions;
  - 36 summaries of the post-index cardiovascular records up to the end of follow-up:
    - per MACE4-component code in any setting, acute visit and revascularization: the number of distinct days and the
      first day;
    - the same for MACE4-component codes recorded on the start day of an acute visit;
    - per cardiac biomarker group (troponin I or T, BNP or NT-proBNP, CK-MB): the number of test days, the maximum log2
      ratio to the upper reference limit (the recorded limit, else a standard limit by analyte and unit), the number of
      days above the limit and the first such day;
    - death in the window, the number of months with a visit, the day of the last visit month, and the window;
  - the overlap weight of the labelled propensity-score model (the influence contributions scale with it).

  These post-index summaries are close to the outcome. They are predictor inputs only: the outcome of an unlabelled
  episode is never built, and the PP estimate stays valid whatever the predictors use.
- **Distribution shift**: each unlabelled source is reweighted to the labelled cohort, separately per arm
  (`transport.py`).
  - Weights: a density ratio from cross-fitted classifiers, clipping, and entropy balancing on the balance set.
  - Gates on the balance set: max |SMD| <= 0.05 and classifier AUC <= 0.55.
  - Post-index summaries and the overlap weight that stay imbalanced beyond chance after weighting (|z| > 2.5) are
    added to the balance set.
  - Validity of every source: weighted classifier AUC <= 0.60 and max |SMD| <= 0.10 on all predictor features in both
    arms (column `valid` of `pp.csv` and the final tables); all sources pass.
- **PP estimate** (`prediction_powered.py`): the noPP estimate minus the jointly optimal combination of the controls of
  both sources and both predictors; person-cluster standard error; 95% CI = estimate +/- 1.96 SE. Two variance
  conventions on the same transports:
  - main analysis, **fixed transport weights**: the transport weights are treated as fixed; the control is the
    prediction;
  - sensitivity analysis, **honest transport weights**: the control is the prediction minus its weighted projection on
    the balance set, so the standard error also accounts for the weights being estimated.

## How to run

On the All of Us workbench (a GPU is needed for TabICL):

```
bash cvd/population/run_all.sh
```

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python3 build_cohort.py labelled` | CDR v8 cohort with outcomes; per comparison the noPP analysis of the labelled cohort (design matrix, propensity score, overlap weights, influence contributions), predictor features, folds, and the features of unlabelled source 1 | ~6 min |
| 2 | `python3 build_cohort.py unlabelled` | CDR v9 cohort without outcomes; unlabelled candidates with features through the labelled fit | ~9 min |
| 3 | `python3 prepare_analysis.py` | labelled cohort and unlabelled pool per comparison | <1 min |
| 4 | `~/eval_env/bin/python predict.py lightgbm`, `~/tab_env/bin/python predict.py tabicl` | cross-fitted predictions | ~3 + ~30 min |
| 5 | `python3 prediction_powered.py` | transport, PP estimate, final tables | ~8 min |

Row-level intermediate files are written to `~/cvd_population_work` and logs to `~/cvd_population_work/logs`. All of
them stay on the workbench.

## Files

| File | Content |
|---|---|
| `config.py` | data sources, study windows, comparisons, seeds, feature lists and method constants |
| `cohort.py` | cohort construction, MACE4 outcome, post-index cardiovascular records, and the design-matrix and propensity-score code (executed by `build_cohort.py`) |
| `estimation_core.py` | estimation functions of the cohort code: propensity-score helpers, overlap-weight balance, weighted Kaplan-Meier risks with influence contributions, person-cluster standard errors, effect summary |
| `features.py` | design-matrix replay, harmonized predictor features, overlap-weight feature, post-index cardiovascular summaries, person folds, reporting helpers |
| `build_cohort.py`, `prepare_analysis.py`, `predict.py`, `prediction_powered.py` | steps 1-5 |
| `transport.py` | shift correction (weights, balance set, guard on the post-index summaries, checks) |
| `results/` | aggregate results (counts from 1 to 20 are shown as `<=20`) |


## Reproducibility

- Inputs: only the All of Us CDR v8 and v9 BigQuery datasets named in `config.py`.
  - Step 2 checks the data end of both versions; the unlabelled windows are shifted by the gap between them.
- Seeds: the propensity-score fit uses the cohort code's seed; person folds, prediction models and transport use the
  seeds in `config.py`. Predictor package versions are saved with the results.
- Rows are sorted by episode before any model is fitted, so the results do not depend on the order in which BigQuery
  returns rows.
- TabICL runs on a GPU, whose arithmetic is not guaranteed to be bit-for-bit repeatable. A rerun from empty work
  directories on the same machine (2026-10-20) reproduced every result file of this folder exactly; in
  `cvd/subgroup_and_individual`, 13 of 15 files were identical and the other two differed only in the honest
  transport weights columns, by floating-point rounding (relative difference below 1e-12).
