# Kidney population analysis: noPP and prediction-powered estimates

Effect of the first-named drug class on a kidney outcome, as a 3-year absolute risk difference
(ARR = risk of the comparator arm - risk of the target arm; positive favours the target arm), for three comparisons:

| Comparison | Target arm (A = 1) | Comparator arm (A = 0) |
|---|---|---|
| `GLP1_vs_DPP4_SU` | GLP-1 receptor agonists | DPP-4 inhibitors or sulfonylureas |
| `GLP1_vs_SGLT2` | GLP-1 receptor agonists | SGLT2 inhibitors |
| `SGLT2_vs_DPP4_SU` | SGLT2 inhibitors | DPP-4 inhibitors or sulfonylureas |

## Design

- **Eligible cohort** (`cohort.py`): adults with type 2 diabetes who newly start a drug of the comparison, index date
  2013-03-31 to 2023-03-31, All of Us CDR v8; the eligibility flow, baseline covariates, propensity-score design
  and follow-up rules of the September 2026 final kidney analysis.
  - Follow-up ends at the earliest of index + 1095 days, 2024-09-30, treatment switch, death and the end of the
    observation period.
  - Outcome: The Lancet Primary Care 2026 eGFR definition with the hard-event composite.
  - Baseline uACR: every result of the direct urine albumin/creatinine ratio concepts (LOINC [Mass Ratio] codes) is
    read as mg/g-equivalent whatever unit is recorded, and converted to mg/mmol (divided by 8.84). Concentration
    units and the dimensionless "ratio" unit are set to missing. This corrects the September code, which converted
    only units named mg/g and left about two thirds of the measured values 8.84 times too high.
  - Cardiovascular history and blood-pressure drugs (added 2026-10-19; not in the September code): history of heart
    failure, ischaemic heart disease (with myocardial infarction and angina, and coronary arteriosclerosis), atrial
    fibrillation, stroke and peripheral arterial disease (condition concepts 316139; 4185932, 317576; 313217; 381316,
    443454; 321052, 3654996, with their descendants), and beta-blockers, calcium-channel blockers, thiazide and
    thiazide-like diuretics and loop diuretics (ATC C07; C08; C03A, C03B, C03EA; C03C, C03EB). They enter the
    propensity score and the predictor and transport features like every other condition and drug of the cohort code.
    Without them the overlap-weighted arms differed in heart-failure history (standardized difference 0.19 in
    GLP1_vs_SGLT2: SGLT2 inhibitor users have more heart failure).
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
  - 21 summaries of the post-index eGFR measurements up to the end of follow-up. First and last values are the mean of
    the measurements on the first and last measurement day.
- **Distribution shift**: each unlabelled source is reweighted to the labelled cohort, separately per arm
  (`transport.py`).
  - Weights: a density ratio from cross-fitted classifiers, clipping, and entropy balancing on the balance set.
  - Gates on the balance set: max |SMD| <= 0.05 and classifier AUC <= 0.55.
  - eGFR-value summaries that stay imbalanced beyond chance after weighting (|z| > 2.5) are added to the balance set.
  - Validity of every source and arm: weighted classifier AUC <= 0.60 and max |SMD| <= 0.10 on all predictor features.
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
bash kidney/population/run_all.sh
```

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python3 build_cohort.py labelled` | CDR v8 cohort with outcomes; per comparison the noPP analysis of the labelled cohort (design matrix, propensity score, overlap weights, influence contributions), predictor features, folds, and the features of unlabelled source 1 | ~8 min |
| 2 | `python3 build_cohort.py unlabelled` | CDR v9 cohort without outcomes; unlabelled candidates with features through the labelled fit | ~20 min |
| 3 | `python3 prepare_analysis.py` | labelled cohort and unlabelled pool per comparison | ~1 min |
| 4 | `~/eval_env/bin/python predict.py lightgbm`, `~/tab_env/bin/python predict.py tabicl` | cross-fitted predictions | ~3 + ~20 min |
| 5 | `python3 prediction_powered.py` | transport, PP estimate, final tables | ~5 min |

Row-level intermediate files are written to `~/kidney_population_work` and logs to `~/kidney_population_work/logs`.
All of them stay on the workbench.

## Files

| File | Content |
|---|---|
| `config.py` | data sources, study windows, comparisons, seeds, feature lists and method constants |
| `cohort.py` | cohort construction and the design-matrix and propensity-score code (executed by `build_cohort.py`) |
| `estimation_core.py` | estimation functions of the cohort code: propensity-score helpers, overlap-weight balance, weighted Kaplan-Meier risks with influence contributions, person-cluster standard errors, effect summary |
| `features.py` | design-matrix replay, harmonized predictor features, overlap-weight feature, post-index eGFR summaries, person folds, reporting helpers |
| `build_cohort.py`, `prepare_analysis.py`, `predict.py`, `prediction_powered.py` | steps 1-5 |
| `transport.py` | shift correction (weights, balance set, eGFR-value guard, checks) |
| `results/` | aggregate results (counts from 1 to 20 are shown as `<=20`) |


## Reproducibility

- Inputs: only the All of Us CDR v8 and v9 BigQuery datasets named in `config.py`.
  - Step 2 checks the data end of both versions; the unlabelled windows are shifted by the gap between them.
- Seeds: the propensity-score fit uses the cohort code's seed; person folds, prediction models and transport use the
  seeds in `config.py`. Predictor package versions are saved with the results.
- Rows are sorted by episode before any model is fitted, and same-day eGFR measurements are averaged, so the eGFR
  summaries do not depend on the order in which BigQuery returns rows.
- TabICL runs on a GPU, whose arithmetic is not bit-for-bit repeatable. A rerun on the same machine (2026-10-20)
  reproduced every file that does not depend on the TabICL predictions exactly, and the PP results (here and in
  `kidney/subgroup_and_individual`) to about 1e-10 percentage points; the rounded final tables were identical.
