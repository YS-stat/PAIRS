# Cardiovascular (MACE4) subgroup and risk-localized ("individual") analyses: noPP and prediction-powered estimates

Heterogeneity of the 3-year absolute risk difference of MACE4 (ARR = risk of the comparator arm - risk of the target
arm, in percentage points; positive favours the target arm) for the three comparisons of `cvd/population`
(`GLP1_vs_DPP4_SU`, `GLP1_vs_SGLT2`, `SGLT2_vs_DPP4_SU`). The cohort, outcome, propensity-score design, unlabelled data,
predictors and transports are those of `cvd/population`. This folder imports its code and reads the outputs of its run
(`~/cvd_population_work`); it depends on nothing else. The design (level refits, gates, bandwidth rule, PP layer) is
that of the final kidney analysis of this project, whose noPP protocol follows the September 2026 final
subgroup/individual analyses and whose PP layer follows the August 2026 subgroup/individualized PP analysis. The
modifiers are those of the September 2026 final CVD subgroup analysis; the main localization coordinate is the AHA
PREVENT equation.

## Design

- **Subgroups** (`subgroup_levels.py`). Five primary modifiers, each built from a raw pre-index column (never an imputed
  value); a row missing the column is excluded from that modifier only:

  | Modifier | Reference level | Designated level |
  |---|---|---|
  | age at index | < 65 | >= 65 years |
  | recorded sex at birth | female | male |
  | prior atherosclerotic cardiovascular disease (recorded before the index date) | absent | present |
  | baseline eGFR | >= 60 | < 60 mL/min/1.73m2 |
  | recorded race and ethnicity | White non-Hispanic | any other recorded group |

  - Inside every level, the cohort code's design is refitted: X assembly, propensity score with the penalty chosen by
    cross-validation, overlap weights. The overlap-weighted 3-year risk difference and its influence contributions are
    then estimated.
  - A level is estimated only with more than 20 persons in each arm.
  - A refitted design that fails the balance gate (max |SMD| >= 0.10 or ESS fraction < 0.25) keeps its estimate as a
    diagnostic.
  - Interaction = designated minus reference. The two levels' influence contributions are stacked with opposite signs
    and clustered by person.
  - Benjamini-Hochberg q values are computed within each comparison (5 tests) and across the branch (15 tests).
  - A contrast is a formal test only if both levels were estimated and passed the gate. Otherwise it is a diagnostic
    (prefix `diagnostic_`) that keeps its slot in the BH family at p = 1 and gets no q value.
- **Race sensitivity analysis**. Race and ethnicity in five levels: White non-Hispanic, Black non-Hispanic, Hispanic of
  any race, Asian non-Hispanic, other recorded non-Hispanic groups.
  - Hispanic ethnicity is read first. Race "None Indicated" is how All of Us records Hispanic participants with no
    separate race.
  - Every level is refitted. Each non-White level is compared with White non-Hispanic (difference and 95% CI);
    descriptive, no test.
- **Risk-localized ("individual") analysis** (`risk_localized.py`).
  - Main coordinate: the American Heart Association PREVENT equation for the 10-year risk of total cardiovascular
    disease (atherosclerotic cardiovascular disease or heart failure; Khan et al., Circulation 2024), with the
    coefficients of the preventr R package 0.12.1 (`prevent.py`). Inputs, all from before the index date: age, sex,
    systolic blood pressure, total and HDL cholesterol, eGFR, HbA1c, urine albumin-to-creatinine ratio (UACR),
    antihypertensive and statin use (dispensed in the year before index) and current smoking (status observation, else
    tobacco-use condition, else survey); diabetes for every episode. The model follows the available optional inputs
    as in the AHA calculator: HbA1c and UACR, the full model (with its term for a missing social deprivation index; All
    of Us releases 3-digit ZIP codes only); one of them, the HbA1c or the UACR model; neither, the base model. Missing
    SBP, cholesterol or eGFR take the labelled median of the comparison; inputs outside the published ranges are set to
    the nearest limit. PREVENT was developed in people without cardiovascular disease; here it ranks every episode by
    baseline cardiovascular prognosis (a recorded atherosclerotic disease history is also a subgroup modifier). No
    outcome of this study enters the coordinate.
  - Sensitivity coordinates, outcome-free: the first principal component of the standardized baseline design matrix,
    and a one-dimensional t-SNE embedding of its first 50 principal components.
  - The local effect at nine quantile anchors (10% to 90%) is the overlap-weighted risk difference in a Gaussian
    neighbourhood of the coordinate, reported with the local comparator risk and the local risk ratio.
  - For every coordinate, the bandwidth is the smallest value of the grid 0.15..1.00 that passes design gates at all
    nine anchors, chosen before any effect is computed (no outcome is used). The next passing bandwidth is a
    sensitivity analysis. The gates:
    - precision: in each arm, a local ESS of at least 20% of the arm's whole-cohort ESS (a local standard error at most
      about 2.2 times the whole-cohort one);
    - balance of the prognostic score (the main coordinate): local |SMD| < 0.10;
    - mean local |SMD| over the baseline covariates < 0.05;
    - no episode with more than 2% of an arm's local weight.
  - Why these gates: the local weights are overlap weights times a kernel of a function of the covariates, so with a
    correct propensity score the arms stay balanced in every neighbourhood in expectation. A residual local imbalance
    biases a local effect through its prognostic part, which the prognostic-score gate checks. The largest
    single-covariate |SMD| and its covariate are reported as diagnostics. The September 2026 code gated it at < 0.15;
    that gate acted mainly as a sample-size gate.
  - It is a localized treatment effect among episodes with a similar baseline prognosis (main coordinate). It is not a
    person-specific effect and not a treatment rule.
- **PP estimates** (`transports.py`, `prediction_powered_local.py`). The estimator of `cvd/population`,
  theta_PP = theta - lambda' C, with the population-trained TabICL and LightGBM predictions of the influence
  contributions as controls and the unlabelled sources of `cvd/population` (eligible episodes without whole-genome
  data, CDR v9 episodes).
  - Subgroup level (the August 2026 subgroup design): the level is embedded in the whole cohort (its influence
    contributions and the controls are zero outside the level); the controls are the population predictions of the
    level's rows, unscaled; the transports are the population transports. A source enters a level only with >= 50
    unlabelled rows of the level per arm.
  - Local effect: controls = population predictions x kernel x arm-mass ratio; the population transport with the
    coordinate and its quintile indicators added to the balance set, one transport per coordinate.
  - A source is used only with a valid transport (weighted classifier AUC <= 0.60 and max |SMD| <= 0.10 on all predictor
    features). With no usable source, PP = noPP.
  - Main analysis: **fixed transport weights** (the transport weights are treated as fixed in the variance).
    Sensitivity analysis: **honest transport weights** (the controls are projected on the transport balance set, so the
    variance also accounts for the weights being estimated). 95% CI = estimate +/- 1.96 SE.

- **Recommendation view** (`decision_support.py`), main coordinate:
  - risk groups (quintiles of the coordinate): comparator and target 3-year risks, local risk ratio, noPP and PP ARR,
    number needed to treat over 3 years (NNT = 100 / ARR in percentage points, with its 95% CI when the ARR interval
    excludes 0), CI narrowing and the precision gain as additional labelled patients ((SE_noPP / SE_PP)^2 - 1);
  - recommendation certainty: the local ARR on 81 anchors (every percentile from 10 to 90) interpolated to every labelled episode;
    for two benefit thresholds, a 3-year NNT below 100 and below 50 (ARR > 1 and > 2 percentage points), the share of
    episodes whose lower 95% limit exceeds the threshold, noPP and PP, and the shares where only one is conclusive.
    Illustrative thresholds, not guideline values; pointwise, correlated intervals.

Step 6, individual benefit (`benefit.py`). Every labelled episode is given the local 3-year risk difference and its 95%
CI from the 81-anchor grid of step 5 (`decision_grid.csv`: the 10th to the 90th percentile of the main coordinate in
steps of 1; the nine decile anchors of step 4 are a subset with identical values) at its own coordinate value,
interpolated as in step 5. With MCID = 1 percentage point (3-year NNT 100) and 2 x MCID = 2 percentage points (the two
benefit thresholds of step 5), each episode is classified, for noPP and both PP variance conventions: tier 1, the CI
excludes 0; tier 2, the CI lies beyond +-MCID; tier 3, the CI lies within +-2 x MCID; unresolved, neither tier 1 nor
tier 3. For the tier-1 episodes: the share that initiated the drug not favoured (treatment gap), the MACE4 events
prevented per 1,000 initiators had they initiated the favoured drug, and the number needed to switch. These tiers and
the 81-anchor local effects are the individual-level results reported in the paper.

## How to run

After `cvd/population/run_all.sh`, on the All of Us workbench:

```
bash cvd/subgroup_and_individual/run_all.sh
```

| Step | Command | What it does |
|---|---|---|
| 1 | `python3 subgroup_levels.py` | refitted design and noPP estimate of every level; the level's unlabelled rows |
| 2 | `python3 risk_localized.py` | localization coordinates, bandwidths, local noPP effects |
| 3 | `python3 transports.py` | population transports and one localized transport per coordinate |
| 4 | `python3 prediction_powered_local.py` | PP estimates, interactions, race differences, local effects, tables |
| 5 | `python3 decision_support.py` | risk groups with NNT, recommendation certainty (main coordinate) |
| 6 | `python3 benefit.py` | individual benefit: decision tiers, treatment gap, MACE4 events prevented per 1,000, number needed to switch (main coordinate) |

Row-level files are written to `~/cvd_subgroup_and_individual_work`. All of them stay on the workbench.


## Files

| File | Content |
|---|---|
| `protocol.py` | modifiers, levels, gates, coordinates, local design, multiplicity, paths |
| `modifiers.py` | level labels from the raw pre-index columns |
| `disclosure.py` | All of Us display rules |
| `local_estimation.py` | design refit, weighted effects and contrasts, sensitivity coordinates, localized controls, transport records |
| `prevent.py` | main localization coordinate: the PREVENT equation and its inputs (queried once, cached in the work folder) |
| `subgroup_levels.py`, `risk_localized.py`, `transports.py`, `prediction_powered_local.py`, `decision_support.py`, `benefit.py` | steps 1-6 |
