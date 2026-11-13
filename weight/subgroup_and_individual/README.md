# Weight-loss subgroup and BMI-localized ("individual") analyses: noPP and prediction-powered estimates

Heterogeneity of the difference in the probability of reaching a weight-loss target within 1 year (365 days), target
minus comparator in percentage points (positive favours the target drug), for the 12 analyses of `weight/population`
(4 comparisons x 3 targets: `SEMAGLUTIDE_vs_LIRAGLUTIDE`, `SEMAGLUTIDE_vs_DULAGLUTIDE`, `SEMAGLUTIDE_vs_PHENTERMINE`,
`LIRAGLUTIDE_vs_PHENTERMINE`; >= 5%, >= 10% and >= 15% weight loss). The cohort, outcomes, propensity-score design,
unlabelled data, predictors and transports are those of `weight/population`. This folder imports its code and reads
the outputs of its run (`~/weight_population_work`); it depends on nothing else. The design is that of the final kidney
and cardiovascular subgroup/individual analyses of this project, with the modifiers of the September 2026 final weight
subgroup analysis; the PP layer follows the August 2026 subgroup/individualized PP analysis.

## Design

- **Subgroups** (`subgroup_levels.py`). Five primary modifiers, each built from a raw pre-index column (never an imputed
  value); a row missing the column is excluded from that modifier only:

  | Modifier | Reference level | Designated level |
  |---|---|---|
  | type 2 diabetes recorded on or before the index date | absent | present |
  | recorded sex at birth | female | male |
  | age at index | < 65 | >= 65 years |
  | baseline BMI | 30 to < 35 | >= 35 kg/m2 |
  | recorded race and ethnicity | White non-Hispanic | any other recorded group |

  - Inside every level, the cohort code's design is refitted: X assembly, propensity score with the penalty of the
    cohort code (the smallest C whose overlap weights pass the balance gate), overlap weights. The overlap-weighted
    difference in the probability of reaching the target by day 365 and its influence contributions are then estimated.
  - A level is estimated only with more than 20 persons in each arm.
  - A refitted design that fails the balance gate (max |SMD| >= 0.10 or ESS fraction < 0.25) keeps its estimate as a
    diagnostic.
  - Interaction = designated minus reference. The two levels' influence contributions are stacked with opposite signs
    and clustered by person.
  - Benjamini-Hochberg q values are computed within each analysis (5 tests) and across the branch (12 x 5 = 60 tests).
  - A contrast is a formal test only if both levels were estimated and passed the gate. Otherwise it is a diagnostic
    (prefix `diagnostic_`) that keeps its slot in the BH family at p = 1 and gets no q value.
- **Race sensitivity analysis**. Race and ethnicity in five levels: White non-Hispanic, Black non-Hispanic, Hispanic of
  any race, Asian non-Hispanic, other recorded non-Hispanic groups.
  - Hispanic ethnicity is read first. Race "None Indicated" is how All of Us records Hispanic participants with no
    separate race.
  - Every level is refitted. Each non-White level is compared with White non-Hispanic (difference and 95% CI);
    descriptive, no test.
- **BMI-localized ("individual") analysis** (`risk_localized.py`).
  - Main coordinate: baseline BMI on the log scale (`bmi.py`), standardized with the labelled mean and standard
    deviation of the comparison. BMI is that of the cohort code (baseline weight / height^2, else the latest recorded
    BMI in the 90 days before the index date); every eligible episode has one (BMI >= 30 is an eligibility criterion).
    BMI is the World Health Organization measure of obesity severity and the axis along which anti-obesity drugs are
    indicated. No published equation predicts the weight-loss response from baseline data alone, so the coordinate is
    a clinical profile, not a risk score. No outcome of this study enters it.
  - Sensitivity coordinates, outcome-free: the first principal component of the standardized baseline design matrix,
    and a one-dimensional t-SNE embedding of its first 50 principal components (each oriented to correlate positively
    with BMI).
  - The local effect at nine quantile anchors (10% to 90%; for the main coordinate, BMI deciles) is the overlap-weighted
    difference in a Gaussian neighbourhood of the coordinate, reported with the local comparator probability and the
    local ratio of the two probabilities.
  - For every coordinate, the bandwidth is the smallest value of the grid 0.15..1.00 that passes design gates at all
    nine anchors, chosen before any effect is computed (no outcome is used). The next passing bandwidth is a
    sensitivity analysis. The gates:
    - precision: in each arm, a local ESS of at least 20% of the arm's whole-cohort ESS (a local standard error at most
      about 2.2 times the whole-cohort one);
    - balance of the main coordinate (BMI): local |SMD| < 0.10;
    - mean local |SMD| over the baseline covariates < 0.05;
    - no episode with more than 2% of an arm's local weight.
  - Why these gates: the local weights are overlap weights times a kernel of a function of the covariates, so with a
    correct propensity score the arms stay balanced in every neighbourhood in expectation. A residual local imbalance
    can bias a local effect, which the gates check. The largest single-covariate |SMD| and its covariate are reported
    as diagnostics.
  - It is a localized treatment effect among episodes with a similar baseline BMI (main coordinate). It is not a
    person-specific effect and not a treatment rule.
- **PP estimates** (`transports.py`, `prediction_powered_local.py`). The estimator of `weight/population`,
  theta_PP = theta - lambda' C, with the population-trained TabICL and LightGBM predictions of the influence
  contributions as controls and the unlabelled sources of `weight/population` (the other eligible CDR v8 episodes;
  CDR v9 episodes).
  - Subgroup level (the August 2026 subgroup design): the level is embedded in the whole cohort (its influence
    contributions and the controls are zero outside the level); the controls are the population predictions of the
    level's rows, unscaled; the transports are the population transports. A source enters a level only with >= 50
    unlabelled rows of the level per arm.
  - Local effect: controls = population predictions x kernel x arm-mass ratio; the population transport with the
    coordinate and its quintile indicators added to the balance set, one transport per coordinate.
  - A source is used only with a valid transport (weighted classifier AUC <= 0.60 and max |SMD| <= 0.10 on all predictor
    features, in both arms). With no usable source, PP = noPP.
  - Main analysis: **fixed transport weights** (the transport weights are treated as fixed in the variance).
    Sensitivity analysis: **honest transport weights** (the controls are projected on the transport balance set, so the
    variance also accounts for the weights being estimated). 95% CI = estimate +/- 1.96 SE.
- **Recommendation view** (`decision_support.py`), main coordinate:
  - BMI groups (quintiles of the coordinate): comparator and target probabilities of reaching the target by day 365,
    their ratio, noPP and PP differences, the number needed to treat for one more person to reach the target within a
    year (NNT = 100 / difference in percentage points, with its 95% CI when the interval excludes 0), CI narrowing and
    the precision gain as additional labelled patients ((SE_noPP / SE_PP)^2 - 1);
  - recommendation certainty: the local difference on 81 anchors (every percentile from 10 to 90) interpolated to every labelled
    episode; for two benefit thresholds, a 1-year NNT below 20 and below 10 (difference > 5 and > 10 percentage points),
    the share of episodes whose lower 95% limit exceeds the threshold, noPP and PP, and the shares where only one is
    conclusive. Illustrative thresholds, not guideline values; pointwise, correlated intervals.

Step 6, individual benefit (`benefit.py`). Every labelled episode is given the local difference in the probability of
the weight-loss response and its 95% CI from the 81-anchor grid of step 5 (`decision_grid.csv`: the 10th to the 90th
percentile of the main coordinate in steps of 1; the nine decile anchors of step 4 are a subset with identical values)
at its own coordinate value, interpolated as in step 5. With MCID = 5 percentage points (1-year NNT 20) and 2 x MCID =
10 percentage points (the two benefit thresholds of step 5), each episode is classified, for noPP and both PP variance
conventions: tier 1, the CI excludes 0; tier 2, the CI lies beyond +-MCID; tier 3, the CI lies within +-2 x MCID;
unresolved, neither tier 1 nor tier 3. For the tier-1 episodes: the share that initiated the drug not favoured
(treatment gap), the additional responders per 1,000 initiators had they initiated the favoured drug, and the number
needed to switch. These tiers and the 81-anchor local effects are the individual-level results reported in the paper.
The >=15% weight-loss response is the main analysis; the >=5% and >=10% responses are sensitivity analyses.

## How to run

After `weight/population/run_all.sh`, on the All of Us workbench:

```
bash weight/subgroup_and_individual/run_all.sh
```

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python3 subgroup_levels.py` | refitted design and noPP estimate of every level; the level's unlabelled rows | ~8 min |
| 2 | `python3 risk_localized.py` | localization coordinates, bandwidths, local noPP effects | ~3 min |
| 3 | `python3 transports.py` | population transports and one localized transport per coordinate | ~67 min |
| 4 | `python3 prediction_powered_local.py` | PP estimates, interactions, race differences, local effects, tables | ~4 min |
| 5 | `python3 decision_support.py` | BMI groups with NNT, recommendation certainty (main coordinate) | ~2 min |
| 6 | `python3 benefit.py` | individual benefit: decision tiers, treatment gap, additional responders per 1,000, number needed to switch (main coordinate) | < 1 min |

Row-level files are written to `~/weight_subgroup_and_individual_work`. All of them stay on the workbench.


## Files

| File | Content |
|---|---|
| `protocol.py` | modifiers, levels, gates, coordinates, local design, multiplicity, paths |
| `modifiers.py` | level labels from the raw pre-index columns |
| `disclosure.py` | All of Us display rules |
| `local_estimation.py` | design refit, weighted effects and contrasts, sensitivity coordinates, localized controls, transport records |
| `bmi.py` | main localization coordinate: baseline BMI on the log scale |
| `subgroup_levels.py`, `risk_localized.py`, `transports.py`, `prediction_powered_local.py`, `decision_support.py`, `benefit.py` | steps 1-6 |
| `run_all.sh` | steps 1-6 in order |

## Reproducibility

- Inputs: only the outputs of the `weight/population` run (`~/weight_population_work`) and its code.
- Seeds: the propensity-score refits use the cohort code's seed; t-SNE, transports and folds use the seeds in
  `protocol.py` and `weight/population/config.py`.
- The population predictions come from TabICL on a GPU, whose arithmetic is not bit-for-bit repeatable; PP results can
  differ in the last digits between runs.
