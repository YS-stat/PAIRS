# Coverage simulation of the prediction-powered estimate

Purpose: on simulated data with a known truth, measure the 95% CI coverage and the real precision gain of the
prediction-powered (PP) estimate when the transport weights are estimated. Three intervals are compared: noPP, PP with
fixed transport weights (the main analysis of the paper) and PP with honest transport weights (the sensitivity
analysis). No All of Us data are used or read.

## What runs

- `run_simulation.py` imports the production code of `../kidney/population` unchanged: `prediction_powered`
  (`source_controls`, `pp_estimate`), `features.person_folds` and `config.SEED`, i.e. the G3 transport (cross-fitted
  density ratio, clip grid, tolerance entropy balancing, value-feature guard) and the PP estimator with its fixed and
  honest variances. `estimation_core` is replaced by a stub that holds a copy of its `cluster_se` (same formula), so no
  other production module is loaded.
- Production module hashes (sha256, first 8): prediction_powered 5329b606, transport 1f51db94, config 1d295f7f,
  features 475a73f3; estimation_core b305dee5 (only `cluster_se` copied).
- `summarize.py` reads the replicate files and writes `results/summary.csv`.

## Data-generating process (kidney-like)

- Labelled cohort n = 4,000: 8 baseline covariates (age, sex, eGFR, index year, HbA1c, BMI, prior CVD, noise),
  treatment from a logistic propensity score, binary 3-year outcome with a baseline risk of about 10%.
- Predictor features: the baseline covariates plus post-index eGFR summaries named as in the production code. Value
  features egfr_min, ratio_min, any_low, n_low (guarded by G3); process features n_egfr, last_day.
- Two external sources of the same drugs with covariate shift (age, eGFR, calendar year and other risk factors move
  with the shift parameter). Their outcomes are generated only to build the features and are never used.
- Estimand: overlap-weighted risk difference (comparator minus target) under the true propensity score, 3.066 pp
  (Monte Carlo, 2,000,000 draws).
- Analysis as in production: propensity score by LogisticRegressionCV clipped to [0.01, 0.99]; overlap weights;
  influence contributions psi; two cross-fitted predictors of psi per arm (gradient boosting and ridge, 5 person
  folds) used as a vector control; transport per source and arm; PP estimate with fixed and honest variances.

## Scenarios

| Scenario | Source 1 rows, shift | Source 2 rows, shift | Note | Replicates |
|---|---|---|---|---|
| aoulike | 1,000, 0.25 | 2,000, 0.6 | external/cohort 0.75, mild shift, like the final design | 1,000 |
| noshift | 1,000, 0 | 2,000, 0 | no covariate shift | 400 |
| strong | 1,000, 0.8 | 2,000, 1.2 | strong covariate shift | 400 |
| large | 4,000, 0.25 | 8,000, 0.6 | external/cohort 3 | 400 |
| outcome_shift | 1,000, 0.25 | 2,000, 0.6 | external outcome risk +0.5 on the logit scale: the transport assumption is violated | 400 |
| outcome_shift_mild | 1,000, 0.25 | 2,000, 0.6 | external outcome risk +0.2 on the logit scale (milder violation) | 400 |

Replicate r of the k-th scenario in `SCENARIOS` uses `numpy.random.default_rng(1000003 * (k + 1) + r)`. A rerun skips
the replicates already in the results file, so a scenario can be extended (aoulike: 400, then 600 more).

## How to run

```
cd simulation
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py aoulike 1000 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py noshift 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py strong 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py large 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py outcome_shift 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation.py outcome_shift_mild 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore summarize.py
```

Arguments: scenario, number of replicates, worker processes. `-B` keeps `__pycache__` out of `kidney/population`.
`OMP_NUM_THREADS=1` is set before numpy is imported, so each worker uses one thread.

## Outputs

- `results/replicates_<scenario>.csv`: one row per replicate with the noPP estimate and SE (`theta`, `se0`), the PP
  estimates and SEs (`theta_fixed`, `se_fixed`, `theta_honest`, `se_honest`), predictor R2 (`r2_hgb`, `r2_ridge`),
  transport effective sample sizes (`ess_s<source>_a<arm>`) and the number of guarded value features
  (`guard_s<source>_a<arm>`).
- `results/summary.csv`: per scenario, coverage with its Monte Carlo SE, bias, mean SE / empirical SD, claimed
  narrowing (1 - mean PP SE / mean noPP SE), real narrowing (1 - SD of the PP estimates / SD of the noPP estimates),
  median SE ratio fixed/honest, the rule-of-thumb narrowing 1 - sqrt(1 - R2 E / (E + n)) and diagnostics.

## Environment and provenance

- All of Us Researcher Workbench Jupyter app, 16 CPUs; Python 3.12.13, pandas 2.3.3, numpy 2.4.3, scipy 1.17.1,
  scikit-learn 1.8.0. About 2.5 s per aoulike replicate with 16 workers.
- run_simulation.py sha256 fef1a1f17cf3; summarize.py 4c211747a7b9.
- Scenarios were appended while the runs went on: aoulike replicates 0-399 ran with b4536bc7fb7f; noshift, strong,
  large and outcome_shift with 24fb422fe724; aoulike 400-999 and outcome_shift_mild with the current script. The edits
  only append scenarios (seeds use a scenario's position, and the outcome shift is zero elsewhere); replicate 0 of
  aoulike is reproduced exactly by the later script.

## Results (results/summary.csv)

True overlap-weighted risk difference 3.066 pp. Predictor R2 0.81 (gradient boosting) and 0.71 (ridge) in every
scenario. Coverage of the 95% CIs; Monte Carlo SE 0.6-0.7 points with 1,000 replicates and 0.9-1.7 points with 400.
Claimed narrowing = 1 - mean PP SE / mean noPP SE; real narrowing = 1 - SD of the PP estimates / SD of the noPP
estimates.

| Scenario | Replicates | noPP | PP fixed | PP honest | SE fixed/honest | Fixed: claimed / real narrowing | Honest: claimed / real narrowing |
|---|---|---|---|---|---|---|---|
| aoulike | 1,000 | 96.0% | 94.8% | 94.9% | 0.972 | 18.4% / 15.7% | 15.8% / 13.8% |
| noshift | 400 | 93.8% | 93.5% | 94.5% | 0.972 | 18.9% / 17.5% | 16.4% / 15.5% |
| strong | 400 | 96.5% | 94.0% | 94.8% | 0.985 | 14.7% / 4.8% | 13.3% / 7.7% |
| large | 400 | 93.5% | 92.2% | 94.3% | 0.907 | 36.8% / 32.8% | 29.7% / 29.2% |
| outcome_shift | 400 | 94.5% | 86.3% | 90.0% | 0.848 | 19.1% / -4.5% | 4.7% / -9.8% |
| outcome_shift_mild | 400 | 96.0% | 93.5% | 94.5% | 0.954 | 17.7% / 8.2% | 12.9% / 3.9% |

The noPP estimator has the same distribution in every scenario (the cohort is generated identically), so its
coverage range 93.5-96.5% shows the Monte Carlo noise. Bias is below 0.1 pp except under the mild outcome shift
(+0.11 to +0.14 pp).

- External sources that follow the cohort's outcome model (aoulike, noshift, strong, large): both PP intervals keep
  coverage near 95% (fixed 92.2-94.8%, honest 94.3-94.9%). The PP estimate is really more precise: by 14-18% with no
  or mild covariate shift, 29-33% with three times as much external data, and only 5-8% under strong covariate shift. The
  fixed SE is close to the honest SE (ratio 0.97-0.985) except with a large external pool (0.91), where the honest
  interval is the better calibrated one.
- External sources with a different outcome model (outcome_shift): the value-feature guard fires in every replicate
  and keeps the estimate unbiased, but the precision gain disappears and both intervals under-cover (fixed 86%, honest
  90%). A low SE ratio fixed/honest (0.85) and a guard that always fires flag this situation.
- A milder outcome shift (outcome_shift_mild, +0.2 on the logit scale): the guard fires in half of the replicates,
  a small bias appears (+0.14 pp fixed, +0.11 pp honest), the real gain shrinks to 8% (fixed) and 4% (honest), and
  coverage stays near nominal (93.5%, 94.5%); SE ratio fixed/honest 0.954.
- The rule-of-thumb narrowing tracks the claimed narrowing within 1-2 points but overstates the real gain under
  strong covariate shift or a violated transport assumption.

## Individual-level simulation (run_simulation_individual.py, summarize_individual.py)

Purpose: the coverage and the real precision gain of the PP estimates at the individual (risk-localized) level, with
the population estimate and two subgroup levels of the same replicates, at the size of the kidney analysis.

What runs: the production code of kidney/population and kidney/subgroup_and_individual, imported unchanged:
local_estimation.weighted_effect (estimation_core.km and summary) for every noPP estimate; transports.transport_all and
with_coordinate for the population transports and the transports with the coordinate in the balance set;
risk_localized.choose_bandwidth (bandwidth grid and the four design gates of protocol.py);
local_estimation.localized_controls and prediction_powered_local.localized_pp for every PP estimate (fixed and honest
transport weights); local_estimation.contrast for the difference between the levels. estimation_core is the
production module (the stub of run_simulation.py is not used).

Design per replicate:
- 14,000 labelled rows and external sources of 3,300 and 6,500 rows (the kidney sizes), with the data-generating
  process of run_simulation.py; no censoring before 1,095 days.
- Population: noPP, two cross-fitted predictors of its influence contributions (gradient boosting and ridge), G3
  transports of both sources, PP with fixed and honest transport weights.
- Subgroup: baseline eGFR < 60 and >= 60, propensity score refitted within the level, the August 2026 subgroup PP
  design (level embedded in the cohort, population transports), and the difference between the levels.
- Individual: coordinate = a published-type prognostic score (a fixed logistic equation of the comparator risk that
  differs from the true outcome model), standardized logit, pool standardized with the labelled mean and SD; bandwidth
  chosen by the production gates; nine anchors at the deciles; local PP with the coordinate added to the transport
  balance set; a source is borrowed only when its transport is valid.
- Truth: overlap-weighted risk differences under the true propensity score on a fixed Monte Carlo sample of 1,000,000
  rows, at the replicate's own anchors and bandwidth.
- Simplifications against the real analysis: gradient boosting and ridge instead of TabICL and LightGBM; no censoring;
  the coordinate has no missing inputs.

Scenarios (400 replicates each; replicate r of the k-th scenario uses default_rng(2000003 * (k + 1) + r)):
kidney (source shifts 0.25 / 0.6), kidney_strong (0.8 / 1.2), kidney_outcome_shift_mild (as kidney, external outcome
risk +0.2 on the logit scale).

```
cd simulation
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_individual.py kidney 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_individual.py kidney_strong 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_individual.py kidney_outcome_shift_mild 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore summarize_individual.py
```

About 12 s per replicate with 16 workers (about 200 s per replicate in each worker).

Outputs: results/individual_<scenario>.csv (13 rows per replicate: population, the two levels, their difference and
the nine anchors, with truth, estimates, SEs, borrowed sources, local ESS, bandwidth, transport validity, guard counts
and run time) and results/summary_individual.csv (per target: coverage with its Monte Carlo SE clustered by replicate,
bias, SE / SD of the errors, claimed and real narrowing; per anchor also the local ESS and the share with both sources
borrowed). Hashes: run_simulation_individual.py 90b0cb880709, summarize_individual.py ca66ad0b18cb.

Results (coverage noPP / PP fixed / PP honest; narrowing claimed / real, PP fixed):

| Scenario | Target | Coverage noPP / PP fixed / PP honest | PP fixed: claimed / real narrowing |
|---|---|---|---|
| kidney | population | 0.950 / 0.948 / 0.955 | 18.4% / 13.5% |
| kidney | eGFR < 60 / >= 60 | 0.945 / 0.943 / 0.948; 0.945 / 0.945 / 0.948 | 17.7% / 17.4%; 17.5% / 14.2% |
| kidney | level difference | 0.953 / 0.948 / 0.950 | 17.8% / 18.3% |
| kidney | 9 anchors (range; pooled) | fixed 0.938-0.965; pooled 0.953 / 0.951 / 0.945 | 16.8% / 17.1% |
| kidney_strong | population | 0.943 / 0.932 / 0.932 | 14.5% / 11.4% |
| kidney_strong | eGFR < 60 / >= 60 | 0.963 / 0.950 / 0.935; 0.945 / 0.943 / 0.935 | 14.5% / 10.8%; 13.7% / 12.7% |
| kidney_strong | 9 anchors (range; pooled) | fixed 0.932-0.960; pooled 0.941 / 0.943 / 0.933 | 13.2% / 13.3% |
| kidney_outcome_shift_mild | population | 0.950 / 0.890 / 0.892 | 18.2% / -1.6% |
| kidney_outcome_shift_mild | eGFR < 60 / >= 60 | 0.968 / 0.945 / 0.943; 0.932 / 0.890 / 0.892 | 17.6% / 13.4%; 17.4% / -0.1% |
| kidney_outcome_shift_mild | 9 anchors (range; pooled) | fixed 0.900-0.943; pooled 0.951 / 0.920 / 0.914 | 16.7% / 7.7% |

Monte Carlo SE about 1.1 points per target and 0.6 points for the pooled anchors (clustered by replicate). Bias is
below 0.13 pp everywhere except PP fixed in the eGFR < 60 level and the level difference of kidney (0.28-0.29 pp).
The local design was supported in every replicate (bandwidth 0.4 in 1,199 of 1,200 replicates); every transport
passed the validity check.

- Transport assumption holds (kidney, kidney_strong): the individual-level PP intervals cover about 95% at every
  anchor (PP fixed SE / SD 0.93-1.02), and the real precision gain equals the claimed one (17.1% vs 16.8%; 13.3% vs
  13.2%). At the population level the real gain is smaller than the claimed one (13.5% vs 18.4%; 11.4% vs 14.5%).
- Mild violation (external outcome risk +0.2 on the logit scale): the value-feature guard fires in most transports
  (64-94% of the replicates, against 3-10% when the assumption holds), coverage falls to 0.92 at the anchors and 0.89
  at the population level, and the real gain shrinks (7.7% at the anchors, none at the population level); the honest
  variance does not repair it. The median SE ratio fixed / honest falls to 0.89 at the population level (0.97-0.98
  when the assumption holds) and 0.96 at the anchors (1.00).

## Extension scenarios: censoring and a MACE-like outcome (run_simulation_extensions.py)

Purpose: the coverage of the population PP estimate when follow-up is censored before the 3-year horizon and the
follow-up measurements depend on the length of follow-up, and in a scenario modelled on the MACE analysis, in which
the follow-up guard was triggered in most transports.

What runs: the data-generating process and the two predictors of run_simulation.py (draw, ps_true, risk, predictors),
with event and censoring times added; the production estimation_core.km (weighted Kaplan-Meier risk difference and
its influence contributions) and cluster_se; prediction_powered.source_controls and pp_estimate as in
run_simulation.py, both sources borrowed in every replicate (no validity check). estimation_core is the production
module (imported before run_simulation.py installs its stub).

Design per replicate (sizes and covariate shift of aoulike: cohort 4,000; sources of 1,000 and 2,000 rows, shift 0.25
and 0.6):
- event time uniform on 1 to 1,095 days for the initiators with the outcome; censoring at the end of observation
  (uniform on 200 to 2,000 days) or, in the comparator arm, at switching (exponential, mean 10,950 days), whichever
  comes first; about half of the cohort is censored before 1,095 days;
- follow-up measurements up to the end of follow-up: the number of eGFR measurements grows with the follow-up time,
  the last measurement day lies near its end, the eGFR ratio of initiators without an event declines with time, and
  the observed event replaces the outcome;
- truth: the overlap-weighted 3-year risk difference without censoring (Monte Carlo, 2,000,000 draws).

Scenarios (400 replicates each; replicate r of the k-th scenario uses default_rng(2000003 * (k + 1) + r)):

| Scenario | External sources | Outcome |
|---|---|---|
| censor_same | censored as the cohort | as run_simulation.py (truth 3.07 pp) |
| censor_longer | followed longer (end of observation uniform on 200 to 3,500 days, as a later data release) | as run_simulation.py |
| macelike | followed longer, as censor_longer | risk lowered by 0.6 on the logit scale (truth 1.97 pp); any_low equals the observed event with probability 0.9 (0.5% false positives), like outcome-component codes recorded on the day of an acute visit |

```
cd simulation
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_extensions.py censor_same 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_extensions.py censor_longer 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_extensions.py macelike 400 16
PYTHONDONTWRITEBYTECODE=1 python3 -B -W ignore run_simulation_extensions.py summarize
```

About 30 to 45 s per replicate in each worker; the three scenarios took under 2 hours with 16 workers.

Outputs: results/replicates_ext_<scenario>.csv (the columns of replicates_<scenario>.csv without the ESS columns,
plus censored_pct) and results/summary_extensions.csv (per scenario: truth, share censored before 1,095 days, share of
replicates with a guarded feature, coverage, bias and mean SE / SD of noPP, PP fixed and PP honest, claimed and real
narrowing, and the share of replicates whose standardized change (theta_fixed - theta) / sqrt(se0^2 - se_fixed^2)
exceeds 1.96 in absolute value). Hash: run_simulation_extensions.py 8ef58f26b5c1.

Results (results/summary_extensions.csv; Monte Carlo SE of a coverage about 1.1 to 1.7 points):

| Scenario | Censored | Guard | Coverage noPP / PP fixed / PP honest | SE / SD, PP fixed | Fixed: claimed / real narrowing | Honest: claimed / real narrowing | Standardized change beyond 1.96 |
|---|---|---|---|---|---|---|---|
| censor_same | 49.1% | 10.5% | 95.3% / 93.5% / 94.5% | 0.95 | 16.3% / 17.9% | 12.4% / 15.3% | 2.3% |
| censor_longer | 49.0% | 98.0% | 93.8% / 89.0% / 89.3% | 0.81 | 13.4% / -2.1% | 5.1% / -8.3% | 0.0% |
| macelike | 50.3% | 97.5% | 94.5% / 86.0% / 87.0% | 0.78 | 15.1% / -6.1% | 5.9% / -12.9% | 0.0% |

Guard is the share of replicates in which the follow-up guard was triggered in at least one transport; counted per
transport (two arms, two sources), the shares are 2.7%, 65.6% and 61.3%, as reported in the article.

Bias is below 0.05 pp in every scenario.

- Censoring alone (censor_same): the PP intervals keep near-nominal coverage and the real gain equals the claimed one,
  as without censoring (aoulike).
- External sources followed longer (censor_longer, macelike): more of their outcomes fall inside the window, so their
  follow-up measurements differ from the cohort's after reweighting, a follow-up shift. The guard fires in almost every
  replicate and keeps the estimate unbiased, but the PP SE is too small: coverage falls to 86-89% and the real gain
  disappears, as under the external outcome shift (outcome_shift). The standardized change never exceeds 1.96, so it
  does not detect this shift.


## Standardized change (standardized_change.py)

Share of replicates whose standardized change of the PP estimate, (theta_fixed - theta) / sqrt(se0^2 - se_fixed^2),
exceeds 1.96 in absolute value (Proposition 1(iv) of the article; about 5% expected under the transport condition), for
every scenario of run_simulation.py and run_simulation_extensions.py (population effects) and of
run_simulation_individual.py (population, subgroups, their difference and the anchors). It reads the replicate files
and writes results/standardized_change.csv.

```
cd simulation
PYTHONDONTWRITEBYTECODE=1 python3 -B standardized_change.py
```

| Simulation | Without a follow-up shift | With a follow-up shift |
|---|---|---|
| Population effects, study cohort 4,000 | no shift 3.00%, mild covariate shift 1.80%, strong 2.25%, external x3 1.50%; censoring alike 2.25% | small 0.75%, large 0.00%; longer external follow-up 0.00%, MACE-like 0.00% |
| Kidney scale (population / subgroups / difference / anchors) | mild covariate shift 2.75 / 3.12 / 4.00 / 4.08%; strong 3.25 / 3.25 / 3.50 / 4.72% | small 0.25 / 2.00 / 4.00 / 2.03% |

The check is conservative and does not detect a follow-up shift: under a follow-up shift the PP estimate changed little
from the cohort-only estimate while its standard error still claimed a narrowing. Hash: standardized_change.py
48f0ac7f8013.
