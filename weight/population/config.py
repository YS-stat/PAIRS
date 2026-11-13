"""Settings of the weight-loss population analysis: noPP and prediction-powered (PP) estimates for three comparisons.

Every data source, study window, comparison, seed and method constant is defined here and nowhere else.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / 'results'                                  # aggregate results only
WORK_DIR = Path.home() / 'weight_population_work'               # row-level intermediate files (stay on the AoU VM)

# All of Us curated data repositories (CDR).
CDR_LABELLED = 'wb-silky-artichoke-2408.C2024Q3R9'               # CDR v8: labelled cohort, outcomes built
INDEX_LABELLED = 'wb-silky-artichoke-2408.C2024Q3R9_index_022426'
CDR_UNLABELLED = 'wb-silky-artichoke-2408.C2025Q4R6'             # CDR v9: unlabelled episodes, outcomes never built
INDEX_UNLABELLED = 'wb-silky-artichoke-2408.C2025Q4R6_index_061026'

# Study windows. The labelled cohort uses the index window and the administrative end below. The unlabelled run shifts
# the window end and the administrative end by the v9 - v8 data gap (observation-period end 2023-10-01 -> 2025-01-01,
# 458 days) and also starts earlier; only unlabelled episodes indexed inside INDEX_WINDOW are used.
INDEX_WINDOW = (pd.Timestamp('2013-03-31'), pd.Timestamp('2023-03-31'))
ADMIN_END = pd.Timestamp('2024-09-30')
DATA_END_LABELLED = pd.Timestamp('2023-10-01')
DATA_END_UNLABELLED = pd.Timestamp('2025-01-01')
UNLABELLED_INDEX_WINDOW = (pd.Timestamp('2008-01-01'), pd.Timestamp('2024-07-01'))
UNLABELLED_ADMIN_END = pd.Timestamp('2026-01-01')

# Drug classes (OMOP ancestor concepts) and the three comparisons: target arm (A = 1) vs comparator arm (A = 0).
# Study drugs (RxNorm ingredients with their descendant concepts). A person's index drug is the first of them to be
# dispensed (a single drug on that day); the arms of a comparison are the persons whose index drug is its target or its
# comparator.
STUDY_INGREDIENTS = ('semaglutide', 'liraglutide', 'dulaglutide', 'exenatide', 'tirzepatide', 'phentermine')
COMPARISONS = {'SEMAGLUTIDE_vs_LIRAGLUTIDE': ('semaglutide', ('liraglutide',)),
               'SEMAGLUTIDE_vs_DULAGLUTIDE': ('semaglutide', ('dulaglutide',)),
               'SEMAGLUTIDE_vs_PHENTERMINE': ('semaglutide', ('phentermine',)),
               'LIRAGLUTIDE_vs_PHENTERMINE': ('liraglutide', ('phentermine',))}
# Outcomes: the first recorded weight at or below this fraction of the baseline weight (>= 5, 10 and 15% weight loss).
OUTCOMES = {'ge5': 0.95, 'ge10': 0.90, 'ge15': 0.85}
# One analysis per comparison and outcome: labelled data, predictions and PP estimates are per analysis; the cohort, the
# unlabelled sources and their features are per comparison.
ANALYSES = {'%s_%s' % (c, o): (c, o) for c in COMPARISONS for o in OUTCOMES}
# Labelled cohort: eligible episodes of persons with whole-genome sequencing data whose baseline weight was measured
# within LABELLED_W0_DAYS days before the index date (a contemporaneous baseline anchors the percentage weight
# change). The other eligible CDR v8 episodes are unlabelled source 1; CDR v9 episodes are source 2.
LABELLED_W0_DAYS = 30

HORIZON_DAYS = 365                   # weight-loss target reached within 1 year
SEED = 20261012                # person folds, prediction models, transport weights
N_FOLDS = 5

# Baseline feature frames merged into the cohort table by the cohort code.
FRAME_NAMES = ['lab_wide_df', 'drug_wide_df', 'historical_med_wide_df', 'condition_wide_df', 'procedure_wide_df',
               'ses_feature_df', 'survey_feature_df', 'cvd_history_df']

# Predictor and transport features ("harmonized"): the propensity-score features with one meaning in both CDR
# versions plus 29 post-index weight and biomarker summaries and the overlap weight. Dropped: acute kidney injury /
# acute renal failure codes (v9 merged them;
# replaced by their union), albuminuria condition codes (coding inflated in v9), pre-index survey items and zip-code
# socioeconomic features (both exist only after enrolment, so their availability differs between data versions).
HARMONIZE_DROP = ('condition__Acute_kidney_injury__', 'condition__Acute_renal_failure__', 'condition__Albuminuria__',
                  'log1p__condition__Acute_kidney_injury__', 'log1p__condition__Acute_renal_failure__',
                  'log1p__condition__Albuminuria__',
                  'preindex_survey', 'log1p__preindex_survey', 'current_smoker', 'former_smoker', 'never_smoker',
                  'healthcare_delay', 'smoking_status_',
                  'deprivation_index', 'fraction_poverty', 'fraction_assisted_income', 'fraction_high_school_edu',
                  'fraction_no_health_ins', 'median_income', 'w0_days_before')
# The baseline-weight lag defines the labelled cohort, so it is not a predictor feature. Record counts (numbers of
# condition, drug and procedure records; RECORD_COUNT_MARK in the name) follow the data volume of a CDR version:
# the predictor features keep their presence indicators only.
RECORD_COUNT_MARK = 'count_'
TOLERATED_ABSENT = ('condition__Acute_kidney_injury__', 'log1p__condition__Acute_kidney_injury__')
STRUCTURAL_PREFIXES = ('drug__', 'historical_med__', 'condition__', 'procedure__')
BIOMARKERS = ('hba1c', 'glucose', 'tg', 'hdl', 'ldl', 'tc', 'sbp')
RATIO_BINS = ((1, 91), (92, 182), (183, 273), (274, 365))
POST_NAMES = (['n_weight_days', 'first_weight_day', 'last_weight_day', 'min_weight_ratio', 'day_min_weight_ratio',
               'last_weight_ratio'] + ['last_weight_ratio_day%d_%d' % b for b in RATIO_BINS]
              + ['last_weight_ratio_after_day365'] + ['%s_%s' % (s, b) for b in BIOMARKERS for s in ('n_tests', 'last')]
              + ['death', 'n_visit_months', 'last_visit_day', 'window'])
# Post-index value summaries close to the outcomes (weights relative to the baseline weight, last biomarker values,
# death): they carry most of the prediction, so they are not in the base balance set (see transport.py); the
# measurement-process summaries (numbers of weight and test days, first and last weight day, visits, window) are
# in it.
# The overlap weight of the labelled propensity-score model is a predictor feature too (the influence contributions
# scale with it). It is not in the base balance set, because the transport balances it explicitly (transport.py).
OW_NAMES = ['overlap_weight']
SURROGATE_VALUE_FEATURES = (('min_weight_ratio', 'day_min_weight_ratio', 'last_weight_ratio')
                            + tuple('last_weight_ratio_day%d_%d' % b for b in RATIO_BINS)
                            + ('last_weight_ratio_after_day365', 'death') + tuple('last_' + b for b in BIOMARKERS)
                            + tuple(OW_NAMES))
# Continuous features that also enter the balance set as quintile indicators.
BIN_FEATURES = ('window', 'last_visit_day', 'n_visit_months', 'n_weight_days', 'first_weight_day', 'last_weight_day',
                'index_year', 'age_at_index', 'baseline_egfr', 'bmi0')

# Unlabelled episodes (CDR v9) by source. The pool uses U1 and U3 (indexed inside INDEX_WINDOW).
UNLABELLED_SOURCES = {1: 'U1_new_participants', 2: 'U2a_index_before_window', 3: 'U2b_index_after_window',
                      4: 'U3_participants_not_eligible_in_v8'}
POOL_SOURCES = (1, 4)


def cohort_settings(source):
    """Parameters of one run of the cohort code (cohort.py).
    'labelled': CDR v8, outcomes built. 'unlabelled': CDR v9, outcomes never built (see the study windows above)."""
    if source == 'labelled':
        return dict(cdr=CDR_LABELLED, index_dataset=INDEX_LABELLED, index_start=INDEX_WINDOW[0],
                    index_end=INDEX_WINDOW[1], admin_end=ADMIN_END, build_outcome=True,
                    run_dir=WORK_DIR / 'cohort_labelled')
    if source == 'unlabelled':
        return dict(cdr=CDR_UNLABELLED, index_dataset=INDEX_UNLABELLED, index_start=UNLABELLED_INDEX_WINDOW[0],
                    index_end=UNLABELLED_INDEX_WINDOW[1], admin_end=UNLABELLED_ADMIN_END, build_outcome=False,
                    run_dir=WORK_DIR / 'cohort_unlabelled')
    raise ValueError('source must be labelled or unlabelled: %r' % source)


def target_roots_sql():
    """Rows (comparison, arm, study drug) of the cohort SQL; arm is 'target' or 'comparator'."""
    rows = []
    for name, (target, comparators) in COMPARISONS.items():
        rows.append("SELECT '%s' pair_id,'target' arm,'%s' ing" % (name, target))
        rows += ["SELECT '%s' pair_id,'comparator' arm,'%s' ing" % (name, c) for c in comparators]
    return ' UNION ALL '.join(rows)


def study_ingredients_sql():
    """The study drugs as a SQL list."""
    return ', '.join("'%s'" % x for x in STUDY_INGREDIENTS)


# Transport (distribution-shift correction) and its checks.
CLIP_GRID = ((.01, .99), (.025, .975), (.05, .95), (.10, .90))
SMD_GATE, SMD_TOLERANCE, TOLERANCE_MARGIN, TRANSPORT_AUC_GATE = 0.05, 0.045, 0.002, 0.55
GUARD_Z, GUARD_MAX = 2.5, 6                     # surrogate-value guard: |z| above which a feature joins the balance set
GUARD_SMD = 0.08                                # ... or a weighted |SMD| above 80% of VALID_SMD
VALID_AUC, VALID_SMD = 0.60, 0.10               # every weighted source and arm must pass both
