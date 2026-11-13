"""Settings of the kidney population analysis: noPP and prediction-powered (PP) estimates for three comparisons.

Every data source, study window, comparison, seed and method constant is defined here and nowhere else.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / 'results'                                  # aggregate results only
WORK_DIR = Path.home() / 'kidney_population_work'               # row-level intermediate files (stay on the AoU VM)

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
DRUG_ROOTS = {'GLP1': 1123618, 'SGLT2': 1123627, 'DPP4': 21600783, 'SU': 21600749}
COMPARISONS = {'GLP1_vs_DPP4_SU': ('GLP1', ('DPP4', 'SU')),
               'GLP1_vs_SGLT2': ('GLP1', ('SGLT2',)),
               'SGLT2_vs_DPP4_SU': ('SGLT2', ('DPP4', 'SU'))}

HORIZON_DAYS = 1095            # 3-year absolute risk difference
SEED = 20261012                # person folds, prediction models, transport weights
N_FOLDS = 5

# Baseline feature frames merged into the cohort table by the cohort code.
FRAME_NAMES = ['lab_wide_df', 'drug_wide_df', 'historical_med_wide_df', 'condition_wide_df', 'procedure_wide_df',
               'ses_feature_df', 'survey_feature_df']

# Predictor and transport features ("harmonized"): the propensity-score features with one meaning in both CDR
# versions plus 21 post-index eGFR summaries. Dropped: acute kidney injury / acute renal failure codes (v9 merged them;
# replaced by their union), albuminuria condition codes (coding inflated in v9), pre-index survey items and zip-code
# socioeconomic features (both exist only after enrolment, so their availability differs between data versions).
HARMONIZE_DROP = ('condition__Acute_kidney_injury__', 'condition__Acute_renal_failure__', 'condition__Albuminuria__',
                  'log1p__condition__Acute_kidney_injury__', 'log1p__condition__Acute_renal_failure__',
                  'log1p__condition__Albuminuria__',
                  'preindex_survey', 'log1p__preindex_survey', 'current_smoker', 'former_smoker', 'never_smoker',
                  'healthcare_delay', 'smoking_status_',
                  'deprivation_index', 'fraction_poverty', 'fraction_assisted_income', 'fraction_high_school_edu',
                  'fraction_no_health_ins', 'median_income')
TOLERATED_ABSENT = ('condition__Acute_kidney_injury__', 'log1p__condition__Acute_kidney_injury__')
STRUCTURAL_PREFIXES = ('drug__', 'historical_med__', 'condition__', 'procedure__')
EGFR_NAMES = ['n_egfr', 'n_dates', 'egfr_min', 'egfr_med', 'egfr_last', 'egfr_first', 'ratio_min', 'ratio_med',
              'ratio_last', 'any_low', 'any_lt15', 'n_low', 'frac_low', 'first_day', 'last_day', 'ratio_2nd',
              'first_low_day', 'last_low_day', 'span', 'window', 'has_egfr']
# eGFR-value summaries: they carry most of the prediction, so they are not in the base balance set (see transport.py).
EGFR_VALUE_FEATURES = ('egfr_min', 'egfr_med', 'egfr_last', 'egfr_first', 'ratio_min', 'ratio_med', 'ratio_last',
                       'any_low', 'any_lt15', 'n_low', 'frac_low', 'ratio_2nd', 'first_low_day', 'last_low_day')
# Continuous features that also enter the balance set as quintile indicators.
BIN_FEATURES = ('window', 'last_day', 'first_day', 'span', 'n_dates', 'n_egfr', 'index_year', 'age_at_index',
                'baseline_egfr')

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
    """Rows (comparison, arm, ancestor concept) of the cohort SQL. In that SQL the arm label 'GLP1' marks the target arm
    and 'DPP4_or_SU' the comparator arm of every comparison."""
    rows = []
    for name, (target, comparators) in COMPARISONS.items():
        rows.append("SELECT '%s' pair_id,'GLP1' arm,%d root_concept_id" % (name, DRUG_ROOTS[target]))
        rows += ["SELECT '%s' pair_id,'DPP4_or_SU' arm,%d root_concept_id" % (name, DRUG_ROOTS[c]) for c in comparators]
    return ' UNION ALL '.join(rows)


# Transport (distribution-shift correction) and its checks.
CLIP_GRID = ((.01, .99), (.025, .975), (.05, .95), (.10, .90))
SMD_GATE, SMD_TOLERANCE, TOLERANCE_MARGIN, TRANSPORT_AUC_GATE = 0.05, 0.045, 0.002, 0.55
GUARD_Z, GUARD_MAX = 2.5, 6                     # eGFR-value guard: |z| above which a feature joins the balance set
VALID_AUC, VALID_SMD = 0.60, 0.10               # every weighted source and arm must pass both
