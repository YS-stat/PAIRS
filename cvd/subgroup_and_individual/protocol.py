"""Protocol of the cardiovascular (MACE4) subgroup and risk-localized ("individual") analyses, noPP and
prediction-powered (PP).

Every modifier, level, gate, local-design constant and disclosure rule is defined here and nowhere else. The design
(level refits, gates, bandwidth rule, PP layer) is that of the final kidney analysis of this project, with the modifiers
of the September 2026 final CVD subgroup analysis and the AHA PREVENT coordinate, applied to the labelled cohort and
the unlabelled pool of cvd/population, whose code this folder imports and whose run outputs it reads.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POPULATION_DIR = HERE.parent / 'population'
if str(POPULATION_DIR) not in sys.path:
    sys.path.append(str(POPULATION_DIR))          # config, features, transport, prediction_powered, estimation_core
RESULTS_DIR = HERE / 'results'                                          # aggregate results only
WORK_DIR = Path.home() / 'cvd_subgroup_and_individual_work'             # row-level files (stay on the AoU VM)

DIRECTION = ('effect = risk(A=0) - risk(A=1) at 1095 days in percentage points; positive favours the first-named '
             'drug class of the comparison')

# Five primary modifiers, those of the September 2026 final CVD subgroup analysis: age at index (65 or over versus
# under 65), recorded sex at birth, a recorded history of atherosclerotic cardiovascular disease before the index date,
# baseline eGFR (below 60 versus 60 or more) and recorded race and ethnicity (White non-Hispanic versus any other
# recorded group). Each is read from a raw pre-index column, never from an imputed value; a row missing the column is
# excluded from that modifier only.
MODIFIERS = [
    dict(name='age_ge65', label='age at index (years)', reference='age_lt65', designated='age_ge65'),
    dict(name='sex_at_birth', label='recorded sex at birth', reference='Female', designated='Male'),
    dict(name='prior_ascvd', label='prior atherosclerotic cardiovascular disease', reference='ASCVD_absent',
         designated='ASCVD_present'),
    dict(name='egfr_lt60', label='baseline eGFR (mL/min/1.73m2)', reference='eGFR_ge60', designated='eGFR_lt60'),
    dict(name='raceeth_not_white_nh', label='recorded race and ethnicity', reference='White_nonHispanic',
         designated='other_recorded'),
]
# Race sensitivity analysis: race and ethnicity in five levels. Each level is refitted; each non-White level is compared
# with White non-Hispanic (difference and 95% CI); descriptive, no test and no q value.
RACE5 = dict(name='raceeth_5level', reference='White_nonHispanic',
             levels=['White_nonHispanic', 'Black_nonHispanic', 'Hispanic_any_race', 'Asian_nonHispanic',
                     'Other_nonHispanic'])
# All of Us race/ethnicity coding. Hispanic ethnicity is read first, of any race (race 'None Indicated' is how All of Us
# records a Hispanic participant who selected no separate race). Unknown answers are excluded from the race modifiers.
UNKNOWN_RACEETH = {'PMI: Skip', 'None of these', 'I prefer not to answer'}
NAMED_RACE = {'White': 'White_nonHispanic', 'Black or African American': 'Black_nonHispanic',
              'Asian': 'Asian_nonHispanic'}
OTHER_RACE = {'More than one population', 'American Indian or Alaska Native', 'Middle Eastern or North African',
              'Native Hawaiian or Other Pacific Islander'}
MODIFIER_SOURCE_COLUMNS = ['age_at_index', 'sex_at_birth', 'cv_ascvd_history', 'baseline_egfr', 'race', 'ethnicity']

# Design gate of a refitted level: the balance assertions of the cohort code's propensity-score fit.
GATE_MAX_SMD, GATE_MIN_ESSFR = 0.10, 0.25
MIN_ARM_ROWS_FOR_PS = 10        # technical floor: StratifiedKFold(5) needs at least 5 rows per class
AOU_SMALL_MAX = 20              # counts 1..20 are never shown; a level is estimated only with > 20 persons per arm
POOL_MIN_ROWS = 50              # PP of a level: an unlabelled source enters only with >= 50 rows of the level per arm

# PP of a subgroup level (the August 2026 subgroup design): the level is embedded in the whole cohort (gold influence
# contributions and controls zero outside the level); the controls are the population predictions of the level's rows,
# unscaled; the population transports are used, restricted to the level's unlabelled rows through the controls.
# Variance conventions (cvd/population prediction_powered.VARIANCES): fixed transport weights (main analysis) and
# honest transport weights (sensitivity analysis).

# Risk-localized analysis: a one-dimensional coordinate, Gaussian kernel at nine quantile anchors.
# Main coordinate: the American Heart Association PREVENT equation for the 10-year risk of total cardiovascular disease
# (Khan et al., Circulation 2024), computed from baseline data only (prevent.py). No outcome of this study enters it, so
# it is an external prognostic score in the sense of risk-based treatment-effect heterogeneity analysis.
# Sensitivity coordinates (outcome-free): the first principal component of the standardized baseline design matrix, and
# a one-dimensional t-SNE embedding of its first PCA_COMPONENTS principal components (labelled and unlabelled rows
# embedded together); each is oriented to correlate positively with the main coordinate.
# For every coordinate, the bandwidth is the smallest value of BANDWIDTH_GRID whose every anchor has, in each arm, a
# local ESS >= LOCAL_MIN_ESS_FRACTION of the arm's whole-cohort ESS (precision: a local standard error at most about
# 2.2 times the whole-cohort one), a maximum within-arm weight share <= LOCAL_MAX_SHARE, a local |SMD| of the prognostic
# score (the main coordinate) < LOCAL_MAX_PROGNOSTIC_SMD and a mean local |SMD| over the baseline covariates
# < LOCAL_MAX_MEAN_SMD; the next passing value is the sensitivity bandwidth. Both are chosen before any local effect is
# computed. The local weights are overlap weights times a kernel of a function of the covariates, so with a correct
# propensity score the arms stay balanced in every neighbourhood in expectation; residual imbalance biases a local
# effect through its prognostic part, hence the prognostic-score gate. The largest single-covariate |SMD| (gated at
# < 0.15 in the September 2026 code, where it acted mainly as a sample-size gate) and its covariate are reported as
# diagnostics.
COORDINATES = ('prevent', 'pca1', 'tsne1')
PCA_COMPONENTS = 50
TSNE = dict(n_components=1, perplexity=30, init='pca', random_state=2026)
BANDWIDTH_GRID = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
LOCAL_MIN_ESS_FRACTION = 0.20
LOCAL_MAX_SHARE = 0.02
LOCAL_MAX_PROGNOSTIC_SMD = 0.10
LOCAL_MAX_MEAN_SMD = 0.05
ANCHOR_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PROGNOSIS_BINS = 5              # PP of local effects: the coordinate and its quintile indicators join the balance set

# Multiplicity (primary interactions only; the race sensitivity table carries no test). A contrast is a formal test only
# if both levels were estimated and passed the design gate; otherwise it is a diagnostic (prefix diagnostic_), keeps its
# slot in the Benjamini-Hochberg denominator with p = 1, and is displayed without a q value.
MULTIPLICITY = dict(q_within_comparison='Benjamini-Hochberg over the five primary interactions of a comparison',
                    q_branch='Benjamini-Hochberg over all 3 comparisons x 5 modifiers = 15 primary interactions')
