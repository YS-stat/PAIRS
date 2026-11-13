"""Protocol of the weight-loss subgroup and risk-localized ("individual") analyses, noPP and prediction-powered (PP).

Every modifier, level, gate, local-design constant and disclosure rule is defined here and nowhere else. The design
(level refits, gates, bandwidth rule, PP layer) is that of the final kidney analysis of this project, with the modifiers
of the September 2026 final weight subgroup analysis and the baseline BMI coordinate, applied to the labelled cohort and
the unlabelled pool of weight/population, whose code this folder imports and whose run outputs it reads.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POPULATION_DIR = HERE.parent / 'population'
if str(POPULATION_DIR) not in sys.path:
    sys.path.append(str(POPULATION_DIR))          # config, features, transport, prediction_powered, estimation_core
RESULTS_DIR = HERE / 'results'                                          # aggregate results only
WORK_DIR = Path.home() / 'weight_subgroup_and_individual_work'          # row-level files (stay on the AoU VM)

from config import ANALYSES  # noqa: E402  (weight/population)

DIRECTION = ('effect = probability of reaching the weight-loss target by day 365, target arm (A=1) minus comparator arm '
             '(A=0), in percentage points; positive favours the first-named drug of the comparison')


def pair_of(analysis):
    """The comparison of an analysis (comparison x weight-loss target): cohort table rows and unlabelled sources."""
    return ANALYSES[analysis][0]


def outcome_of(analysis):
    """The weight-loss target of an analysis (config.OUTCOMES)."""
    return ANALYSES[analysis][1]

# Five primary modifiers, those of the September 2026 final weight subgroup analysis: a type 2 diabetes record on or
# before the index date, recorded sex at birth, age at index (65 or over versus under 65), baseline BMI (35 or over versus
# 30 to under 35) and recorded race and ethnicity (White non-Hispanic versus any other recorded group). Each is read
# from a raw pre-index column, never from an imputed value; a row missing the column is excluded from that modifier only.
MODIFIERS = [
    dict(name='t2d_pre', label='type 2 diabetes before the index date', reference='T2D_absent', designated='T2D_present'),
    dict(name='sex_at_birth', label='recorded sex at birth', reference='Female', designated='Male'),
    dict(name='age_ge65', label='age at index (years)', reference='age_lt65', designated='age_ge65'),
    dict(name='bmi_ge35', label='baseline BMI (kg/m2)', reference='bmi_30to35', designated='bmi_ge35'),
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
MODIFIER_SOURCE_COLUMNS = ['t2d_pre', 'sex_at_birth', 'age_at_index', 'bmi0', 'race', 'ethnicity']

# Design gate of a refitted level: the balance assertions of the cohort code's propensity-score fit.
GATE_MAX_SMD, GATE_MIN_ESSFR = 0.10, 0.25
MIN_ARM_ROWS_FOR_PS = 10        # technical floor: StratifiedKFold(5) needs at least 5 rows per class
AOU_SMALL_MAX = 20              # counts 1..20 are never shown; a level is estimated only with > 20 persons per arm
POOL_MIN_ROWS = 50              # PP of a level: an unlabelled source enters only with >= 50 rows of the level per arm

# PP of a subgroup level (the August 2026 subgroup design): the level is embedded in the whole cohort (gold influence
# contributions and controls zero outside the level); the controls are the population predictions of the level's rows,
# unscaled; the population transports are used, restricted to the level's unlabelled rows through the controls.
# Variance conventions (weight/population prediction_powered.VARIANCES): fixed transport weights (main analysis) and
# honest transport weights (sensitivity analysis).

# Risk-localized analysis: a one-dimensional coordinate, Gaussian kernel at nine quantile anchors.
# Main coordinate: baseline BMI on the log scale (bmi.py), the World Health Organization measure of obesity severity
# and the axis along which anti-obesity drugs are indicated. No outcome of this study enters it. No published
# equation predicts the weight-loss response from baseline data alone, so the main coordinate is a clinical
# profile, not a risk score.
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
COORDINATES = ('bmi', 'pca1', 'tsne1')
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
MULTIPLICITY = dict(q_within_comparison='Benjamini-Hochberg over the five primary interactions of an analysis',
                    q_branch='Benjamini-Hochberg over all analyses (comparisons x weight-loss targets) x 5 modifiers')
