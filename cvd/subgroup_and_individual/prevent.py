"""Main localization coordinate: the American Heart Association PREVENT equation for the 10-year risk of total
cardiovascular disease (atherosclerotic cardiovascular disease or heart failure; Khan et al., Circulation
2024;149:430-49), with the coefficients of the preventr R package 0.12.1 (checked against its test cases). Every episode
has diabetes. No outcome of this study enters the coordinate.

Inputs of an episode with index date d (cohort table of its run; CDR of its run for the queried inputs):
- age, sex, systolic blood pressure, total and HDL cholesterol, eGFR, HbA1c and urine albumin-to-creatinine ratio
  (UACR) of the cohort table (most recent value in [d - 730, d]; UACR in mg/g); missing SBP, cholesterol or eGFR: the
  labelled median of the comparison;
- antihypertensive use (ATC C02, C03, C07, C08 or C09) and statin use (ATC C10AA, C10BA or C10BX) dispensed in
  [d - 365, d - 1];
- current smoking: the latest tobacco smoking status observation (LOINC 72166-2) in [d - 730, d], else a tobacco-use
  condition (current within 730 days, history at any time), else the pre-index survey; no record: not current;
- model, chosen as the AHA calculator and preventr choose it: HbA1c and UACR both available, the full model (with its
  term for a missing social deprivation index: All of Us releases 3-digit ZIP codes only); one of them, the HbA1c or the
  UACR model; neither, the base model;
- inputs outside the published ranges are set to the nearest limit (age 30-79 years, total cholesterol 130-320 mg/dL,
  HDL cholesterol 20-100 mg/dL, SBP 90-180 mmHg, eGFR 15-140 mL/min/1.73m2, UACR 0.1-25000 mg/g, HbA1c 4.5-15%).
PREVENT was developed in people without cardiovascular disease; here it ranks every episode by baseline cardiovascular
prognosis, including the episodes with a recorded atherosclerotic disease history (a subgroup modifier). The
coordinate is the logit of the predicted risk, standardized with the labelled mean and standard deviation of the
comparison, as every coordinate is. Queried rows are cached in WORK_DIR (row level, VM only).
"""
import numpy as np
import pandas as pd
from google.cloud import bigquery

from protocol import WORK_DIR

from config import CDR_LABELLED, CDR_UNLABELLED, COMPARISONS, POOL_SOURCES, WORK_DIR as POPULATION_WORK  # noqa: E402

# 10-year total CVD by (model, sex): coefficients of the 31 terms of terms() and the constant (preventr 0.12.1).
TOTAL_CVD = {
    ('base', 'F'): [0.7939329, 0, 0.0305239, -0.1606857, -0.2394003, 0.3600781, 0.8667604, 0.5360739, 0, 0, 0.6045917,
                    0.0433769, 0.3151672, -0.1477655, -0.0663612, 0.1197879, -0.0819715, 0.0306769, -0.0946348,
                    -0.27057, -0.078715, 0, -0.1637806, 0, 0, 0, 0, 0, 0, 0, 0, -3.307728],
    ('base', 'M'): [0.7688528, 0, 0.0736174, -0.0954431, -0.4347345, 0.3362658, 0.7692857, 0.4386871, 0, 0, 0.5378979,
                    0.0164827, 0.288879, -0.1337349, -0.0475924, 0.150273, -0.0517874, 0.0191169, -0.1049477,
                    -0.2251948, -0.0895067, 0, -0.1543702, 0, 0, 0, 0, 0, 0, 0, 0, -3.031168],
    ('uacr', 'F'): [0.7969249, 0, 0.0256635, -0.1588107, -0.2255701, 0.3396649, 0.8047515, 0.5285338, 0, 0, 0.4803511,
                    0.0434472, 0.2985207, -0.1497787, -0.0742889, 0.106756, -0.0778126, 0.0306768, -0.0907168,
                    -0.2705122, -0.0830564, 0, -0.1389249, 0, 0, 0, 0.1793037, 0.0132073, 0, 0, 0, -3.738341],
    ('uacr', 'M'): [0.7768655, 0, 0.0659949, -0.0951111, -0.420667, 0.3120151, 0.698521, 0.4314669, 0, 0, 0.3841364,
                    0.009384, 0.2676494, -0.1390966, -0.0579315, 0.1383719, -0.0488332, 0.0200406, -0.102454,
                    -0.2236355, -0.089485, 0, -0.1321848, 0, 0, 0, 0.1887974, 0.0916979, 0, 0, 0, -3.510705],
    ('hba1c', 'F'): [0.7858178, 0, 0.0194438, -0.1521964, -0.2296681, 0.3465777, 0.5366241, 0.5411682, 0, 0, 0.5931898,
                     0.0472458, 0.3158567, -0.1535174, -0.0687752, 0.1054746, -0.0761119, 0.0307469, -0.0905966,
                     -0.2241857, -0.080186, 0, -0.1667286, 0, 0, 0, 0, 0, 0.1338348, 0.1622409, -0.0142496, -3.306162],
    ('hba1c', 'M'): [0.7699177, 0, 0.0605093, -0.0888525, -0.417713, 0.3288657, 0.4759471, 0.4385663, 0, 0, 0.5334616,
                     0.0206431, 0.2917524, -0.1383313, -0.0482622, 0.1393796, -0.0463501, 0.0205926, -0.1037717,
                     -0.1737697, -0.0915839, 0, -0.1637039, 0, 0, 0, 0, 0, 0.13159, 0.1295185, -0.0128373, -3.040901],
    ('full', 'F'): [0.7716794, 0, 0.0062109, -0.1547756, -0.1933123, 0.3071217, 0.496753, 0.466605, 0, 0, 0.4780697,
                    0.0529077, 0.3034892, -0.1556524, -0.0667026, 0.1061825, -0.0742271, 0.0288245, -0.0875188,
                    -0.2267102, -0.0676125, 0, -0.1493231, 0.1361989, 0.2261596, 0.1804508, 0.1645922, 0.0198413,
                    0.1298513, 0.1412555, -0.0031658, -3.860385],
    ('full', 'M'): [0.7847578, 0, 0.0534485, -0.0911282, -0.4921973, 0.2972415, 0.4527054, 0.3726641, 0, 0, 0.3886854,
                    0.0081661, 0.2508052, -0.1538484, -0.0474695, 0.1415382, -0.0436455, 0.0199549, -0.1022686,
                    -0.1762507, -0.0715873, 0, -0.1428668, 0.0802431, 0.275073, 0.144759, 0.1772853, 0.1095674,
                    0.1165698, 0.1048297, -0.0230072, -3.631387]}
MG_DL_PER_MMOL_L = 1 / 0.02586          # cholesterol
MG_G_PER_MG_MMOL = 8.84                 # urine albumin-to-creatinine ratio
RANGES = dict(age=(30, 79), tc=(130, 320), hdl=(20, 100), sbp=(90, 180), egfr=(15, 140), uacr=(0.1, 25000),
              hba1c=(4.5, 15))

EPISODES = """
WITH ep AS (
  SELECT p AS person_id, d AS index_date FROM UNNEST(@pid) p WITH OFFSET i JOIN UNNEST(@idx) d WITH OFFSET j ON i = j)
"""
HISTORY = EPISODES + """,
atc AS (
  SELECT DISTINCT ca.descendant_concept_id cid, IF(STARTS_WITH(a.concept_code, 'C10'), 'statin', 'bp_treatment') kind
  FROM `{cdr}.concept` a JOIN `{cdr}.concept_ancestor` ca ON ca.ancestor_concept_id = a.concept_id
  WHERE a.vocabulary_id = 'ATC' AND a.concept_code IN ('C02', 'C03', 'C07', 'C08', 'C09', 'C10AA', 'C10BA', 'C10BX')),
drugs AS (
  SELECT ep.person_id, ep.index_date, atc.kind, CAST(NULL AS STRING) val FROM ep
  JOIN `{cdr}.drug_exposure` de ON de.person_id = ep.person_id
  JOIN atc ON atc.cid = de.drug_concept_id
  WHERE de.drug_exposure_start_date BETWEEN DATE_SUB(ep.index_date, INTERVAL 365 DAY)
                                        AND DATE_SUB(ep.index_date, INTERVAL 1 DAY)
  GROUP BY 1, 2, 3),
tobacco AS (
  SELECT concept_id cid,
         IF(REGEXP_CONTAINS(LOWER(concept_name), r'history of'), 'tobacco_history', 'tobacco_current') kind
  FROM `{cdr}.concept` WHERE domain_id = 'Condition' AND standard_concept = 'S'
  AND REGEXP_CONTAINS(LOWER(concept_name), r'(nicotine|tobacco) (dependence|use)')),
hx AS (
  SELECT ep.person_id, ep.index_date, t.kind, CAST(NULL AS STRING) val FROM ep
  JOIN `{cdr}.condition_occurrence` co ON co.person_id = ep.person_id
  JOIN tobacco t ON t.cid = co.condition_concept_id
  WHERE co.condition_start_date < ep.index_date
    AND (t.kind = 'tobacco_history' OR co.condition_start_date >= DATE_SUB(ep.index_date, INTERVAL 730 DAY))
  GROUP BY 1, 2, 3),
smk AS (
  SELECT ep.person_id, ep.index_date, 'smoking' kind, LOWER(IFNULL(v.concept_name, '')) val FROM ep
  JOIN `{cdr}.observation` o ON o.person_id = ep.person_id
  JOIN `{cdr}.concept` oc ON oc.concept_id = o.observation_concept_id
  LEFT JOIN `{cdr}.concept` v ON v.concept_id = o.value_as_concept_id
  WHERE oc.vocabulary_id = 'LOINC' AND oc.concept_code = '72166-2'
    AND o.observation_date BETWEEN DATE_SUB(ep.index_date, INTERVAL 730 DAY) AND ep.index_date
  QUALIFY ROW_NUMBER() OVER (PARTITION BY ep.person_id, ep.index_date ORDER BY o.observation_date DESC) = 1)
SELECT * FROM drugs UNION ALL SELECT * FROM hx UNION ALL SELECT * FROM smk
"""
CDR = dict(labelled=CDR_LABELLED, unlabelled=CDR_UNLABELLED)
FLAGS = ('bp_treatment', 'statin', 'tobacco_current', 'tobacco_history')


def cohort_rows(run):
    """Cohort table of a run with integer person ids and datetime index dates."""
    t = pd.read_parquet(POPULATION_WORK / ('cohort_%s' % run) / 'baseline_X.parquet')
    t['person_id'] = t.person_id.astype(np.int64)
    t['index_date'] = pd.to_datetime(t.index_date)
    return t


def episode_keys(run):
    """Person-index pairs of every analysed episode of a run: labelled and source-1 episodes (labelled run), pool
    episodes of CDR v9 (unlabelled run)."""
    tab = cohort_rows(run).drop_duplicates('episode_id').set_index('episode_id')
    ids = []
    for comparison in COMPARISONS:
        if run == 'labelled':
            ids += [np.load(POPULATION_WORK / ('labelled_%s.npz' % comparison))['episode_id'],
                    np.load(POPULATION_WORK / ('cohort_without_wgs_%s.npz' % comparison))['episode_id']]
        else:
            U = np.load(POPULATION_WORK / ('unlabelled_%s.npz' % comparison))
            ids.append(U['episode_id'][np.isin(U['source'], POOL_SOURCES)])
    return tab.loc[np.concatenate(ids), ['person_id', 'index_date']].drop_duplicates()


def history(run):
    """Treatment and tobacco flags and the smoking status observation of every person-index pair of a run (queried
    once, cached in WORK_DIR)."""
    path = WORK_DIR / ('prevent_history_%s.parquet' % run)
    if not path.exists():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        keys = episode_keys(run)
        config = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ArrayQueryParameter('pid', 'INT64', keys.person_id.tolist()),
            bigquery.ArrayQueryParameter('idx', 'DATE', keys.index_date.dt.date.tolist())])
        bigquery.Client().query(HISTORY.format(cdr=CDR[run]), job_config=config).to_dataframe().to_parquet(path)
    r = pd.read_parquet(path)
    r['person_id'] = r.person_id.astype(np.int64)
    r['index_date'] = pd.to_datetime(r.index_date)
    wide = pd.crosstab([r.person_id, r.index_date], r.kind).clip(upper=1)
    wide['smoking_status'] = r[r.kind.eq('smoking')].set_index(['person_id', 'index_date']).val.reindex(wide.index)
    for c in FLAGS:
        if c not in wide:
            wide[c] = 0
    return wide.drop(columns=['smoking'], errors='ignore').reset_index()


def inputs(run):
    """Cohort table of a run with the queried inputs."""
    t = cohort_rows(run).merge(history(run), on=['person_id', 'index_date'], how='left')
    for c in FLAGS:
        t[c] = t[c].fillna(0)
    return t


def current_smoking(t):
    """Current smoking (0/1) and its source: status observation, else tobacco-use condition, else survey, else none."""
    status = t.smoking_status.fillna('')
    observed = status.str.contains('current|every day|some day|heavy|light|former|never').to_numpy()
    current = status.str.contains('current|every day|some day|heavy|light').to_numpy()
    cond_current, cond_history = t.tobacco_current.to_numpy() > 0, t.tobacco_history.to_numpy() > 0
    survey = t.reindex(columns=['current_smoker', 'former_smoker', 'never_smoker'])
    surveyed = survey.notna().any(axis=1).to_numpy()
    survey_current = pd.to_numeric(survey.current_smoker, errors='coerce').fillna(0).to_numpy() > 0
    smoker = np.select([observed, cond_current, cond_history, surveyed], [current, True, False, survey_current], False)
    source = np.select([observed, cond_current | cond_history, surveyed], ['status', 'condition', 'survey'], 'none')
    return smoker.astype(float), source


def terms(age, sbp, bp_treatment, tc, hdl, statin, smoker, egfr, uacr, hba1c):
    """The 32 PREVENT terms (diabetes = 1, no BMI, social deprivation index missing; cholesterol in mg/dL, UACR in mg/g,
    NaN UACR or HbA1c = not available), inputs already set inside the published ranges."""
    n = len(age)
    one, zero = np.ones(n), np.zeros(n)
    a = (age - 55) / 10
    nonhdl, h = (tc - hdl) / MG_DL_PER_MMOL_L - 3.5, (hdl / MG_DL_PER_MMOL_L - 1.3) / .3
    s1, s2 = (np.minimum(sbp, 110) - 110) / 20, (np.maximum(sbp, 110) - 130) / 20
    e1, e2 = (np.minimum(egfr, 60) - 60) / -15, (np.maximum(egfr, 60) - 90) / -15
    has_uacr, has_hba1c = ~np.isnan(uacr), ~np.isnan(hba1c)
    ln_uacr = np.where(has_uacr, np.log(np.nan_to_num(uacr, nan=1.0)), 0.0)
    a1c = np.where(has_hba1c, np.nan_to_num(hba1c, nan=5.3) - 5.3, 0.0)
    return np.column_stack([a, a * a, nonhdl, h, s1, s2, one, smoker, zero, zero, e1, e2, bp_treatment, statin,
                            bp_treatment * s2, statin * nonhdl, a * nonhdl, a * h, a * s2, a, a * smoker, zero, a * e1,
                            zero, zero, one, ln_uacr, (~has_uacr).astype(float), zero, a1c,
                            (~has_hba1c).astype(float), one])


def model_of(uacr, hba1c):
    has_uacr, has_hba1c = ~np.isnan(uacr), ~np.isnan(hba1c)
    return np.where(has_uacr & has_hba1c, 'full', np.where(has_hba1c, 'hba1c', np.where(has_uacr, 'uacr', 'base')))


def linear_predictor(t, medians):
    """PREVENT 10-year total CVD log-odds of every row of t, and the model used."""
    f = lambda c: pd.to_numeric(t[c], errors='coerce').astype(float).to_numpy()  # noqa: E731
    clip = lambda x, k: np.clip(x, *RANGES[k])  # noqa: E731
    sbp, tc, hdl, egfr = (np.where(np.isnan(f(c)), medians[c], f(c)) for c in
                          ('baseline_sbp', 'baseline_total_chol_mmol_l', 'baseline_hdl_mmol_l', 'baseline_egfr'))
    uacr, hba1c = f('baseline_uacr_mg_mmol') * MG_G_PER_MG_MMOL, f('baseline_hba1c_pct')
    smoker, _ = current_smoking(t)
    T = terms(clip(f('age_at_index'), 'age'), clip(sbp, 'sbp'), t.bp_treatment.to_numpy(float),
              clip(tc * MG_DL_PER_MMOL_L, 'tc'), clip(hdl * MG_DL_PER_MMOL_L, 'hdl'), t.statin.to_numpy(float), smoker,
              clip(egfr, 'egfr'), clip(uacr, 'uacr'), clip(hba1c, 'hba1c'))
    model = model_of(uacr, hba1c)
    sex = np.where(t.sex_binary.eq('Female').to_numpy(), 'F', 'M')
    B = np.vstack([TOTAL_CVD[(m, s)] for m, s in zip(model, sex)])
    return (T * B).sum(axis=1), model


class Coordinate:
    """The PREVENT coordinate of every comparison."""

    def __init__(self):
        self.labelled, self.unlabelled = inputs('labelled'), inputs('unlabelled')

    @staticmethod
    def rows(table, comparison, episode_ids):
        t = table.loc[table.pair_id.eq(comparison)].drop_duplicates('episode_id').set_index('episode_id')
        return t.loc[episode_ids].copy()

    def __call__(self, comparison):
        """Standardized logit coordinate of the labelled rows and the pool rows of population_inputs (source 1, then
        CDR v9), with the predicted risks and the input sources of the labelled rows."""
        L = np.load(POPULATION_WORK / ('labelled_%s.npz' % comparison))
        S1 = np.load(POPULATION_WORK / ('cohort_without_wgs_%s.npz' % comparison))
        U = np.load(POPULATION_WORK / ('unlabelled_%s.npz' % comparison))
        lab = self.rows(self.labelled, comparison, L['episode_id'])
        pool = pd.concat([self.rows(self.labelled, comparison, S1['episode_id']),
                          self.rows(self.unlabelled, comparison, U['episode_id'][np.isin(U['source'], POOL_SOURCES)])])
        medians = {c: float(pd.to_numeric(lab[c], errors='coerce').median())
                   for c in ('baseline_sbp', 'baseline_total_chol_mmol_l', 'baseline_hdl_mmol_l', 'baseline_egfr')}
        eta, model = linear_predictor(lab, medians)
        eta_pool, _ = linear_predictor(pool, medians)
        mu, sd = float(eta.mean()), float(eta.std())
        _, source = current_smoking(lab)
        f = lambda c: pd.to_numeric(lab[c], errors='coerce')  # noqa: E731
        shares = dict(labelled_rows=len(lab))
        for m in ('full', 'hba1c', 'uacr', 'base'):
            shares['model_' + m] = float((model == m).mean())
        for c in ('baseline_sbp', 'baseline_total_chol_mmol_l', 'baseline_hdl_mmol_l', 'baseline_egfr',
                  'baseline_hba1c_pct', 'baseline_uacr_mg_mmol'):
            shares['missing_' + c] = float(f(c).isna().mean())
        age = f('age_at_index')
        shares['age_outside_30_79'] = float(((age < 30) | (age > 79)).mean())
        for s in ('status', 'condition', 'survey', 'none'):
            shares['smoking_from_' + s] = float((source == s).mean())
        shares['current_smoking'] = float(current_smoking(lab)[0].mean())
        shares['bp_treatment'] = float(lab.bp_treatment.mean())
        shares['statin'] = float(lab.statin.mean())
        shares['median_predicted_risk'] = float(np.median(1 / (1 + np.exp(-eta))))
        return dict(z=(eta - mu) / sd, z_pool=(eta_pool - mu) / sd, pred=1 / (1 + np.exp(-eta)),
                    pred_pool=1 / (1 + np.exp(-eta_pool)), episode=lab.index.to_numpy(),
                    episode_pool=pool.index.to_numpy(), inputs=shares)
