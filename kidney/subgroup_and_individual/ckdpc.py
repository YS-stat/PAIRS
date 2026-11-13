"""Main localization coordinate: the CKD Prognosis Consortium (CKD-PC) equation for a decline of 40% or more in eGFR
or kidney failure over 2-3 years, population with diabetes, model 2 (Grams et al., Diabetes Care 2022;45:2055-63;
coefficients, centring and constants of its Supplementary Table S5). No outcome of this study enters the coordinate.

Inputs of an episode with index date d (cohort table of its run; CDR of its run for the queried inputs):
- age, sex, eGFR, systolic blood pressure, BMI and HbA1c of the cohort table (missing SBP, BMI or HbA1c: the labelled
  median of the comparison); insulin and oral glucose-lowering drugs from the pre-index drug features (2 years);
- ln urine albumin-to-creatinine ratio (ACR, mg/g): the most recent usable value in [d - 730, d] of, in this order,
  direct urine ACR (the cohort code's unit rule), same-day urine albumin and urine creatinine, urine protein-to-creatinine
  ratio and urine dipstick protein (the crude conversions of Sumida et al., Ann Intern Med 2020;173:426-35); otherwise
  a linear regression of ln ACR on baseline covariates, fitted on the labelled and source-1 episodes with a value;
- history of heart failure, coronary heart disease and atrial fibrillation (condition descendants before d);
  antihypertensive use (ATC C02, C03, C07, C08 or C09 dispensed in [d - 365, d - 1]);
- smoking: the latest tobacco smoking status observation (LOINC 72166-2) in [d - 730, d], else a tobacco-use condition
  (current within 730 days, history at any time), else the pre-index survey, else the prevalence of the equation's
  development cohorts with diabetes (Table 1 of the article).
The equations are stratified at eGFR 60 mL/min/1.73m2 as published. The coordinate is the logit of the predicted risk,
standardized with the labelled mean and standard deviation of the comparison, as every coordinate is. Queried rows are
cached in WORK_DIR (row level, VM only).
"""
import numpy as np
import pandas as pd
from google.cloud import bigquery
from sklearn.linear_model import LinearRegression

from protocol import WORK_DIR

from config import CDR_LABELLED, CDR_UNLABELLED, COMPARISONS, POOL_SOURCES, WORK_DIR as POPULATION_WORK  # noqa: E402

# Supplementary Table S5, diabetes: coefficients on the centred inputs, and the constant.
COEFFICIENTS = {
    'ge60': dict(age=.1465, male=-.2481, egfr=-.0562, lacr=.4098, sbp=.1518, htn=.2846, sbp_htn=-.0321, hf=.9234,
                 chd=.2168, afib=.3087, current=.1186, former=.0777, bmi=.0308, hba1c=.0987, oral=-.0638, insulin=.2359,
                 constant=-4.2125),
    'lt60': dict(age=-.1725, male=-.1452, egfr=-.0769, lacr=.4658, sbp=.2068, htn=.1665, sbp_htn=-.0549, hf=.4216,
                 chd=.2173, afib=.0456, current=-.0338, former=.1386, bmi=.0253, hba1c=-.0031, oral=-.1232, insulin=.0980,
                 constant=-3.2874)}
EGFR_CENTRE = dict(ge60=85, lt60=45)
SMOKING_PREVALENCE = dict(ge60=dict(current=.081, former=.20), lt60=dict(current=.063, former=.26))
ORAL_GLUCOSE_LOWERING = ('historical_med__metformin__', 'drug__DPP4_inhibitors__', 'drug__Sulfonylureas__',
                         'drug__SGLT2_inhibitors__', 'drug__Thiazolidinediones__', 'drug__Alpha_glucosidase_inhibitors__',
                         'drug__Oral_combinations__')

EPISODES = """
WITH ep AS (
  SELECT p AS person_id, d AS index_date FROM UNNEST(@pid) p WITH OFFSET i JOIN UNNEST(@idx) d WITH OFFSET j ON i = j)
"""
ALBUMINURIA = EPISODES + """,
kinds AS (
  SELECT descendant_concept_id concept_id, 'acr' kind FROM `{cdr}.concept_ancestor`
    WHERE ancestor_concept_id IN (3001802, 3034485, 4108431)
  UNION DISTINCT SELECT descendant_concept_id, 'alb' FROM `{cdr}.concept_ancestor`
    WHERE ancestor_concept_id IN (3000034, 3012516, 3039775, 4152996)
  UNION DISTINCT SELECT descendant_concept_id, 'ucr' FROM `{cdr}.concept_ancestor`
    WHERE ancestor_concept_id IN (3001349, 3017250, 3037052, 4150621)
  UNION DISTINCT SELECT concept_id, 'pcr' FROM `{cdr}.concept` WHERE vocabulary_id = 'LOINC'
    AND REGEXP_CONTAINS(concept_name, r'^Protein/Creatinine .*in Urine')
  UNION DISTINCT SELECT concept_id, 'dip' FROM `{cdr}.concept` WHERE vocabulary_id = 'LOINC'
    AND REGEXP_CONTAINS(concept_name, r'^Protein .*in Urine by (Automated )?[Tt]est strip'))
SELECT ep.person_id, ep.index_date, k.kind, DATE(m.measurement_datetime) d, m.value_as_number v,
       LOWER(IFNULL(u.concept_name, '')) unit, LOWER(IFNULL(vc.concept_name, '')) vcat,
       LOWER(IFNULL(m.value_source_value, '')) vsrc
FROM ep JOIN `{cdr}.measurement` m ON m.person_id = ep.person_id
JOIN kinds k ON k.concept_id = m.measurement_concept_id
LEFT JOIN `{cdr}.concept` u ON u.concept_id = m.unit_concept_id
LEFT JOIN `{cdr}.concept` vc ON vc.concept_id = m.value_as_concept_id
WHERE DATE(m.measurement_datetime) BETWEEN DATE_SUB(ep.index_date, INTERVAL 730 DAY) AND ep.index_date
"""
HISTORY = EPISODES + """,
cond AS (
  SELECT descendant_concept_id cid, 'hf' kind FROM `{cdr}.concept_ancestor` WHERE ancestor_concept_id = 316139
  UNION DISTINCT SELECT descendant_concept_id, 'chd' FROM `{cdr}.concept_ancestor`
    WHERE ancestor_concept_id IN (4185932, 317576, 4329847, 321318)
  UNION DISTINCT SELECT descendant_concept_id, 'afib' FROM `{cdr}.concept_ancestor` WHERE ancestor_concept_id = 313217
  UNION DISTINCT SELECT concept_id, IF(REGEXP_CONTAINS(LOWER(concept_name), r'history of'), 'tobacco_history',
                                       'tobacco_current')
    FROM `{cdr}.concept` WHERE domain_id = 'Condition' AND standard_concept = 'S'
    AND REGEXP_CONTAINS(LOWER(concept_name), r'(nicotine|tobacco) (dependence|use)')),
hx AS (
  SELECT ep.person_id, ep.index_date, c.kind, CAST(NULL AS STRING) val FROM ep
  JOIN `{cdr}.condition_occurrence` co ON co.person_id = ep.person_id
  JOIN cond c ON c.cid = co.condition_concept_id
  WHERE co.condition_start_date < ep.index_date
    AND (c.kind != 'tobacco_current' OR co.condition_start_date >= DATE_SUB(ep.index_date, INTERVAL 730 DAY))
  GROUP BY 1, 2, 3),
atc AS (
  SELECT ca.descendant_concept_id cid FROM `{cdr}.concept` a
  JOIN `{cdr}.concept_ancestor` ca ON ca.ancestor_concept_id = a.concept_id
  WHERE a.vocabulary_id = 'ATC' AND a.concept_code IN ('C02', 'C03', 'C07', 'C08', 'C09')),
htn AS (
  SELECT ep.person_id, ep.index_date, 'htn' kind, CAST(NULL AS STRING) val FROM ep
  JOIN `{cdr}.drug_exposure` de ON de.person_id = ep.person_id
  WHERE de.drug_concept_id IN (SELECT cid FROM atc)
    AND de.drug_exposure_start_date BETWEEN DATE_SUB(ep.index_date, INTERVAL 365 DAY)
                                        AND DATE_SUB(ep.index_date, INTERVAL 1 DAY)
  GROUP BY 1, 2),
smk AS (
  SELECT ep.person_id, ep.index_date, 'smoking' kind, LOWER(IFNULL(v.concept_name, '')) val FROM ep
  JOIN `{cdr}.observation` o ON o.person_id = ep.person_id
  JOIN `{cdr}.concept` oc ON oc.concept_id = o.observation_concept_id
  LEFT JOIN `{cdr}.concept` v ON v.concept_id = o.value_as_concept_id
  WHERE oc.vocabulary_id = 'LOINC' AND oc.concept_code = '72166-2'
    AND o.observation_date BETWEEN DATE_SUB(ep.index_date, INTERVAL 730 DAY) AND ep.index_date
  QUALIFY ROW_NUMBER() OVER (PARTITION BY ep.person_id, ep.index_date ORDER BY o.observation_date DESC) = 1)
SELECT * FROM hx UNION ALL SELECT * FROM htn UNION ALL SELECT * FROM smk
"""
CDR = dict(labelled=CDR_LABELLED, unlabelled=CDR_UNLABELLED)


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


def query(sql, run):
    """Rows of a query over the episodes of a run, cached in WORK_DIR."""
    name = 'ckdpc_%s_%s.parquet' % ('albuminuria' if sql is ALBUMINURIA else 'history', run)
    path = WORK_DIR / name
    if not path.exists():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        keys = episode_keys(run)
        config = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ArrayQueryParameter('pid', 'INT64', keys.person_id.tolist()),
            bigquery.ArrayQueryParameter('idx', 'DATE', keys.index_date.dt.date.tolist())])
        bigquery.Client().query(sql.format(cdr=CDR[run]), job_config=config).to_dataframe().to_parquet(path)
    rows = pd.read_parquet(path)
    rows['person_id'] = rows.person_id.astype(np.int64)
    rows['index_date'] = pd.to_datetime(rows.index_date)
    return rows


def contains(s, *keys):
    return np.logical_or.reduce([s.str.contains(k, regex=False) for k in keys])


def latest(df, column):
    out = df.sort_values('d').groupby(['person_id', 'index_date'], as_index=False).last()
    return out[['person_id', 'index_date', 'lacr']].rename(columns={'lacr': column})


def albuminuria(run):
    """ln ACR (mg/g) by source for every person-index pair of a run: direct, pair, pcr, dipstick."""
    r = query(ALBUMINURIA, run)
    a = r[r.kind.eq('acr') & r.v.notna()]
    a = a[~(contains(a.unit, 'per liter', 'per deciliter') | a.unit.eq('ratio')) & a.v.between(0, 5000)]
    parts = [latest(a.assign(lacr=np.log(a.v.clip(lower=1))), 'direct')]
    al = r[r.kind.eq('alb') & r.v.notna()].copy()
    al['mg_l'] = np.where(al.unit.eq('milligram per deciliter'), al.v * 10,
                          np.where(al.unit.isin(['milligram per liter', 'microgram per milliliter']), al.v, np.nan))
    cr = r[r.kind.eq('ucr') & r.v.notna()].copy()
    cr['g_l'] = np.where(cr.unit.eq('milligram per deciliter') & cr.v.between(5, 600), cr.v * .01, np.nan)
    pair = al.dropna(subset=['mg_l'])[['person_id', 'index_date', 'd', 'mg_l']].merge(
        cr.dropna(subset=['g_l'])[['person_id', 'index_date', 'd', 'g_l']], on=['person_id', 'index_date', 'd'])
    pair['acr'] = pair.mg_l / pair.g_l
    pair = pair[pair.acr.between(0, 5000)]
    parts.append(latest(pair.assign(lacr=np.log(pair.acr.clip(lower=1))), 'pair'))
    p = r[r.kind.eq('pcr') & r.v.notna()].copy()
    blank = p.unit.isin(['', 'no matching concept'])
    per_mg = contains(p.unit, 'milligram per milligram') | p.unit.eq('ratio') | (blank & (p.v < 20))
    p['pcr'] = np.where(per_mg, p.v * 1000, np.where(contains(p.unit, 'milligram per gram') | blank, p.v, np.nan))
    p = p[p.pcr.between(10, 20000)]
    p['lacr'] = (5.3920 + .3072 * np.log(np.minimum(p.pcr / 50, 1)) + 1.5793 * np.log(np.clip(p.pcr / 500, .1, 1))
                 + 1.1266 * np.log(np.maximum(p.pcr / 500, 1)))
    parts.append(latest(p, 'pcr'))
    dp = r[r.kind.eq('dip')].copy()
    text = dp.vcat + ' ' + dp.vsrc
    level = pd.Series(np.nan, index=dp.index)
    numeric = dp.v.notna() & dp.unit.eq('milligram per deciliter')
    level[numeric] = pd.cut(dp.v[numeric], [-1, 0, 29.99, 99.99, 299.99, 1e9], labels=[0, 1, 2, 3, 4]).astype(float)
    for k, pattern in ((0, 'negative'), (0, 'not detected'), (0, 'normal'), (1, 'trace'), (2, '1+'), (3, '2+'),
                       (4, '3+'), (4, '4+')):
        level[level.isna() & text.str.contains(pattern, regex=False)] = k
    dp = dp.assign(level=level).dropna(subset=['level'])
    dp['lacr'] = 2.4738 + np.select([dp.level.eq(k) for k in (1, 2, 3, 4)], [.7539, 1.7243, 3.3475, 4.6399], 0.)
    parts.append(latest(dp, 'dipstick'))
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=['person_id', 'index_date'], how='outer')
    return out


def history(run):
    """History flags (hf, chd, afib, htn, tobacco_current, tobacco_history) and the smoking status observation."""
    r = query(HISTORY, run)
    wide = pd.crosstab([r.person_id, r.index_date], r.kind).clip(upper=1)
    wide['smoking_status'] = r[r.kind.eq('smoking')].set_index(['person_id', 'index_date']).val.reindex(wide.index)
    for c in ('hf', 'chd', 'afib', 'htn', 'tobacco_current', 'tobacco_history'):
        if c not in wide:
            wide[c] = 0
    return wide.drop(columns=['smoking'], errors='ignore').reset_index()


def inputs(run):
    """Cohort table of a run with the albuminuria sources and the history inputs."""
    t = cohort_rows(run).merge(albuminuria(run), on=['person_id', 'index_date'], how='left')
    t = t.merge(history(run), on=['person_id', 'index_date'], how='left')
    for c in ('hf', 'chd', 'afib', 'htn', 'tobacco_current', 'tobacco_history'):
        t[c] = t[c].fillna(0)
    t['lacr_observed'] = t.direct.fillna(t.pair).fillna(t.pcr).fillna(t.dipstick)
    return t


def flag(t, prefixes):
    cols = [p + s for p in prefixes for s in ('count_2y', 'recent_183d') if p + s in t]
    return (t[cols].apply(pd.to_numeric, errors='coerce').fillna(0) > 0).any(axis=1).to_numpy(float)


def imputation_covariates(t, medians):
    """Baseline covariates of the ln ACR imputation (no outcome); missing HbA1c, SBP and BMI take the medians of the
    imputation's fitting rows."""
    f = lambda c: pd.to_numeric(t[c], errors='coerce').astype(float)  # noqa: E731
    X = pd.DataFrame({'age': f('age_at_index'), 'male': t.sex_at_birth.eq('Male').astype(float),
                      'egfr': f('baseline_egfr'), 'egfr_lt60': (f('baseline_egfr') < 60).astype(float)}, index=t.index)
    for c in ('baseline_hba1c_pct', 'baseline_sbp', 'baseline_bmi'):
        X[c], X[c + '_missing'] = f(c).fillna(medians[c]), f(c).isna().astype(float)
    for root in ('Albuminuria', 'Microalbuminuria', 'Grade_A2_albuminuria', 'Grade_A3_albuminuria', 'Proteinuria',
                 'Diabetic_kidney_disorder', 'CKD_stage_3', 'CKD_stage_3A', 'CKD_stage_3B', 'CKD_stage_4'):
        c = 'condition__%s__ever_preindex' % root
        X[root] = (pd.to_numeric(t[c], errors='coerce').fillna(0) > 0).astype(float) if c in t else 0.
    for prefix in ('historical_med__insulin__', 'drug__ACE_inhibitors_plain__', 'drug__ACE_inhibitors_combinations__',
                   'drug__ARB_plain__', 'drug__ARB_combinations__'):
        X[prefix] = flag(t, [prefix])
    return X


def smoking(t, stratum):
    """Current and former smoking: status observation, else tobacco-use condition, else survey, else prevalence."""
    status = t.smoking_status.fillna('')
    current, former, never = (status.str.contains(p).to_numpy()
                              for p in ('current|every day|some day|heavy|light', 'former', 'never'))
    observed = current | former | never
    cond_current, cond_history = t.tobacco_current.to_numpy() > 0, t.tobacco_history.to_numpy() > 0
    survey = t.reindex(columns=['current_smoker', 'former_smoker', 'never_smoker'])
    surveyed = survey.notna().any(axis=1).to_numpy()
    survey_current = pd.to_numeric(survey.current_smoker, errors='coerce').fillna(0).to_numpy() > 0
    survey_former = pd.to_numeric(survey.former_smoker, errors='coerce').fillna(0).to_numpy() > 0
    known = observed | cond_current | cond_history | surveyed
    cur = np.select([observed, cond_current, cond_history, surveyed], [current, True, False, survey_current], False)
    fmr = np.select([observed, cond_current, cond_history, surveyed], [former, False, True, survey_former], False)
    prev_current = np.array([SMOKING_PREVALENCE[s]['current'] for s in stratum])
    prev_former = np.array([SMOKING_PREVALENCE[s]['former'] for s in stratum])
    return np.where(known, cur, prev_current), np.where(known, fmr, prev_former)


def linear_predictor(t, lacr, medians):
    """CKD-PC diabetes model 2 log-odds (Supplementary Table S5) of every row of t."""
    f = lambda c: pd.to_numeric(t[c], errors='coerce').astype(float)  # noqa: E731
    age, egfr = f('age_at_index').to_numpy(), f('baseline_egfr').to_numpy()
    sbp, bmi, hba1c = (f(c).fillna(medians[c]).to_numpy() for c in ('baseline_sbp', 'baseline_bmi', 'baseline_hba1c_pct'))
    stratum = np.where(egfr >= 60, 'ge60', 'lt60')
    current, former = smoking(t, stratum)
    x = dict(age=(age - 60) / 10, male=t.sex_at_birth.eq('Male').to_numpy(float) - .5,
             egfr=(egfr - np.where(egfr >= 60, EGFR_CENTRE['ge60'], EGFR_CENTRE['lt60'])) / 5,
             lacr=lacr - np.log(10), sbp=(sbp - 130) / 20, htn=t.htn.to_numpy(float), hf=t.hf.to_numpy(float) - .05,
             chd=t.chd.to_numpy(float) - .15, afib=t.afib.to_numpy(float), current=current, former=former,
             bmi=(bmi - 30) / 5, hba1c=hba1c - 7, oral=flag(t, ORAL_GLUCOSE_LOWERING),
             insulin=flag(t, ['historical_med__insulin__']))
    x['sbp_htn'] = x['sbp'] * x['htn']
    out = np.empty(len(t))
    for s in ('ge60', 'lt60'):
        sel = stratum == s
        b = COEFFICIENTS[s]
        out[sel] = b['constant'] + sum(b[k] * x[k][sel] for k in x)
    return out


class Coordinate:
    """The CKD-PC coordinate of every comparison; the ln ACR imputation is fitted once on the labelled and source-1
    episodes (labelled run) with a value."""

    def __init__(self):
        self.labelled, self.unlabelled = inputs('labelled'), inputs('unlabelled')
        u = self.labelled.drop_duplicates(['person_id', 'index_date'])
        u = u[u.lacr_observed.notna()]
        self.medians = {c: float(pd.to_numeric(u[c], errors='coerce').median())
                        for c in ('baseline_hba1c_pct', 'baseline_sbp', 'baseline_bmi')}
        X = imputation_covariates(u, self.medians)
        self.imputation = LinearRegression().fit(X, u.lacr_observed)
        self.imputation_r2 = float(self.imputation.score(X, u.lacr_observed))

    def rows(self, table, comparison, episode_ids):
        t = table.loc[table.pair_id.eq(comparison)].drop_duplicates('episode_id').set_index('episode_id')
        t = t.loc[episode_ids].copy()
        imputed = self.imputation.predict(imputation_covariates(t, self.medians))
        t['lacr'] = t.lacr_observed.fillna(pd.Series(imputed, index=t.index))
        return t

    def __call__(self, comparison):
        """Standardized logit coordinate of the labelled rows and the pool rows of population_inputs (source 1, then
        CDR v9), with the predicted risks and the albuminuria source shares of the labelled rows."""
        L = np.load(POPULATION_WORK / ('labelled_%s.npz' % comparison))
        S1 = np.load(POPULATION_WORK / ('cohort_without_wgs_%s.npz' % comparison))
        U = np.load(POPULATION_WORK / ('unlabelled_%s.npz' % comparison))
        lab = self.rows(self.labelled, comparison, L['episode_id'])
        pool = pd.concat([self.rows(self.labelled, comparison, S1['episode_id']),
                          self.rows(self.unlabelled, comparison, U['episode_id'][np.isin(U['source'], POOL_SOURCES)])])
        medians = {c: float(pd.to_numeric(lab[c], errors='coerce').median())
                   for c in ('baseline_sbp', 'baseline_bmi', 'baseline_hba1c_pct')}
        eta = linear_predictor(lab, lab.lacr.to_numpy(), medians)
        eta_pool = linear_predictor(pool, pool.lacr.to_numpy(), medians)
        mu, sd = float(eta.mean()), float(eta.std())
        first = lab.direct.notna()
        shares = dict(labelled_rows=len(lab), acr_direct=first.mean())
        for s in ('pair', 'pcr', 'dipstick'):
            first = first | lab[s].notna()
            shares['acr_up_to_' + s] = first.mean()
        shares['acr_imputed'] = 1 - first.mean()
        for c in ('hf', 'chd', 'afib', 'htn'):
            shares['prevalence_' + c] = (lab[c] > 0).mean()
        status = lab.smoking_status.fillna('').str.contains('current|every day|some day|heavy|light|former|never')
        condition = (lab.tobacco_current > 0) | (lab.tobacco_history > 0)
        survey = lab.reindex(columns=['current_smoker', 'former_smoker', 'never_smoker']).notna().any(axis=1)
        shares['smoking_from_status'] = status.mean()
        shares['smoking_from_condition'] = (condition & ~status).mean()
        shares['smoking_from_survey'] = (survey & ~status & ~condition).mean()
        shares['smoking_unknown'] = (~status & ~condition & ~survey).mean()
        return dict(z=(eta - mu) / sd, z_pool=(eta_pool - mu) / sd, pred=1 / (1 + np.exp(-eta)),
                    pred_pool=1 / (1 + np.exp(-eta_pool)), episode=lab.index.to_numpy(),
                    episode_pool=pool.index.to_numpy(), inputs={k: float(v) for k, v in shares.items()})
