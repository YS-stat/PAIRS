"""Supplementary tables of the paper that are not written by the analysis folders themselves (aggregate outputs only).

Reads the final analysis folders (kidney/, cvd/, weight/: population and subgroup_and_individual) and their row-level
work directories on the VM, and writes to paper_tables/results/:
  baseline_characteristics.csv   labelled cohort by comparison and arm, unweighted
  covariate_balance.csv          SMD of every design column before and after overlap weighting (Supplementary Data 1)
  covariate_balance_summary.csv  per comparison: columns, max and mean |SMD|, columns with |SMD| >= 0.10
  missing_data.csv               share of missing values of the continuous baseline covariates
  covariate_concepts.csv         concept sets of the propensity score with their OMOP concept ids (Supplementary Data 1)
  local_effects.csv              every local estimate of the three outcomes (Supplementary Data 2)
  subgroup_levels.csv            every subgroup-level estimate, both variance conventions (Supplementary Data 2)
The SMD is the difference of the arm means divided by the square root of the mean of the two within-arm variances,
over the standardized design matrix of the propensity score (the balance-gate definition of the analysis code).
Disclosure (All of Us policy): a share that rests on 1..20 episodes is withheld (<=20); in a block of categories that
add up to 100% (race and ethnicity of an arm), the other cells of a block with a withheld cell are coarsened to a count
rounded to the nearest 10 (at least 30) and marked ~, so the withheld cell cannot be recovered by subtraction.
Run from AoU_GLP1_analysis/: python3 paper_tables/supplement_tables.py
"""
import ast
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import db_dtypes  # noqa: F401  (the dbdate columns of the cohort tables)
except ImportError:
    pass

BASE = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'
OUTCOMES = ('kidney', 'cvd', 'weight')
SMALL = 20
NOT_RECORDED = ('I prefer not to answer', 'None Indicated', 'None of these', 'PMI: Skip')
RACE_BLOCK = ('White NH', 'Black NH', 'Hispanic', 'Asian NH', 'Other NH', 'Not recorded')
CONTINUOUS = ['baseline_creatinine_mg_dl', 'baseline_egfr', 'baseline_hba1c_pct', 'baseline_bmi', 'baseline_weight_kg',
              'baseline_height_m', 'baseline_sbp', 'baseline_dbp', 'baseline_ldl_mmol_l', 'baseline_hdl_mmol_l',
              'baseline_total_chol_mmol_l', 'baseline_triglycerides_mmol_l', 'baseline_glucose_mmol_l',
              'baseline_fasting_glucose_mmol_l', 'baseline_uacr_mg_mmol', 'deprivation_index', 'current_smoker',
              'healthcare_delay_yes']
HISTORY = [('condition__Heart_failure__ever_preindex', 'Heart failure'),
           ('condition__Ischemic_heart_disease__ever_preindex', 'Ischaemic heart disease'),
           ('cv_ascvd_history', 'ASCVD'), ('condition__Hypertension__ever_preindex', 'Hypertension'),
           ('historical_med__metformin__active_at_index', 'Metformin'),
           ('historical_med__insulin__active_at_index', 'Insulin'),
           ('historical_med__statin__active_at_index', 'Statin')]


def work(outcome):
    return Path.home() / ('%s_population_work' % outcome)


def comparisons(outcome):
    names = [Path(f).name[len('assembly_state_'):-len('.json')] for f in glob.glob(str(work(outcome) / 'assembly_state_*.json'))]
    assert names, outcome
    return sorted(names)


def labelled(outcome, comparison):
    """The labelled analysis file of the comparison (weight loss: the 15% target; X, A and the overlap weights are the
    same for the three targets, checked here)."""
    if outcome != 'weight':
        return np.load(work(outcome) / ('labelled_%s.npz' % comparison), allow_pickle=True)
    f = np.load(work(outcome) / ('labelled_%s_ge15.npz' % comparison), allow_pickle=True)
    g = np.load(work(outcome) / ('labelled_%s_ge5.npz' % comparison), allow_pickle=True)
    for k in ('X_ps', 'A', 'overlap_weight'):
        assert np.array_equal(f[k], g[k]), (comparison, k)
    return f


def small(k):
    return 1 <= int(k) <= SMALL


def coarse(k):
    return max(30, 10 * int(math.floor(k / 10.0 + 0.5)))


def share(mask, n=None):
    """Percentage of True in mask (over n rows if given), withheld when it rests on 1..20 episodes."""
    k, n = int(np.sum(mask)), len(mask) if n is None else n
    return '<=20' if small(k) or small(n - k) else '%.1f' % (100.0 * k / n)


def mean_sd(v):
    v = pd.Series(v).dropna()
    return '%.1f (%.1f)' % (v.mean(), v.std())


def smd(x, a, w):
    stats = []
    for g in (1, 0):
        xg, wg = x[a == g], w[a == g]
        m = (wg[:, None] * xg).sum(0) / wg.sum()
        stats.append((m, (wg[:, None] * (xg - m) ** 2).sum(0) / wg.sum()))
    s = np.sqrt((stats[0][1] + stats[1][1]) / 2)
    return np.where(s > 0, (stats[0][0] - stats[1][0]) / np.where(s > 0, s, 1.0), 0.0)


# ---------------------------------------------------------------------------- baseline characteristics
def race_group(x):
    hispanic = x['ethnicity'].eq('Hispanic or Latino')
    race = x['race']
    return np.where(hispanic, 'Hispanic', np.where(race.eq('White'), 'White NH', np.where(
        race.eq('Black or African American'), 'Black NH', np.where(race.eq('Asian'), 'Asian NH', np.where(
            race.isin(NOT_RECORDED) | race.isna(), 'Not recorded', 'Other NH')))))


def race_block(g):
    """Race and ethnicity shares of one arm; a block with a cell of 1..20 has its other cells coarsened."""
    n = len(g)
    k = {r: int((g['race_group'] == r).sum()) for r in RACE_BLOCK}
    if not any(small(v) for v in k.values()):
        return {r: '%.1f' % (100.0 * v / n) for r, v in k.items()}
    return {r: '<=20' if small(v) else ('0.0' if v == 0 else '~%.0f' % (100.0 * coarse(v) / n)) for r, v in k.items()}


def describe(g, outcome, bmi):
    out = {'Episodes': str(len(g)), 'Age, mean (SD)': mean_sd(g['age_at_index']),
           'Age >=65, %': share(g['age_at_index'] >= 65), 'Female, %': share(g['sex_at_birth'].eq('Female'))}
    out.update({r + ', %': v for r, v in race_block(g).items()})
    y = np.percentile(g['year'], [50, 25, 75])
    out['Index year, median (IQR)'] = '%d (%d-%d)' % tuple(y)
    for col, lab in (('baseline_egfr', 'eGFR'), ('baseline_hba1c_pct', 'HbA1c'), (bmi, 'BMI'), ('baseline_sbp', 'SBP')):
        out[lab + ', mean (SD)'] = mean_sd(g[col])
        out[lab + ' measured, %'] = share(g[col].notna())
    egfr = g['baseline_egfr'].dropna()
    out['eGFR <60, % of measured'] = share(egfr < 60)
    if outcome == 'kidney':
        uacr = g['baseline_uacr_mg_mmol'].dropna()
        out['uACR measured, %'] = share(g['baseline_uacr_mg_mmol'].notna())
        out['uACR >=3, % of measured'] = share(uacr >= 3)
    if outcome == 'weight':
        out['Weight kg, mean (SD)'] = mean_sd(g['w0_kg'])
        out['BMI >=35, %'] = share(g['bmi0'] >= 35)
        out['BMI >=40, %'] = share(g['bmi0'] >= 40)
        out['Type 2 diabetes, %'] = share(g['t2d_pre'].astype(float) > 0)
    for col, lab in HISTORY:
        if col in g:
            out[lab + ', %'] = share(g[col].astype(float) > 0)
    if outcome != 'weight':
        out['Follow-up days, median'] = '%d' % np.median(g['followup_days'])
    return out


def baseline(outcome, cohort):
    rows = []
    for c in comparisons(outcome):
        f = labelled(outcome, c)
        e = pd.DataFrame({'episode_id': f['episode_id'].astype(str), 'A_file': f['A'].astype(int),
                          'followup_days': f['time_days'].astype(float),
                          'year': pd.to_datetime(pd.Series(f['index_date'])).dt.year.values})
        x = cohort[cohort['pair_id'] == c].drop_duplicates('episode_id').merge(e, on='episode_id', how='inner')
        assert len(x) == len(e) and (x['A'].astype(int) == x['A_file']).all(), c
        x['race_group'] = race_group(x)
        bmi = 'bmi0' if outcome == 'weight' else 'baseline_bmi'
        t, k = describe(x[x['A_file'] == 1], outcome, bmi), describe(x[x['A_file'] == 0], outcome, bmi)
        rows += [dict(outcome=outcome, comparison=c, characteristic=lab, target=t[lab], comparator=k[lab]) for lab in t]
    return rows


# ---------------------------------------------------------------------------- balance and missing data
def balance(outcome):
    rows, summary = [], []
    for c in comparisons(outcome):
        f = labelled(outcome, c)
        names = json.load(open(work(outcome) / ('assembly_state_%s.json' % c)))['feature_names']
        x, a, w = f['X_ps'].astype(float), f['A'].astype(int), f['overlap_weight'].astype(float)
        assert x.shape[1] == len(names), c
        before, after = smd(x, a, np.ones(len(a))), smd(x, a, w)
        rows += [dict(outcome=outcome, comparison=c, column=n, smd_unweighted=b, smd_overlap_weighted=q)
                 for n, b, q in zip(names, before, after)]
        summary.append(dict(outcome=outcome, comparison=c, columns=len(names), max_abs_smd_unweighted=abs(before).max(),
                            max_abs_smd_weighted=abs(after).max(), mean_abs_smd_unweighted=abs(before).mean(),
                            mean_abs_smd_weighted=abs(after).mean(), columns_ge_010_unweighted=int((abs(before) >= .1).sum()),
                            columns_ge_010_weighted=int((abs(after) >= .1).sum()),
                            largest_weighted=names[int(abs(after).argmax())]))
    return rows, summary


def missing(outcome, cohort):
    rows = []
    for c in comparisons(outcome):
        ids = set(labelled(outcome, c)['episode_id'].astype(str))
        x = cohort[(cohort['pair_id'] == c) & cohort['episode_id'].isin(ids)].drop_duplicates('episode_id')
        assert len(x) == len(ids), c
        for col in CONTINUOUS:
            rows.append(dict(outcome=outcome, comparison=c, covariate=col, missing_pct=share(x[col].isna())))
    return rows


# ---------------------------------------------------------------------------- concepts and Supplementary Data 2
def concepts(outcome):
    tree = ast.parse(open(BASE / outcome / 'population' / 'cohort.py').read())
    node = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'ROOTS' for t in n.targets)]
    assert len(node) == 1, outcome
    rows = []
    for call in node[0].value.elts:
        set_name, component, domain, concept_id = [ast.literal_eval(a) for a in call.args]
        rows.append(dict(outcome=outcome, concept_set=set_name, component=component, domain=domain, concept_id=concept_id))
    return rows


def collected(name, tag=None):
    parts = []
    for o in OUTCOMES:
        d = pd.read_csv(BASE / o / 'subgroup_and_individual' / 'results' / name)
        d.insert(0, 'outcome', o)
        if tag:
            d.insert(1, 'table', tag)
        parts.append(d)
    return pd.concat(parts, ignore_index=True, sort=False)


COUNT_COLUMNS = ('persons', 'n_A1', 'n_A0', 'events_A1', 'events_A0', 'rs_n_A0', 'rs_n_A1', 'pool_cohort_without_wgs_A1',
                 'pool_cohort_without_wgs_A0', 'pool_cdr_v9_A1', 'pool_cdr_v9_A0', 'pool_cohort_unlabelled_A1',
                 'pool_cohort_unlabelled_A0', 'n_evaluation_rows', 'columns', 'columns_ge_010_unweighted',
                 'columns_ge_010_weighted')


def check_counts(df, name):
    """No count column may show 1..20: values are 0, larger than 20, <=20 or a coarsened ~count."""
    for c in [c for c in df.columns if c in COUNT_COLUMNS]:
        for v in df[c].dropna().astype(str):
            m = re.fullmatch(r'([0-9]+)([.]0+)?', v)
            ok = (int(m.group(1)) == 0 or int(m.group(1)) > SMALL) if m else (v == '<=20' or re.fullmatch(r'~[0-9]+', v))
            assert ok, (name, c, v)


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    base_rows, bal_rows, bal_summary, miss_rows, concept_rows = [], [], [], [], []
    for o in OUTCOMES:
        cohort = pd.read_parquet(work(o) / 'cohort_labelled' / 'baseline_X.parquet')
        cohort['episode_id'] = cohort['episode_id'].astype(str)
        base_rows += baseline(o, cohort)
        miss_rows += missing(o, cohort)
        r, s = balance(o)
        bal_rows += r
        bal_summary += s
        concept_rows += concepts(o)
    tables = {'baseline_characteristics': pd.DataFrame(base_rows), 'covariate_balance': pd.DataFrame(bal_rows),
              'covariate_balance_summary': pd.DataFrame(bal_summary), 'missing_data': pd.DataFrame(miss_rows),
              'covariate_concepts': pd.DataFrame(concept_rows),
              'local_effects': pd.concat([collected('decision_grid.csv', 'grid81_main_coordinate'),
                                          collected('risk_localized_effects.csv', 'deciles_all_coordinates')],
                                         ignore_index=True, sort=False),
              'subgroup_levels': collected('subgroup_levels.csv')}
    for name, df in tables.items():
        check_counts(df, name)
        df.to_csv(RESULTS / (name + '.csv'), index=False)
        print('%-28s %7d rows' % (name, len(df)))
    # QA lines (aggregate): number sums of the baseline tables per comparison, balance summary, missingness ranges
    b = tables['baseline_characteristics']
    for (o, c), g in b.groupby(['outcome', 'comparison'], sort=False):
        num = lambda h: sum(float(v) for col in ('target', 'comparator') for s in h[col] for v in re.findall(r'[0-9.]+', s))
        rest = g[~g['characteristic'].isin([r + ', %' for r in RACE_BLOCK])]
        print('QA baseline %-7s %-32s all %.1f without race %.1f' % (o, c, num(g), num(rest)))
    print(tables['covariate_balance_summary'].drop(columns='largest_weighted').round(4).to_string(index=False))
