"""Analysis features shared by the pipeline steps.

- comparison_assembly_source / assemble_rows / assembly_state / replay_assembly: the propensity-score design matrix
  (X assembly of the cohort code) for one comparison, and its replay on new rows with the labelled cohort's fitted
  imputation medians, dummy columns and scaler.
- harmonized_features: predictor and transport features with one meaning in both CDR versions.
- overlap_weight_feature: overlap weight of any row from the labelled cohort's propensity-score model.
- design_censor_date / post_index_weight_features: the 29 post-index weight and biomarker summaries inside the design follow-up.
- person_folds: cross-fitting folds by person.
- display_count / holm: All of Us count display rule and Holm-adjusted p-values.
"""
import numpy as np
import pandas as pd

from config import (DATA_END_LABELLED, DATA_END_UNLABELLED, FRAME_NAMES, HARMONIZE_DROP, INDEX_WINDOW,
                    RECORD_COUNT_MARK,
                    BIOMARKERS, N_FOLDS, POST_NAMES, RATIO_BINS, SEED, STRUCTURAL_PREFIXES)

ASSEMBLY_SPLIT = 'numeric_candidates = []'      # start of the fitted (data-dependent) part of the X assembly


def comparison_assembly_source(source_code, comparison):
    """X assembly code as executed for a comparison: SGLT2 comparisons also exclude SGLT2 target-history columns."""
    if 'SGLT2' not in comparison:
        return source_code
    out = source_code.replace('"glp1", "dpp4"', '"glp1", "sglt2", "dpp4"')
    assert out != source_code, 'SGLT2 target-history substitution did not apply'
    return out


def assemble_rows(source_code, frame):
    """Row-wise part of the X assembly (merges, derived columns) on a cohort frame whose baseline feature frames are
    already merged in. Output rows are sorted by episode_id, as in the X assembly."""
    assert source_code.count(ASSEMBLY_SPLIT) == 1
    ns = {'np': np, 'pd': pd, 'primary_outcome_df': frame.copy(), 'display': lambda *a, **k: None}
    for name in FRAME_NAMES:
        ns[name] = frame[['episode_id']].copy()
    exec(source_code.split(ASSEMBLY_SPLIT)[0], ns)
    return ns['analysis_df']


def assembly_state(ns):
    """Everything the X assembly learned from the labelled rows of one comparison."""
    imp = ns['imputation_df']
    return dict(feature_names=list(ns['feature_names']), numeric=list(ns['numeric_candidates']),
                medians={str(r.variable): float(r.median) for r in imp.itertuples()},
                categorical=list(ns['categorical_candidates']),
                mean=[float(x) for x in ns['scaler'].mean_], scale=[float(x) for x in ns['scaler'].scale_])


def _raw_column(rows, column):
    if column in rows.columns:
        return pd.to_numeric(rows[column], errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    zero = column.startswith(STRUCTURAL_PREFIXES) or column in {'preindex_survey_rows', 'preindex_survey_dates'}
    return pd.Series(0.0 if zero else np.nan, index=rows.index, dtype=float)


def replay_assembly(rows, state):
    """Apply a labelled comparison's imputation medians, missing indicators, dummy columns and scaler to any rows.
    Returns the scaled design matrix and the sorted list of source columns absent from rows."""
    numeric, categorical = set(state['numeric']), sorted(state['categorical'], key=len, reverse=True)
    columns, absent = {}, []
    for name in state['feature_names']:
        if name.endswith('__missing') and name[:-9] in numeric:
            base = name[:-9]
            columns[name] = _raw_column(rows, base).isna().astype(float)
            if base not in rows.columns:
                absent.append(base)
        elif name in numeric:
            columns[name] = _raw_column(rows, name).fillna(state['medians'][name])
            if name not in rows.columns:
                absent.append(name)
        else:
            prefix = next((c for c in categorical if name.startswith(c + '_')), None)
            assert prefix is not None, ('unmapped feature', name)
            s = rows[prefix].astype('string').fillna('Unknown') if prefix in rows.columns else \
                pd.Series('Unknown', index=rows.index, dtype='string')
            columns[name] = (s == name[len(prefix) + 1:]).astype(float)
    unscaled = pd.DataFrame(columns, index=rows.index)[state['feature_names']].to_numpy(float)
    x = ((unscaled - np.asarray(state['mean'])) / np.asarray(state['scale'])).astype(np.float32)
    return x, sorted(set(absent))


def harmonized_features(X, names, rows):
    """Drop the version-unstable columns (HARMONIZE_DROP) from the scaled design matrix X and append the union of the
    acute kidney injury and acute renal failure codes, computed from the row-wise frame rows.
    Record counts (RECORD_COUNT_MARK in the name) are dropped; their presence indicators stay."""
    keep = [i for i, n in enumerate(names) if not n.startswith(HARMONIZE_DROP)]

    def col(c):
        if c not in rows.columns:
            return np.zeros(len(rows))
        return pd.to_numeric(rows[c], errors='coerce').fillna(0).to_numpy(float)
    aki, arf = 'condition__Acute_kidney_injury__', 'condition__Acute_renal_failure__'
    count = col(aki + 'count_5y') + col(arf + 'count_5y')
    added = np.column_stack([np.maximum(col(aki + 'ever_preindex'), col(arf + 'ever_preindex')),
                             np.maximum(col(aki + 'recent_365d'), col(arf + 'recent_365d')), count,
                             np.log1p(np.clip(count, 0, None))])
    Z = np.hstack([np.asarray(X)[:, keep], added]).astype(np.float32)
    out = [names[i] for i in keep] + ['akiarf_ever_preindex', 'akiarf_recent_365d', 'akiarf_count_5y',
                                      'log1p_akiarf_count_5y']
    live = [j for j, n in enumerate(out) if RECORD_COUNT_MARK not in n]
    return Z[:, live], [out[j] for j in live]


def overlap_weight_feature(X, A, model):
    """Overlap weight of rows with design matrix X and arm A under a fitted propensity-score model (coefficients,
    intercept and probability clip of the labelled cohort's fit): 1 - e for the target arm, e for the comparator arm."""
    e = 1 / (1 + np.exp(-(np.asarray(X, float) @ np.asarray(model['coef'], float) + model['intercept'])))
    e = np.clip(e, *model['clip'])
    return np.where(np.asarray(A) == 1, 1 - e, e)


def design_censor_date(spine):
    """Unlabelled follow-up seen through the labelled design's data horizon: inside the index window the v8 data end
    applies (as for a labelled episode with the same index date); after the window the v9 data end applies."""
    index_date, censor = pd.to_datetime(spine.index_date), pd.to_datetime(spine.censor_date)
    cap = pd.Series(np.where(index_date <= INDEX_WINDOW[1], DATA_END_LABELLED, DATA_END_UNLABELLED), index=spine.index)
    return censor.where(censor <= cap, cap)


def post_index_weight_features(records, spine):
    """29 post-index weight and biomarker summaries inside follow-up. spine: episode_id, person_id, index_date,
    censor_date and w0_kg in output row order (censor_date = end of the row's follow-up); records: person_id, kind, d, v
    from the cohort code (kind: weight in kg, a biomarker of BIOMARKERS, visit_month or death). Weights relative to w0:
    number of days with a weight, first and last such day, minimum ratio and its day, last ratio overall, the last ratio
    inside each window of RATIO_BINS and after day 365; per biomarker the number of test days and the last value; then
    death in the window, number of months with a visit, the day of the last visit month, and the window."""
    spine = spine[['episode_id', 'person_id', 'index_date', 'censor_date', 'w0_kg']].copy()
    spine['index_date'], spine['censor_date'] = pd.to_datetime(spine.index_date), pd.to_datetime(spine.censor_date)
    r = records[['person_id', 'kind', 'd', 'v']].merge(spine, on='person_id', how='inner')
    r['day'] = (pd.to_datetime(r.d) - r.index_date).dt.days
    window = (r.censor_date - r.index_date).dt.days
    inside = r.loc[(r.day > 0) & (r.day <= window)]
    out = spine[['episode_id']].copy()
    w = inside.loc[inside.kind.eq('weight')].copy()
    w['ratio'] = w.v / w.w0_kg
    w = w.sort_values(['episode_id', 'day'], kind='mergesort')
    g = w.groupby('episode_id')
    out['n_weight_days'] = out.episode_id.map(g.day.nunique())
    out['first_weight_day'] = out.episode_id.map(g.day.min())
    out['last_weight_day'] = out.episode_id.map(g.day.max())
    out['min_weight_ratio'] = out.episode_id.map(g.ratio.min())
    lowest = w.sort_values(['episode_id', 'ratio', 'day'], kind='mergesort').drop_duplicates('episode_id')
    out['day_min_weight_ratio'] = out.episode_id.map(lowest.set_index('episode_id').day)
    out['last_weight_ratio'] = out.episode_id.map(g.ratio.last())
    for lo, hi in RATIO_BINS:
        b = w.loc[w.day.between(lo, hi)].groupby('episode_id').ratio.last()
        out['last_weight_ratio_day%d_%d' % (lo, hi)] = out.episode_id.map(b)
    out['last_weight_ratio_after_day365'] = out.episode_id.map(w.loc[w.day > 365].groupby('episode_id').ratio.last())
    for b in BIOMARKERS:
        x = inside.loc[inside.kind.eq(b)].sort_values(['episode_id', 'day'], kind='mergesort').groupby('episode_id')
        out['n_tests_' + b] = out.episode_id.map(x.day.nunique())
        out['last_' + b] = out.episode_id.map(x.v.last())
    out['death'] = out.episode_id.isin(inside.loc[inside.kind.eq('death'), 'episode_id']).astype(float)
    months = r.loc[r.kind.eq('visit_month') & (r.day > -31) & (r.day <= window)].groupby('episode_id').day
    out['n_visit_months'] = out.episode_id.map(months.nunique())
    out['last_visit_day'] = out.episode_id.map(months.max()).clip(lower=0)
    out['window'] = (spine.censor_date - spine.index_date).dt.days.to_numpy()
    out = out.drop(columns='episode_id').reset_index(drop=True)
    counts = [c for c in out.columns if c.startswith('n_')]
    out[counts] = out[counts].fillna(0)
    out = out.fillna(-1.0).astype(float)
    assert list(out.columns) == POST_NAMES
    return out


def person_folds(person_ids, seed=SEED, k=N_FOLDS):
    """Cross-fitting fold of every row; all rows of a person share a fold."""
    persons = np.unique(person_ids)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(persons[rng.permutation(len(persons))], np.arange(len(persons)) % k))
    return np.array([fold_of[p] for p in person_ids])


def display_count(n):
    """All of Us display rule: counts from 1 to 20 are not shown."""
    return '<=20' if 0 < int(n) <= 20 else str(int(n))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted
