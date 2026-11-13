"""Analysis features shared by the pipeline steps.

- comparison_assembly_source / assemble_rows / assembly_state / replay_assembly: the propensity-score design matrix
  (X assembly of the cohort code) for one comparison, and its replay on new rows with the labelled cohort's fitted
  imputation medians, dummy columns and scaler.
- harmonized_features: predictor and transport features with one meaning in both CDR versions.
- overlap_weight_feature: overlap weight of any row from the labelled cohort's propensity-score model.
- design_censor_date / post_index_egfr_features: the 21 post-index eGFR summaries inside the design follow-up.
- person_folds: cross-fitting folds by person.
- display_count / holm: All of Us count display rule and Holm-adjusted p-values.
"""
import numpy as np
import pandas as pd

from config import (DATA_END_LABELLED, DATA_END_UNLABELLED, EGFR_NAMES, FRAME_NAMES, HARMONIZE_DROP, INDEX_WINDOW,
                    N_FOLDS, SEED, STRUCTURAL_PREFIXES)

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
    acute kidney injury and acute renal failure codes, computed from the row-wise frame rows."""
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
    return (np.hstack([np.asarray(X)[:, keep], added]).astype(np.float32),
            [names[i] for i in keep] + ['akiarf_ever_preindex', 'akiarf_recent_365d', 'akiarf_count_5y',
                                        'log1p_akiarf_count_5y'])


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


def post_index_egfr_features(followup, spine):
    """21 post-index eGFR summaries inside follow-up. spine: episode_id, index_date, censor_date in output row order
    (censor_date = end of the row's follow-up); followup: episode_id, measurement_date, egfr, baseline_egfr. Only
    measurements up to censor_date are used. First and last values use the mean of the measurements on the first and
    last measurement day, so the result does not depend on the order in which same-day measurements arrive."""
    lab = followup[['episode_id', 'measurement_date', 'egfr', 'baseline_egfr']].copy()
    lab = lab.loc[lab.episode_id.isin(spine.episode_id)]
    index = spine.drop_duplicates('episode_id').set_index('episode_id')[['index_date', 'censor_date']]
    lab = lab.join(index, on='episode_id')
    lab = lab.loc[pd.to_datetime(lab.measurement_date) <= pd.to_datetime(lab.censor_date)]
    lab['day'] = (pd.to_datetime(lab.measurement_date) - pd.to_datetime(lab.index_date)).dt.days
    lab['ratio'] = lab.egfr / lab.baseline_egfr
    lab['low'] = (lab.egfr <= 0.60 * lab.baseline_egfr).astype(int)
    lab['lt15'] = (lab.egfr < 15).astype(int)
    lab = lab.sort_values(['episode_id', 'day', 'egfr'], kind='mergesort')
    g = lab.groupby('episode_id')
    daily = lab.groupby(['episode_id', 'day'])[['egfr', 'ratio']].mean().groupby(level=0)   # same-day values averaged
    F = pd.DataFrame({
        'n_egfr': g.size(), 'n_dates': g.day.nunique(), 'egfr_min': g.egfr.min(), 'egfr_med': g.egfr.median(),
        'egfr_last': daily.egfr.last(), 'egfr_first': daily.egfr.first(), 'ratio_min': g.ratio.min(),
        'ratio_med': g.ratio.median(), 'ratio_last': daily.ratio.last(), 'any_low': g.low.max(),
        'any_lt15': g.lt15.max(),
        'n_low': g.low.sum(), 'frac_low': g.low.mean(), 'first_day': g.day.min(), 'last_day': g.day.max(),
        'ratio_2nd': g.ratio.apply(lambda s: np.sort(s.to_numpy())[1] if len(s) > 1 else np.nan)})
    low_days = lab.loc[lab.low.eq(1)].groupby('episode_id').day
    F['first_low_day'] = low_days.min()
    F['last_low_day'] = low_days.max()
    F['span'] = F.last_day - F.first_day
    out = spine[['episode_id']].join(F, on='episode_id').drop(columns='episode_id')
    index_date = spine.episode_id.map(index.index_date)
    censor = spine.episode_id.map(index.censor_date)
    out['window'] = (pd.to_datetime(censor) - pd.to_datetime(index_date)).dt.days.to_numpy()
    out['has_egfr'] = out.n_egfr.notna().astype(int)
    out = out.fillna(-1.0)
    assert list(out.columns) == EGFR_NAMES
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
