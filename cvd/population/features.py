"""Analysis features shared by the pipeline steps.

- comparison_assembly_source / assemble_rows / assembly_state / replay_assembly: the propensity-score design matrix
  (X assembly of the cohort code) for one comparison, and its replay on new rows with the labelled cohort's fitted
  imputation medians, dummy columns and scaler.
- harmonized_features: predictor and transport features with one meaning in both CDR versions.
- overlap_weight_feature: overlap weight of any row from the labelled cohort's propensity-score model.
- design_censor_date / post_index_cvd_features: the 36 post-index cardiovascular summaries inside the design follow-up.
- person_folds: cross-fitting folds by person.
- display_count / holm: All of Us count display rule and Holm-adjusted p-values.
"""
import numpy as np
import pandas as pd

from config import (DATA_END_LABELLED, DATA_END_UNLABELLED, FRAME_NAMES, HARMONIZE_DROP, INDEX_WINDOW,
                    ACUTE_CODE_LABELS, BIOMARKERS, N_FOLDS, POST_EVENT_KINDS, POST_NAMES, SEED, STRUCTURAL_PREFIXES)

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


BIOMARKER_GROUPS = {'troponin i': 'troponin', 'troponin t': 'troponin', 'natriuretic peptide b': 'natriuretic',
                    'natriuretic peptide.b prohormone n-terminal': 'natriuretic', 'creatine kinase.mb': 'ckmb'}


def biomarker_log2_ratio(rows):
    """log2 of each cardiac biomarker result over its upper reference limit: range_high when recorded, else a standard
    limit by analyte and unit (troponin I 0.04 ng/mL or 26 ng/L and troponin T 0.03 ng/mL or 14 ng/L, high-sensitivity
    assays recognised by unit or value; BNP 100 pg/mL; NT-proBNP 300 pg/mL; CK-MB 5 ng/mL, 2.5 % or 25 U/L)."""
    a, u = rows.kind, rows.unit.fillna('')
    v, rh = rows.v.astype(float).to_numpy(), rows.rh.astype(float).fillna(0).to_numpy()
    per_litre = u.str.contains('nanogram per liter|pg/ml|picogram').to_numpy()
    tni, tnt = a.eq('troponin i').to_numpy(), a.eq('troponin t').to_numpy()
    nt = a.eq('natriuretic peptide.b prohormone n-terminal').to_numpy()
    limit = np.select([tni & (per_litre | (v >= 10)), tni, tnt & (per_litre | (v >= 5)), tnt,
                       a.eq('natriuretic peptide b').to_numpy(), nt & u.str.contains('nanogram per milliliter').to_numpy(),
                       nt, u.str.contains('percent').to_numpy(), u.str.contains('iu|unit').to_numpy()],
                      [26.0, 0.04, 14.0, 0.03, 100.0, 0.3, 300.0, 2.5, 25.0], default=5.0)
    return np.log2(np.clip(v, 1e-6, None) / np.where(rh > 0, rh, limit))


def post_index_cvd_features(records, spine):
    """36 post-index cardiovascular summaries inside follow-up. spine: episode_id, person_id, index_date, censor_date in
    output row order (censor_date = end of the row's follow-up); records: person_id, kind, d, v, rh, unit from the cohort
    code. Per kind of POST_EVENT_KINDS (MACE4-component codes in any setting, acute visits, revascularization): number of
    distinct days and first day after the index date up to censor_date; the same for MACE4-component codes recorded on
    the start day of an acute visit (ACUTE_CODE_LABELS). Per biomarker group (troponin, natriuretic
    peptides, CK-MB): test days, maximum log2 ratio to the upper reference limit, days above the limit and the first such
    day. Then death in the window, number of months with a visit, the day of the last visit month, and the window."""
    spine = spine[['episode_id', 'person_id', 'index_date', 'censor_date']].copy()
    spine['index_date'], spine['censor_date'] = pd.to_datetime(spine.index_date), pd.to_datetime(spine.censor_date)
    r = records[['person_id', 'kind', 'd', 'v', 'rh', 'unit']].merge(spine, on='person_id', how='inner')
    r['day'] = (pd.to_datetime(r.d) - r.index_date).dt.days
    window = (r.censor_date - r.index_date).dt.days
    inside = r.loc[(r.day > 0) & (r.day <= window)]
    out = spine[['episode_id']].copy()
    for kind in POST_EVENT_KINDS:
        out['n_' + kind] = out.episode_id.map(inside.loc[inside.kind.eq(kind)].groupby('episode_id').day.nunique())
    for kind in POST_EVENT_KINDS:
        out['first_' + kind] = out.episode_id.map(inside.loc[inside.kind.eq(kind)].groupby('episode_id').day.min())
    acute_days = inside.loc[inside.kind.eq('acute_visit'), ['episode_id', 'day']].drop_duplicates()
    acute_codes = inside.loc[inside.kind.str.startswith('code_'), ['episode_id', 'kind', 'day']].merge(acute_days)
    for label in ACUTE_CODE_LABELS:
        g = acute_codes.loc[acute_codes.kind.eq('code_' + label)].groupby('episode_id').day
        out['n_acute_code_' + label] = out.episode_id.map(g.nunique())
        out['first_acute_code_' + label] = out.episode_id.map(g.min())
    bio = inside.loc[inside.kind.isin(list(BIOMARKER_GROUPS))].copy()
    bio['group'], bio['ratio'] = bio.kind.map(BIOMARKER_GROUPS), biomarker_log2_ratio(bio)
    for b in BIOMARKERS:
        g = bio.loc[bio.group.eq(b)]
        high = g.loc[g.ratio > 0].groupby('episode_id').day
        out['n_tests_' + b] = out.episode_id.map(g.groupby('episode_id').day.nunique())
        out['max_log2_ratio_' + b] = out.episode_id.map(g.groupby('episode_id').ratio.max()).fillna(-20.0)
        out['n_high_' + b] = out.episode_id.map(high.nunique())
        out['first_high_' + b] = out.episode_id.map(high.min())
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
