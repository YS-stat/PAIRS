"""Step 1: subgroup levels of the 12 analyses (comparison x weight-loss target), noPP.

For every level of the five primary modifiers and of the five-level race/ethnicity sensitivity analysis, the cohort
code's design (X assembly and propensity score with the cohort code's penalty: the smallest C whose overlap weights
pass the balance gate) is refitted inside the level of the labelled cohort, and the overlap-weighted difference in
the probability of reaching the weight-loss target by day 365 and its influence contributions are estimated. A level
is estimated only with more than 20 persons in each arm; a level whose refitted design fails the balance/ESS gate is
kept as a diagnostic. The unlabelled rows of the same level are recorded for the PP step (prediction_powered_local.py).
Check: the whole labelled cohort, refitted the same way, reproduces the population noPP estimate.
Outputs: WORK_DIR/levels_<comparison>.pkl (row level), results/flow.csv.
"""
import time

import numpy as np
import pandas as pd

from disclosure import aou_counts, assert_aou_safe, disclosure_group
from local_estimation import cohort_table, fit_design, level_key, population_inputs, save, weighted_effect
from modifiers import modifier_levels
from protocol import (AOU_SMALL_MAX, MIN_ARM_ROWS_FOR_PS, MODIFIER_SOURCE_COLUMNS, MODIFIERS, RACE5, RESULTS_DIR,
                      outcome_of, pair_of)

from config import ANALYSES as COMPARISONS  # noqa: E402  (weight/population)

SOURCE_NAMES = {1: 'cohort_unlabelled', 2: 'cdr_v9'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def planned_levels():
    """(family, modifier, level, role) of every planned level."""
    out = []
    for m in MODIFIERS:
        out += [('primary', m['name'], m['reference'], 'reference'),
                ('primary', m['name'], m['designated'], 'designated')]
    out += [('race_sensitivity', RACE5['name'], lv, 'reference' if lv == RACE5['reference'] else 'level')
            for lv in RACE5['levels']]
    return out


def pool_frames(comparison, labelled_table, unlabelled_table, D, n_s1):
    """Raw cohort rows of the unlabelled pool in pool order: the other eligible CDR v8 episodes (labelled run's
    table), then CDR v9 rows (unlabelled run's table)."""
    ids = (D['episode_pool'][:n_s1], D['episode_pool'][n_s1:])
    raw = []
    for table, part in zip((labelled_table, unlabelled_table), ids):
        t = table.loc[table.pair_id.eq(pair_of(comparison)) & table.episode_id.isin(part)]
        assert t.episode_id.is_unique and len(t) == len(part)
        raw.append(t.set_index('episode_id').loc[part].reset_index())
    return pd.concat(raw, ignore_index=True)


def build(comparison, labelled_table, unlabelled_table):
    t0 = time.time()
    L, D = population_inputs(comparison)
    lt = labelled_table.loc[labelled_table.pair_id.eq(pair_of(comparison))]
    bx = lt.set_index('episode_id').loc[L['episode_id']].reset_index()          # the labelled rows, analysis order
    assert all(c in bx.columns for c in MODIFIER_SOURCE_COLUMNS)
    person, A = L['person_id'].astype(np.int64), L['A'].astype(int)
    # check: the refitted design of the whole labelled cohort reproduces the population analysis
    ns, gate, _, X, _ = fit_design(bx, comparison)
    a = ns['analysis_df']
    time_col, event_col = 'time_days_' + outcome_of(comparison), 'event_' + outcome_of(comparison)
    _, fit = weighted_effect(a[time_col], a[event_col], a.A, person, a.overlap_weight)
    qa = dict(comparison=comparison, order_equal=bool((a.episode_id.to_numpy() == L['episode_id']).all()),
              X_maxdiff=float(np.abs(X - L['X_ps']).max()),
              overlap_weight_maxdiff=float(np.abs(a.overlap_weight.to_numpy(float) - L['overlap_weight']).max()),
              influence_maxdiff=float(np.abs(fit['infl'] - L['influence']).max()),
              theta_diff=abs(fit['theta'] - float(L['theta'][0])), selected_C=gate['selected_C'])
    assert qa['order_equal'] and qa['X_maxdiff'] < 1e-5 and qa['influence_maxdiff'] < 1e-10, qa
    log(comparison, 'whole cohort refit reproduces the population analysis', qa)
    # unlabelled pool, raw rows in pool order
    n_s1 = int((D['source_pool'] == 1).sum())
    assert (D['source_pool'][:n_s1] == 1).all() and (D['source_pool'][n_s1:] == 2).all()
    pool_raw = pool_frames(comparison, labelled_table, unlabelled_table, D, n_s1)
    levels, flow = [], []
    labels, pool_labels = {}, {}
    for family, mname, level, role in planned_levels():
        if mname not in labels:
            labels[mname] = modifier_levels(bx, mname)
            pool_labels[mname] = modifier_levels(pool_raw, mname, strict=False)
            miss = labels[mname].isna().to_numpy()
            flow.append(dict(comparison=comparison, modifier=mname, level='EXCLUDED_UNKNOWN',
                             persons=len(np.unique(person[miss])), n_A1=int(((A == 1) & miss).sum()),
                             n_A0=int(((A == 0) & miss).sum()), events_A1=int(L['event'][(A == 1) & miss].sum()),
                             events_A0=int(L['event'][(A == 0) & miss].sum())))
        sel = np.flatnonzero(labels[mname].eq(level).to_numpy())
        psel = np.flatnonzero(pool_labels[mname].eq(level).to_numpy())
        src, arm_pool = D['source_pool'][psel], D['A_pool'][psel]
        pool_counts = {'pool_%s_A%d' % (SOURCE_NAMES[s], arm): int(((src == s) & (arm_pool == arm)).sum())
                       for s in SOURCE_NAMES for arm in (1, 0)}
        flow.append(dict(comparison=comparison, modifier=mname, level=level, persons=len(np.unique(person[sel])),
                         n_A1=int((A[sel] == 1).sum()), n_A0=int((A[sel] == 0).sum()),
                         events_A1=int(L['event'][sel][A[sel] == 1].sum()),
                         events_A0=int(L['event'][sel][A[sel] == 0].sum()), **pool_counts))
        row = dict(comparison=comparison, family=family, modifier=mname, level=level, role=role,
                   key=level_key(mname, level))
        pA = [len(np.unique(person[sel][A[sel] == arm])) for arm in (1, 0)]
        nA = [int((A[sel] == arm).sum()) for arm in (1, 0)]
        if min(pA) <= AOU_SMALL_MAX:
            row['status'] = 'LEVEL_TOO_SMALL_AOU_POLICY'
        elif min(nA) < MIN_ARM_ROWS_FOR_PS:
            row['status'] = 'LEVEL_TOO_SMALL'
        else:
            ns, gate, _, _, _ = fit_design(bx.iloc[sel].copy(), comparison)
            a = ns['analysis_df']
            assert (a.episode_id.to_numpy() == L['episode_id'][sel]).all()
            v = a.overlap_weight.to_numpy(float)
            res, fit = weighted_effect(a[time_col], a[event_col], a.A, person[sel], v)
            row.update(gate)
            row.update(res)
            if res['status'] == 'OK' and not gate['gate_passed']:
                row['status'] = 'DESIGN_FAIL'
            if fit is not None:
                row.update(lab_index=sel, v=v, infl=fit['infl'], person=person[sel], theta=fit['theta'],
                           se=fit['se'], pool_index=psel)
        levels.append(row)
    save(dict(levels=levels, qa=qa), 'levels_%s.pkl' % comparison)
    status = pd.Series([r['status'] for r in levels]).value_counts().to_dict()
    log(comparison, 'levels', len(levels), status, round(time.time() - t0), 's')
    return flow, qa


if __name__ == '__main__':
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    labelled_table, unlabelled_table = cohort_table('labelled'), cohort_table('unlabelled')
    assert all(c in unlabelled_table.columns for c in MODIFIER_SOURCE_COLUMNS)
    flow, qa = [], []
    for c in COMPARISONS:
        f, q = build(c, labelled_table, unlabelled_table)
        flow += f
        qa.append(q)
    flow = pd.DataFrame(flow)
    flow['disclosure_group'] = flow.modifier.map(disclosure_group)
    safe = assert_aou_safe(aou_counts(flow, ['comparison', 'disclosure_group']).drop(columns=['disclosure_group']),
                           'flow')
    safe.to_csv(RESULTS_DIR / 'flow.csv', index=False)
    pd.DataFrame(qa).to_csv(RESULTS_DIR / 'qa_whole_cohort_refit.csv', index=False)
    log('subgroup_levels done')
