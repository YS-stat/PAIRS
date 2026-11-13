"""Step 5: what the BMI-localized PP estimates change for a treatment recommendation (main coordinate).

A. BMI groups: the five quintiles of the main localization coordinate (the quintile indicators are in the balance set
   of the coordinate's transport). In each group: the comparator and target probabilities of reaching the weight-loss
   target by day 365, their ratio, noPP and PP differences (target minus comparator) with 95% CI, the number needed to
   treat for one more person to reach the target within a year (NNT = 100 / difference in percentage points; its 95%
   CI is 100 / the limits when the interval excludes 0), CI narrowing and the precision gain expressed as additional
   labelled patients ((SE_noPP / SE_PP)^2 - 1).
B. Recommendation certainty: the local difference on a grid of 81 anchors (percentiles 10..90 of the coordinate, the
   main bandwidth, inside the design-gated range), interpolated to every labelled episode by its coordinate value
   (outside the grid the end values are used). For two benefit thresholds, a 1-year NNT below 20 and below 10
   (difference above 5 and 10 percentage points), the share of episodes whose lower 95% limit exceeds the threshold (a
   benefit that can be stated with confidence), noPP and PP, and the shares where only one of them is conclusive.
Pointwise intervals, highly correlated across anchors and episodes; thresholds are illustrative, not clinical
guidelines; the estimates are localized effects among episodes with a similar baseline BMI, not person-specific
effects. PP: both variance conventions (fixed transport weights main, honest transport weights sensitivity).
Outputs: results/risk_groups.csv, results/decision_grid.csv, results/decision_summary.csv.
"""
import time

import numpy as np
import pandas as pd

from disclosure import AOU_SMALL_MAX, assert_aou_safe
from local_estimation import load, localized_controls, population_inputs, weighted_effect, weighted_log_rr
from prediction_powered_local import PP_LABELS, localized_pp
from protocol import PROGNOSIS_BINS, RESULTS_DIR
from transports import with_coordinate

from config import ANALYSES as COMPARISONS, WORK_DIR as POPULATION_WORK  # noqa: E402  (weight/population)
from prediction_powered import MODELS, VARIANCES, Z95, person_codes  # noqa: E402

COORDINATE = 'bmi'
GRID = [round(q, 2) for q in np.arange(0.10, 0.9001, 0.01)]
THRESHOLDS_PP = (5.0, 10.0)              # benefit thresholds in percentage points (1-year NNT < 20, < 10)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def nnt(effect, lo, hi):
    """NNT over the 1-year horizon and its 95% CI (defined only when the interval of the difference excludes 0)."""
    point = 100.0 / effect if effect > 0 else np.nan
    return point, (100.0 / hi if lo > 0 else np.nan), (100.0 / lo if lo > 0 else np.nan)


def estimates(prefix, theta, se, theta0, se0):
    eff, lo, hi = 100 * theta, 100 * (theta - Z95 * se), 100 * (theta + Z95 * se)
    n, n_lo, n_hi = nnt(eff, lo, hi)
    out = {prefix + 'effect_pp': eff, prefix + 'lo_pp': lo, prefix + 'hi_pp': hi, prefix + 'NNT': n,
           prefix + 'NNT_lo': n_lo, prefix + 'NNT_hi': n_hi}
    if prefix:
        out.update({prefix + 'ci_narrowing_pct': 100 * (1 - se / se0), prefix + 'shift_se': (theta - theta0) / se0,
                    prefix + 'labelled_patients_gain_pct': 100 * ((se0 / se) ** 2 - 1)})
    return out


def localized(label, v, v_pool, inputs, rows=None):
    """noPP and PP (both variance conventions) of one localized target with weights v (labelled) / v_pool. rows: the
    labelled rows of a hard group (zero weight elsewhere); the noPP estimate is computed on them and its influence
    contributions embedded in the whole cohort (estimation_core.km needs positive weights on event rows)."""
    t, e, A, person, w, W, F, G, w_pool, A_pool, DL, names_local, records = inputs
    sel = np.arange(len(A)) if rows is None else np.flatnonzero(rows)
    res, fit = weighted_effect(t[sel], e[sel], A[sel], person[sel], v[sel])
    if fit is None:
        return dict(label, status=res['status'])
    row = dict(label, status='OK', control_risk=res['control_risk'], treatment_risk=res['treatment_risk'],
               **estimates('', fit['theta'], fit['se'], fit['theta'], fit['se']))
    row.update({k: v_ for k, v_ in weighted_log_rr(t[sel], e[sel], A[sel], person[sel], v[sel]).items()
                if k.startswith('local_RR')})
    y = np.zeros(len(A))
    y[sel] = fit['infl']
    V = {a: float(v[A == a].sum()) for a in (1, 0)}
    Fl, Gl = localized_controls(F, w, v, A, W, V), localized_controls(G, w_pool, v_pool, A_pool, W, V)
    for variance, honest in VARIANCES.items():
        rr = localized_pp(DL, names_local, Fl, Gl, y, fit['theta'], fit['se'], records, 'risk_localized', COORDINATE,
                          honest)
        row.update(estimates(PP_LABELS[variance] + '_', rr['theta'], rr['se'], fit['theta'], fit['se']))
        row[PP_LABELS[variance] + '_sources'] = rr['sources']
    return row


def run(comparison):
    t0 = time.time()
    L, D = population_inputs(comparison)
    D['person_id'], D['person_pool'] = person_codes(D['person_id']), person_codes(D['person_pool'])
    names = [str(x) for x in D['z_names']]
    P = {m: np.load(POPULATION_WORK / ('predictions_%s_%s.npz' % (m, comparison))) for m in MODELS}
    F = np.column_stack([P[m]['oof'].astype(float) for m in MODELS])
    G = np.column_stack([P[m]['pool'].astype(float) for m in MODELS])
    t, e = L['time_days'].astype(float), L['event'].astype(int)
    A, A_pool, person = D['A'].astype(int), D['A_pool'].astype(int), L['person_id'].astype(np.int64)
    w, w_pool = L['overlap_weight'].astype(float), D['ow_feature_pool'].astype(float)
    W = {a: float(w[A == a].sum()) for a in (1, 0)}
    local = load('local_%s.pkl' % comparison)
    z, z_pool = local['coordinates'][COORDINATE]['z'], local['coordinates'][COORDINATE]['z_pool']
    main = [r for r in local['local'] if r['coordinate'] == COORDINATE and r['bandwidth_role'] == 'main']
    T = load('transports_%s.pkl' % comparison)
    DL, names_local = with_coordinate(D, names, z, z_pool)
    assert names_local == T['names_local'][COORDINATE]
    inputs = (t, e, A, person, w, W, F, G, w_pool, A_pool, DL, names_local, T['records'])
    # A. risk quintiles: the cut points of the transport balance set
    qs = np.unique(np.quantile(z, np.linspace(0, 1, PROGNOSIS_BINS + 1)[1:-1]))
    group, group_pool = np.digitize(z, qs), np.digitize(z_pool, qs)
    groups = []
    for g in range(len(qs) + 1):
        ev = [int(e[(group == g) & (A == a)].sum()) for a in (1, 0)]
        row = localized(dict(comparison=comparison, risk_group='Q%d' % (g + 1)), w * (group == g),
                        w_pool * (group_pool == g), inputs, rows=group == g)
        if min(ev) <= AOU_SMALL_MAX:
            row.update(control_risk=np.nan, treatment_risk=np.nan)
        groups.append(row)
    # B. recommendation certainty on a grid, interpolated to every labelled episode
    grid = []
    if main:
        h = main[0]['h']
        anchors = np.quantile(z, GRID)
        for q, zq in zip(GRID, anchors):
            k, k_pool = np.exp(-0.5 * ((z - zq) / h) ** 2), np.exp(-0.5 * ((z_pool - zq) / h) ** 2)
            grid.append(localized(dict(comparison=comparison, quantile=q, anchor_z=float(zq), h=h), w * k,
                                  w_pool * k_pool, inputs))
    summary = []
    ok = [r for r in grid if r['status'] == 'OK']
    if len(ok) == len(GRID):
        az = np.array([r['anchor_z'] for r in ok])
        lower = {est: np.interp(z, az, [r[pre + 'lo_pp'] for r in ok])
                 for est, pre in [('noPP', '')] + [(lab, lab + '_') for lab in PP_LABELS.values()]}
        for threshold in THRESHOLDS_PP:
            confident = {est: lo > threshold for est, lo in lower.items()}
            for est in confident:
                row = dict(comparison=comparison, threshold_pp=threshold, estimate=est,
                           confident_benefit_pct=100 * confident[est].mean())
                if est != 'noPP':
                    row.update(only_PP_confident_pct=100 * (confident[est] & ~confident['noPP']).mean(),
                               only_noPP_confident_pct=100 * (confident['noPP'] & ~confident[est]).mean())
                for col, mask in (('confident_benefit_pct', confident[est]),
                                  ('only_PP_confident_pct', confident[est] & ~confident['noPP']),
                                  ('only_noPP_confident_pct', confident['noPP'] & ~confident[est])):
                    m = int(mask.sum())
                    if col in row and (1 <= m <= AOU_SMALL_MAX or 1 <= len(mask) - m <= AOU_SMALL_MAX):
                        row[col] = np.nan          # a share that would reveal 1..20 episodes is not shown
                summary.append(row)
    log(comparison, 'risk groups', len(groups), 'grid', len(grid), round(time.time() - t0), 's')
    return groups, grid, summary


if __name__ == '__main__':
    out = [run(c) for c in COMPARISONS]
    groups = pd.DataFrame([r for o in out for r in o[0]])
    grid = pd.DataFrame([r for o in out for r in o[1]])
    summary = pd.DataFrame([r for o in out for r in o[2]])
    assert_aou_safe(groups, 'risk_groups').to_csv(RESULTS_DIR / 'risk_groups.csv', index=False)
    assert_aou_safe(grid, 'decision_grid').to_csv(RESULTS_DIR / 'decision_grid.csv', index=False)
    assert_aou_safe(summary, 'decision_summary').to_csv(RESULTS_DIR / 'decision_summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(summary.round(1).to_string(index=False))
    log('decision_support done')
