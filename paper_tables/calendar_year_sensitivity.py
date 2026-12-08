"""Sensitivity analysis: overlap weights post-stratified on the calendar year of initiation.

Calendar year enters the propensity score but is balanced only through the overlap weights, and its standardized mean
difference stays close to 0.10 in some comparisons. Here calendar year is balanced exactly: within each arm the overlap
weights are rescaled so that the weighted distribution of the index year equals the pooled overlap-weighted
distribution of both arms (years present in only one arm receive weight zero). The cohort-only estimate (weighted
Kaplan-Meier risk difference, influence contributions, person-clustered standard error) is recomputed with these
weights. The PP estimate uses the production prediction differences unchanged (same predictions, same transports, fixed
transport weights, the same usable sources) with the new influence contributions; the prediction differences do not
depend on the cohort weights, so no model is refitted.

Inputs: the row-level work files of the population pipeline of one outcome (WORK_DIR of <outcome>/population; they stay
on the Workbench). Output (aggregate only): results/calendar_year_sensitivity_<outcome>.csv, one row per comparison of
the main analysis. A check reproduces the published cohort-only and PP estimates before the year-stratified weights
are used.

Run from paper_tables/:  python3 -B calendar_year_sensitivity.py kidney | cvd | weight
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTCOME = sys.argv[1]
POP = HERE.parent / OUTCOME / 'population'
sys.path.insert(0, str(POP))
import prediction_powered as pp                                   # noqa: E402  production module, unchanged
from config import HORIZON_DAYS, WORK_DIR                         # noqa: E402
from estimation_core import cluster_se, km                        # noqa: E402


def year_stratified(w, A, year):
    """Overlap weights rescaled within each arm to the pooled weighted year distribution; share of weight dropped."""
    shared = [y for y in np.unique(year) if w[(A == 0) & (year == y)].sum() > 0 and w[(A == 1) & (year == y)].sum() > 0]
    keep = np.isin(year, shared)
    target = pd.Series(w[keep]).groupby(year[keep]).sum()
    target = target / target.sum()
    out = np.zeros_like(w)
    for a in (0, 1):
        m = keep & (A == a)
        arm = pd.Series(w[m]).groupby(year[m]).sum()
        arm = arm / arm.sum()
        out[m] = w[m] * (target / arm).reindex(year[m]).to_numpy()
    return out, float(w[~keep].sum() / w.sum())


def smd(x, A, w):
    mu = [np.average(x[A == k], weights=w[A == k]) for k in (0, 1)]
    var = [np.average((x[A == k] - mu[k]) ** 2, weights=w[A == k]) for k in (0, 1)]
    return float(abs(mu[1] - mu[0]) / np.sqrt((var[0] + var[1]) / 2))


def ess_ratio(w, A):
    return min(float(w[A == k].sum() ** 2 / (w[A == k] ** 2).sum() / (A == k).sum()) for k in (0, 1))


def main():
    published = pd.read_csv(POP / 'results' / 'pp.csv')
    published = published.loc[published.variance.eq('fixed_transport_weights')].set_index('comparison')
    rows = []
    for comparison in published.index:
        if OUTCOME == 'weight' and not comparison.endswith('ge15'):
            continue
        L = np.load(WORK_DIR / ('labelled_%s.npz' % comparison), allow_pickle=True)
        d = dict(np.load(WORK_DIR / ('analysis_%s.npz' % comparison), allow_pickle=True))
        A, w = L['A'].astype(int), L['overlap_weight'].astype(float)
        t, e, person = L['time_days'].astype(float), L['event'].astype(int), L['person_id']
        year = pd.to_datetime(L['index_date']).year.to_numpy()
        assert (d['A'] == A).all() and np.allclose(d['influence'], L['influence'])
        theta0, infl0 = km(t, e, A, w, HORIZON_DAYS)[:2]
        sign = 1.0 if abs(theta0 - float(L['theta'][0])) < 1e-10 else -1.0
        assert abs(sign * theta0 - float(L['theta'][0])) < 1e-10 and np.allclose(sign * infl0, L['influence'])
        w1, dropped = year_stratified(w, A, year)
        theta1, infl1 = km(t, e, A, w1, HORIZON_DAYS)[:2]
        theta1, infl1 = sign * theta1, sign * np.asarray(infl1)
        d['person_id'], d['person_pool'] = pp.person_codes(d['person_id']), pp.person_codes(d['person_pool'])
        names = [str(x) for x in d['z_names']]
        P = {m: np.load(WORK_DIR / ('predictions_%s_%s.npz' % (m, comparison))) for m in pp.MODELS}
        F = np.column_stack([P[m]['oof'].astype(float) for m in pp.MODELS])
        G = np.column_stack([P[m]['pool'].astype(float) for m in pp.MODELS])
        transports, usable = {}, []
        for source in pp.SOURCES:
            _, diag, transports[source] = pp.source_controls(d, F, G, source, names)
            if all(x['valid'] for x in diag):
                usable.append(source)
        comps = [pp.source_controls(d, F, G, s, names, transports=transports[s], diagnose=False, honest=False)[0]
                 for s in usable]
        res = dict(outcome=OUTCOME, comparison=comparison, sources=len(usable),
                   year_smd_overlap=smd(year.astype(float), A, w), year_smd_stratified=smd(year.astype(float), A, w1),
                   weight_dropped_pct=100 * dropped, ess_ratio_overlap=ess_ratio(w, A), ess_ratio_stratified=ess_ratio(w1, A))
        for tag, theta, infl in (('main', float(L['theta'][0]), np.asarray(L['influence'], float)),
                                 ('year', theta1, infl1)):
            se = cluster_se(infl, person)
            tpp, spp = pp.pp_estimate(d, comps, infl, theta) if comps else (theta, se)
            res.update({'%s_cohort' % tag: 100 * theta, '%s_cohort_lo' % tag: 100 * (theta - 1.96 * se),
                        '%s_cohort_hi' % tag: 100 * (theta + 1.96 * se), '%s_pp' % tag: 100 * float(tpp),
                        '%s_pp_lo' % tag: 100 * float(tpp - 1.96 * spp), '%s_pp_hi' % tag: 100 * float(tpp + 1.96 * spp),
                        '%s_narrowing_pct' % tag: 100 * (1 - spp / se)})
        res['check_published_pp_diff'] = abs(res['main_pp'] - float(published.loc[comparison, 'ARR_pct']))
        rows.append(res)
        print(comparison, 'cohort %.2f -> %.2f | PP %.2f -> %.2f | year SMD %.3f -> %.3f | check %.1e' % (
            res['main_cohort'], res['year_cohort'], res['main_pp'], res['year_pp'], res['year_smd_overlap'],
            res['year_smd_stratified'], res['check_published_pp_diff']), flush=True)
    (HERE / 'results').mkdir(exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(HERE / 'results' / ('calendar_year_sensitivity_%s.csv' % OUTCOME), index=False)


if __name__ == '__main__':
    main()
