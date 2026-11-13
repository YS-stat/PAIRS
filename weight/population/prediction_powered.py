"""Step 5: prediction-powered (PP) estimate of the 3-year absolute risk difference and the final tables.

For each comparison, the noPP estimate theta (labelled cohort) is corrected with two unlabelled sources
(the other eligible CDR v8 episodes; CDR v9 episodes), each transported to the labelled cohort per arm (transport.py,
with the surrogate-value guard), and two predictors (LightGBM and TabICL):

    theta_PP = theta - lambda' C,   C = sum over sources and arms of n_a * (labelled mean - weighted pool mean) of the
                                        control,

lambda is the variance-minimizing coefficient vector from the joint person-cluster covariance of the labelled influence
contributions and all controls. Confidence intervals are estimate +/- 1.96 standard errors, as for the noPP estimate.
A source is borrowed from only when its transport is valid in both arms (weighted classifier AUC <= VALID_AUC and
max |SMD| <= VALID_SMD on all predictor features); with no valid source the PP estimate is the noPP estimate.
Two variance conventions, on the same transports:
  fixed transport weights (main analysis): the transport weights are treated as fixed; the control is the prediction.
  honest transport weights (sensitivity analysis): the control is the prediction minus its weighted projection on the
      transport balance set, which accounts for the weights being estimated from the labelled balance-set means.

Outputs: results/pp.csv (both conventions), results/final_table.csv (main), results/final_table_honest.csv
(sensitivity), results/transport_diagnostics.csv, results/environment.json.
"""
import json
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import (ANALYSES, SURROGATE_VALUE_FEATURES, RESULTS_DIR, SEED, VALID_AUC, VALID_SMD, WORK_DIR)
from estimation_core import cluster_se
from features import display_count, holm
from transport import ess, guarded_transport, transport_seed, weighted_auc

MODELS = ('tabicl', 'lightgbm')
SOURCES = {1: 'cohort_unlabelled', 2: 'cdr_v9'}
Z95 = 1.96                     # normal quantile of the 95% intervals (the noPP summary uses the same value)
VARIANCES = {'fixed_transport_weights': False, 'honest_transport_weights': True}   # main, sensitivity


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def person_codes(x):
    try:
        return np.asarray(x).astype(np.int64)
    except (TypeError, ValueError):
        return np.asarray(x).astype(str)


def cluster_cov(D, person):
    """Person-cluster covariance of the columns of D: G/(G-1) * S'S of the centred person sums."""
    code, ids = pd.factorize(person, sort=True)
    S = np.column_stack([np.bincount(code, weights=D[:, j], minlength=len(ids)) for j in range(D.shape[1])])
    S -= S.mean(0)
    return S.T @ S * len(ids) / max(len(ids) - 1, 1)


def source_controls(d, F, G, source, names, transports=None, diagnose=True, honest=True):
    """Controls of one unlabelled source, both arms: labelled part (n x m), pool part, C (m), pool rows used, the
    transport diagnostics per arm and the transports used. transports: the transports returned by an earlier call on
    the same rows, reused instead of refitted (controls localized on the same data); diagnose=False skips the
    classifier diagnostics; honest=False treats the transport weights as fixed (no balance-set projection)."""
    n, m = F.shape
    lab = np.zeros((n, m))
    rows, parts, C, diagnostics, used = [], [], np.zeros(m), [], {}
    value_idx = np.array([i for i, nm in enumerate(names) if nm in SURROGATE_VALUE_FEATURES])
    for a in (1, 0):
        ia = d['A'] == a
        sel = np.flatnonzero((d['source_pool'] == source) & (d['A_pool'] == a))
        XL, XP = d['Z'][ia].astype(float), d['Z_pool'][sel].astype(float)
        PL, PP = d['person_id'][ia], d['person_pool'][sel]
        Fa, Ga, na = F[ia], G[sel], ia.sum()
        used[a] = guarded_transport(names, XL, XP, d['ow_feature'][ia], d['ow_feature_pool'][sel], PL, PP,
                                    transport_seed(a, source)) if transports is None else transports[a]
        BL, BP, (best, passed, ok, mu, sd), guarded = used[a]
        ok = ok if honest else np.zeros_like(ok)
        w = best['w']
        W = w.sum()
        mU = (w[:, None] * Ga).sum(0) / W
        ZsL, ZsP = (BL[:, ok] - mu[ok]) / sd[ok], (BP[:, ok] - mu[ok]) / sd[ok]
        X = np.column_stack([np.ones(len(w)), ZsP])
        sw = np.sqrt(w / W)
        beta = np.linalg.lstsq(X * sw[:, None], Ga * sw[:, None], rcond=None)[0]
        res = Ga - X @ beta
        lab[ia] = (Fa - Fa.mean(0)) - (ZsL - ZsL.mean(0)) @ beta[1:]
        parts.append(-na * (w / W)[:, None] * (res - (w[:, None] * res).sum(0) / W))
        zU = (w[:, None] * ZsP).sum(0) / W
        C += na * (Fa.mean(0) - mU - (ZsL.mean(0) - zU) @ beta[1:])
        rows.append(sel)
        if not diagnose:
            continue
        mean, sdev = XL.mean(0), XL.std(0)
        live = sdev > 1e-8
        smd = np.abs((w @ XP / W - mean)[live] / sdev[live])
        diagnostics.append(dict(
            source=SOURCES[source], arm=a, rows=display_count(len(sel)), ess=round(ess(w), 1), weighting=best['model'],
            clip=best['clip'], balance_gate_passed=passed,
            auc_unweighted=round(weighted_auc(XL, XP, np.ones(len(sel)), PL, PP, SEED + 3 * a + source), 4),
            auc_weighted=round(weighted_auc(XL, XP, w, PL, PP, SEED + 7 * a + source), 4),
            auc_surrogate_values_weighted=round(weighted_auc(XL[:, value_idx], XP[:, value_idx], w, PL, PP,
                                                        SEED + 5 * a + source), 4),
            max_abs_smd=round(float(smd.max()), 4), guard_features=' '.join(guarded)))
    for x in diagnostics:
        x['valid'] = all(y['auc_weighted'] <= VALID_AUC and y['max_abs_smd'] <= VALID_SMD for y in diagnostics)
    return dict(lab=lab, rows=np.concatenate(rows), part=np.vstack(parts), C=C), diagnostics, used


def pp_estimate(d, components, y, theta, return_influence=False):
    """Joint lambda over all controls, PP estimate and its person-cluster standard error; with return_influence also
    the corrected influence contributions (labelled rows, then pool rows) and their person codes."""
    n, m, K = len(y), components[0]['lab'].shape[1], len(components)
    n_pool = sum(len(c['rows']) for c in components)
    B = np.zeros((n + n_pool, m * K))
    persons, r = [d['person_id']], n
    for k, c in enumerate(components):
        B[:n, k * m:(k + 1) * m] = c['lab']
        B[r:r + len(c['rows']), k * m:(k + 1) * m] = c['part']
        persons.append(d['person_pool'][c['rows']])
        r += len(c['rows'])
    person = person_codes(np.concatenate(persons))
    y_all = np.r_[y, np.zeros(n_pool)]
    V = cluster_cov(np.column_stack([y_all, B]), person)
    lam = np.linalg.lstsq(V[1:, 1:], V[1:, 0], rcond=None)[0]
    corrected = y_all - B @ lam
    se = cluster_se(corrected, person)
    theta_pp = theta - lam @ np.concatenate([c['C'] for c in components])
    if return_influence:
        return theta_pp, float(se), corrected, person
    return theta_pp, float(se)


def run(comparison):
    t0 = time.time()
    d = dict(np.load(WORK_DIR / ('analysis_%s.npz' % comparison), allow_pickle=True))
    d['person_id'], d['person_pool'] = person_codes(d['person_id']), person_codes(d['person_pool'])
    names = [str(x) for x in d['z_names']]
    P = {m: np.load(WORK_DIR / ('predictions_%s_%s.npz' % (m, comparison))) for m in MODELS}
    F = np.column_stack([P[m]['oof'].astype(float) for m in MODELS])
    G = np.column_stack([P[m]['pool'].astype(float) for m in MODELS])
    y, theta, se0 = d['influence'].astype(float), float(d['theta'][0]), float(d['se'][0])
    transports, diagnostics, usable = {}, [], []
    for source in SOURCES:
        _, diag, transports[source] = source_controls(d, F, G, source, names)
        diagnostics += [dict(comparison=comparison, **x) for x in diag]
        if all(x['valid'] for x in diag):
            usable.append(source)
    out = []
    for variance, honest in VARIANCES.items():
        components = [source_controls(d, F, G, source, names, transports=transports[source], diagnose=False,
                                      honest=honest)[0] for source in usable]
        theta_pp, se_pp = pp_estimate(d, components, y, theta) if components else (theta, se0)
        shift_sd = np.sqrt(se0 ** 2 - se_pp ** 2) if se0 ** 2 - se_pp ** 2 > 1e-4 * se0 ** 2 else float('nan')
        out.append(dict(comparison=comparison, variance=variance, predictors='+'.join(MODELS),
                        valid=all(x['valid'] for x in diagnostics),
                        sources='+'.join(SOURCES[s] for s in usable) or 'none',
                        ARR_pct=100 * float(theta_pp), se_pct=100 * se_pp, lo_pct=100 * float(theta_pp - Z95 * se_pp),
                        hi_pct=100 * float(theta_pp + Z95 * se_pp), p=float(2 * norm.sf(abs(theta_pp / se_pp))),
                        narrowing_pct=100 * (1 - se_pp / se0), shift_se=float((theta_pp - theta) / se0),
                        shift_z=float((theta_pp - theta) / shift_sd)))
        log(comparison, variance, 'PP ARR %.4f (%.4f, %.4f), narrowing %.2f%%, shift %.3f SE' % (
            out[-1]['ARR_pct'], out[-1]['lo_pct'], out[-1]['hi_pct'], out[-1]['narrowing_pct'], out[-1]['shift_se']))
    log(comparison, 'done', round(time.time() - t0), 's')
    return out, diagnostics


def environment():
    versions = {'python': platform.python_version()}
    for mod in ('numpy', 'pandas', 'scipy', 'sklearn'):
        versions[mod] = __import__(mod).__version__
    return versions


def final_table(pp, nopp):
    table = []
    for _, r in pp.iterrows():
        q = nopp.loc[nopp.comparison.eq(r.comparison)].iloc[0]
        table.append(dict(comparison=r.comparison, variance=r.variance,
                          noPP='%.2f (%.2f, %.2f)' % (q.ARR_pct, q.lo_pct, q.hi_pct),
                          noPP_ci_width=round(q.hi_pct - q.lo_pct, 2),
                          PP='%.2f (%.2f, %.2f)' % (r.ARR_pct, r.lo_pct, r.hi_pct),
                          PP_ci_width=round(r.hi_pct - r.lo_pct, 2), ci_narrowing_pct=round(r.narrowing_pct, 1),
                          shift_se=round(r.shift_se, 2), noPP_p_holm=round(q.p_holm, 4), PP_p_holm=round(r.p_holm, 4),
                          valid=bool(r.valid), sources=r.sources))
    return pd.DataFrame(table)


if __name__ == '__main__':
    results, diagnostics = zip(*[run(c) for c in ANALYSES])
    pp = pd.DataFrame([r for res in results for r in res])
    pp['p_holm'] = pp.groupby('variance', group_keys=False).p.apply(lambda p: pd.Series(holm(p), index=p.index))
    pp.to_csv(RESULTS_DIR / 'pp.csv', index=False)
    pd.DataFrame([x for diag in diagnostics for x in diag]).to_csv(RESULTS_DIR / 'transport_diagnostics.csv',
                                                                   index=False)
    nopp = pd.read_csv(RESULTS_DIR / 'nopp.csv')
    main = final_table(pp[pp.variance.eq('fixed_transport_weights')], nopp)
    main.to_csv(RESULTS_DIR / 'final_table.csv', index=False)
    honest = final_table(pp[pp.variance.eq('honest_transport_weights')], nopp)
    honest.to_csv(RESULTS_DIR / 'final_table_honest.csv', index=False)
    (RESULTS_DIR / 'environment.json').write_text(json.dumps(dict(
        estimation=environment(), predictors='package versions are in predictor_r2_<model>.csv'), indent=1))
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(pd.concat([main, honest]).to_string(index=False))
