"""Step 2: risk-localized ("individual") analysis of the three comparisons, noPP.

Main coordinate: every labelled and unlabelled episode is placed on a one-dimensional prognostic coordinate, the
CKD Prognosis Consortium 3-year risk of a 40% or greater eGFR decline or kidney failure for people with diabetes
(published model 2, ckdpc.py), computed from baseline data without any outcome of this study. Sensitivity coordinates
(outcome-free): the first principal component of the standardized baseline design matrix and a one-dimensional t-SNE
embedding (protocol.py).
For every coordinate, the Gaussian bandwidth is chosen by design gates only (protocol.py: local ESS as a fraction of
the whole-cohort ESS, weight share, prognostic-score balance, mean covariate balance), before any local effect is
computed. The local effect at each of nine quantile anchors is the overlap-weighted 3-year risk difference in the
kernel-smoothed neighbourhood (weights = overlap weight x kernel), with the local comparator risk
and the local risk ratio. It is a localized treatment effect among episodes with a similar coordinate (for the main
coordinate: a similar baseline prognosis), not a person-specific effect and not a treatment rule.
Coordinate diagnostics, on the comparator rows with a full potential follow-up: discrimination of the 3-year event,
calibration by decile, rank correlation with the index year, share of late-index rows by decile.
Outputs: WORK_DIR/local_<comparison>.pkl (row level), results/coordinate.csv, results/bandwidth.csv,
results/coordinate_calibration.csv, results/ckdpc_inputs.csv (sources and prevalence of the equation's inputs).
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ckdpc import Coordinate
from disclosure import aou_counts, assert_aou_safe
from local_estimation import (NC, cohort_table, coordinate_core, latent_coordinates, population_inputs, save,
                              weighted_effect, weighted_log_rr)
from protocol import (ANCHOR_QUANTILES, BANDWIDTH_GRID, COORDINATES, LOCAL_MAX_MEAN_SMD, LOCAL_MAX_PROGNOSTIC_SMD,
                      LOCAL_MAX_SHARE, LOCAL_MIN_ESS_FRACTION, RESULTS_DIR)

from config import COMPARISONS, DATA_END_LABELLED, HORIZON_DAYS, WORK_DIR as POPULATION_WORK  # noqa: E402


def choose_bandwidth(X, A, w, u, prognostic, names):
    """Smallest bandwidth of BANDWIDTH_GRID passing the design gates of protocol.py at the nine anchors of coordinate u
    (weights = overlap weight x Gaussian kernel; no outcome is used). Returns (h or None, anchors, audit rows)."""
    anchors = np.quantile(u, np.arange(.1, 1, .1))
    whole = {a: NC.ess(w[A == a]) for a in (0, 1)}
    audit = []
    for h in BANDWIDTH_GRID:
        rows = []
        for v in anchors:
            k = w * np.exp(-.5 * ((u - v) / h) ** 2)
            d, smd = NC.design(X, A, k), NC.balance(X, A, k)[1]
            rows.append(dict(ess=min(d['ess0'], d['ess1']), share=d['max_share'], max_smd=d['max_smd'],
                             ess_fraction=min(d['ess0'] / whole[0], d['ess1'] / whole[1]),
                             covariate=names[int(np.argmax(smd))], mean_smd=float(np.mean(smd)),
                             prognostic_smd=float(NC.balance(prognostic[:, None], A, k)[0])))
        worst = max(rows, key=lambda r: r['max_smd'])
        row = dict(h=h, min_ess=min(r['ess'] for r in rows), min_ess_fraction=min(r['ess_fraction'] for r in rows),
                   max_share=max(r['share'] for r in rows),
                   prognostic_smd=max(r['prognostic_smd'] for r in rows), mean_smd=max(r['mean_smd'] for r in rows),
                   max_smd=worst['max_smd'], max_smd_covariate=worst['covariate'])
        row['pass'] = bool(row['min_ess_fraction'] >= LOCAL_MIN_ESS_FRACTION and row['max_share'] <= LOCAL_MAX_SHARE
                           and row['prognostic_smd'] < LOCAL_MAX_PROGNOSTIC_SMD
                           and row['mean_smd'] < LOCAL_MAX_MEAN_SMD)
        audit.append(row)
    passing = [r['h'] for r in audit if r['pass']]
    return (passing[0] if passing else None), anchors, audit


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def build(comparison, labelled_table, ckdpc):
    t0 = time.time()
    L, D = population_inputs(comparison)
    X, A, person = L['X_ps'], L['A'].astype(int), L['person_id'].astype(np.int64)
    names = json.loads((POPULATION_WORK / ('assembly_state_%s.json' % comparison)).read_text())['feature_names']
    assert len(names) == X.shape[1]
    t, e, w = L['time_days'].astype(float), L['event'].astype(int), L['overlap_weight'].astype(float)
    lt = labelled_table.loc[labelled_table.pair_id.eq(comparison)].set_index('episode_id').loc[L['episode_id']]
    index_date = pd.to_datetime(lt.index_date).to_numpy()
    full = index_date + np.timedelta64(HORIZON_DAYS, 'D') <= np.datetime64(DATA_END_LABELLED)
    year = pd.DatetimeIndex(index_date).year.to_numpy() + pd.DatetimeIndex(index_date).dayofyear.to_numpy() / 366.0
    c = ckdpc(comparison)
    assert (c['episode'] == L['episode_id']).all() and (c['episode_pool'] == D['episode_pool']).all()
    latent, pc1_share = latent_coordinates(X, D['X_pool'])
    coords = dict(ckdpc=(c['z'], c['z_pool']))
    for name, (u, u_pool) in latent.items():
        mu, sd = u.mean(), u.std()
        sign = 1.0 if spearmanr(u, c['z'])[0] >= 0 else -1.0
        coords[name] = (sign * (u - mu) / sd, sign * (u_pool - mu) / sd)
    assert tuple(coords) == COORDINATES
    # evaluation rows: comparator rows with a full potential follow-up and a known 3-year status
    y, cw = np.zeros(len(t)), np.zeros(len(t))
    y[full], cw[full] = coordinate_core()['censor_weights'](t[full], e[full], HORIZON_DAYS)
    ev = (A == 0) & full & (cw > 0)
    calibration = []
    dec = pd.qcut(c['pred'], 10, labels=False, duplicates='drop')
    for k in np.unique(dec):
        g = ev & (dec == k)
        calibration.append(dict(comparison=comparison, pred_decile=int(k), n_evaluation_rows=int(g.sum()),
                                mean_predicted_ipcw=float(np.average(c['pred'][g], weights=cw[g])),
                                observed_ipcw=float(np.average(y[g], weights=cw[g]))))
    coordinate, bandwidth, local, saved = [], [], [], {}
    for name, (u, u_pool) in coords.items():
        h, anchors, audit = choose_bandwidth(X, A, w, u, coords['ckdpc'][0], names)
        passing = [r['h'] for r in audit if r['pass']]
        h_sens = passing[1] if len(passing) > 1 else None
        dq = pd.qcut(u, 10, labels=False, duplicates='drop')
        coordinate.append(dict(
            comparison=comparison, coordinate=name, status='OK' if h is not None else 'LOCAL_DESIGN_UNSUPPORTED',
            h_main=h, h_sensitivity=h_sens, auc_comparator_3y=float(roc_auc_score(y[ev], u[ev], sample_weight=cw[ev])),
            spearman_index_year=float(spearmanr(u, year)[0]), spearman_main_coordinate=float(spearmanr(u, c['z'])[0]),
            late_index_share_by_decile=' '.join('%.2f' % (~full[dq == k]).mean() for k in np.unique(dq)),
            pc1_variance_share=pc1_share if name == 'pca1' else np.nan,
            full_followup_share=float(full.mean())))
        bandwidth += [dict(comparison=comparison, coordinate=name, h=r['h'], min_arm_ESS=r['min_ess'],
                           min_arm_ESS_fraction=r['min_ess_fraction'], max_within_arm_share=r['max_share'],
                           max_prognostic_abs_SMD=r['prognostic_smd'], max_mean_abs_SMD=r['mean_smd'],
                           max_local_abs_SMD=r['max_smd'],
                           max_SMD_covariate=r['max_smd_covariate'], passes=r['pass']) for r in audit]
        saved[name] = dict(z=u, z_pool=u_pool)
        for role, hh in (('main', h), ('sensitivity', h_sens)):
            if hh is None:
                continue
            for q, zq in zip(ANCHOR_QUANTILES, anchors):
                v = w * np.exp(-0.5 * ((u - zq) / hh) ** 2)
                res, fit = weighted_effect(t, e, A, person, v)
                dg = NC.design(X, A, v)
                local.append(dict(comparison=comparison, coordinate=name, bandwidth_role=role, h=float(hh), quantile=q,
                                  anchor_z=float(zq), local_max_abs_SMD=float(dg['max_smd']),
                                  local_max_within_arm_share=float(dg['max_share']),
                                  baseline_local_ESS_A1=float(dg['ess1']), baseline_local_ESS_A0=float(dg['ess0']),
                                  interval_type='pointwise 95%, conditional on fitted design and nuisances',
                                  fit=fit, **res, **weighted_log_rr(t, e, A, person, v)))
    save(dict(coordinates=saved, local=local), 'local_%s.pkl' % comparison)
    main = coordinate[0]
    log(comparison, 'main coordinate AUC %.3f, rank correlation with index year %.3f | h main %s, sensitivity %s | '
        'local estimates %d' % (main['auc_comparator_3y'], main['spearman_index_year'], main['h_main'],
                                main['h_sensitivity'], sum(r['status'] == 'OK' for r in local)),
        round(time.time() - t0), 's')
    return coordinate, bandwidth, calibration, dict(comparison=comparison, **c['inputs'])


if __name__ == '__main__':
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    labelled_table = cohort_table('labelled')
    ckdpc = Coordinate()
    log('CKD-PC inputs ready; ln ACR imputation R2 %.3f' % ckdpc.imputation_r2)
    coordinate, bandwidth, calibration, inputs = zip(*[build(c, labelled_table, ckdpc) for c in COMPARISONS])
    pd.DataFrame([dict(r, imputation_r2=ckdpc.imputation_r2) for r in inputs]).to_csv(
        RESULTS_DIR / 'ckdpc_inputs.csv', index=False)
    pd.DataFrame([r for b in coordinate for r in b]).to_csv(RESULTS_DIR / 'coordinate.csv', index=False)
    pd.DataFrame([r for b in bandwidth for r in b]).to_csv(RESULTS_DIR / 'bandwidth.csv', index=False)
    cal = pd.DataFrame([r for b in calibration for r in b])
    assert_aou_safe(aou_counts(cal, ['comparison']), 'calibration').to_csv(
        RESULTS_DIR / 'coordinate_calibration.csv', index=False)
    log('risk_localized done')
