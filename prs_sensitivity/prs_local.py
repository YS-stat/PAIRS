"""Polygenic-score coordinate for the individualized analysis of one outcome (step 3 of prs_sensitivity).

Usage: python3 prs_local.py kidney|cvd|weight
Reads, without changing them: the branch code (<branch>/subgroup_and_individual, <branch>/population), the outputs of
its final run (~/<branch>_population_work, ~/<branch>_subgroup_and_individual_work/local_<analysis>.pkl) and
~/prs_work/prs_v9_adj.parquet. Writes aggregate tables only: prs_sensitivity/results/<branch>_prs_*.csv.

Design: the branch's sensitivity-coordinate design (protocol.py), with the ancestry-adjusted polygenic score as the
coordinate (kidney outcome GPS_CKD, MACE GPS_Mult for coronary artery disease, weight loss the BMI score), standardized
in the study cohort, higher = higher genetic risk.
- The coordinate must be known for cohort and external initiators (kernel localization of the controls; the
  coordinate's own transport), so the analysis keeps the initiators with a CDR v9 genome; the others are left out.
- Bandwidth: the branch's choose_bandwidth (design gates at the nine decile anchors; the main coordinate is the
  prognostic score of the balance gate); the next passing value is the sensitivity bandwidth.
- Local noPP effect at the nine anchors; transport with the coordinate and its quintile indicators added to the balance
  set; PP with fixed (main) and honest (sensitivity) transport-weight variance, as prediction_powered_local.py does.
- Weight loss: the main target only (at least 15% of baseline weight).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BRANCH = sys.argv[1]
SCORE = dict(kidney='ckd', cvd='cad', weight='bmi')[BRANCH]
sys.path.insert(0, str(HERE.parent / BRANCH / 'subgroup_and_individual'))

import protocol  # noqa: E402,F401  (puts <branch>/population on the path)
from protocol import ANCHOR_QUANTILES, COORDINATES  # noqa: E402
from local_estimation import (cohort_table, coordinate_core, load, localized_controls,  # noqa: E402
                              population_inputs, weighted_effect)
from risk_localized import choose_bandwidth  # noqa: E402
from transports import transport_all, with_coordinate  # noqa: E402
from prediction_powered_local import PP_LABELS, localized_pp, pp_columns  # noqa: E402
import config  # noqa: E402
from prediction_powered import MODELS, VARIANCES, person_codes  # noqa: E402

PAIR = getattr(protocol, 'pair_of', getattr(config, 'pair_of', lambda c: c))   # weight: analysis -> comparison
ANALYSES = [a for a in getattr(config, 'ANALYSES', config.COMPARISONS) if BRANCH != 'weight' or a.endswith('_ge15')]
RESULTS = HERE / 'results'
PRS = Path(os.environ.get('PRS_FILE', Path.home() / 'prs_work' / 'prs_v9_adj.parquet'))
COUNT_COLUMNS = ('n_A1', 'n_A0', 'events_A1', 'events_A0', 'rs_n_A0', 'rs_n_A1', 'rows', 'persons')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def keep(arrays, n, mask, pool):
    """Row subset of the arrays of one kind: labelled rows (length n) or, with pool=True, keys ending in _pool."""
    out = {}
    for k, v in arrays.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            if k.endswith('_pool') and pool:
                assert len(v) == n, k
                v = v[mask]
            elif not k.endswith('_pool') and not pool and len(v) == n:
                v = v[mask]
        out[k] = v
    return out


def run(analysis, prs, labelled_table):
    t0 = time.time()
    L, D = population_inputs(analysis)
    pid, pid_pool = L['person_id'].astype(np.int64), D['person_pool'].astype(np.int64)
    zl, zp = prs.reindex(pid).to_numpy(float), prs.reindex(pid_pool).to_numpy(float)
    ml, mp = np.isfinite(zl), np.isfinite(zp)
    mu, sd = zl[ml].mean(), zl[ml].std()
    n, n_pool = len(pid), len(pid_pool)
    W = {a: float(L['overlap_weight'][L['A'] == a].sum()) for a in (1, 0)}      # whole-cohort arm totals
    P = {m: np.load(config.WORK_DIR / ('predictions_%s_%s.npz' % (m, analysis))) for m in MODELS}
    F = np.column_stack([P[m]['oof'].astype(float) for m in MODELS])[ml]
    G = np.column_stack([P[m]['pool'].astype(float) for m in MODELS])[mp]
    zmain = load('local_%s.pkl' % analysis)['coordinates'][COORDINATES[0]]['z'][ml]
    Ls = keep(L, n, ml, pool=False)
    Ds = keep(keep(D, n, ml, pool=False), n_pool, mp, pool=True)
    u, up = (zl[ml] - mu) / sd, (zp[mp] - mu) / sd
    X, A, person = Ls['X_ps'], Ls['A'].astype(int), Ls['person_id'].astype(np.int64)
    t, e, w = Ls['time_days'].astype(float), Ls['event'].astype(int), Ls['overlap_weight'].astype(float)
    A_pool, w_pool = Ds['A_pool'].astype(int), Ds['ow_feature_pool'].astype(float)
    names_x = json.loads((config.WORK_DIR / ('assembly_state_%s.json' % PAIR(analysis))).read_text())['feature_names']
    # coordinate diagnostics: discrimination of the horizon event on comparator rows with a full potential follow-up
    lt = labelled_table.loc[labelled_table.pair_id.eq(PAIR(analysis))].set_index('episode_id').loc[Ls['episode_id']]
    index_date = pd.to_datetime(lt.index_date).to_numpy()
    full = index_date + np.timedelta64(config.HORIZON_DAYS, 'D') <= np.datetime64(config.DATA_END_LABELLED)
    y, cw = np.zeros(len(t)), np.zeros(len(t))
    y[full], cw[full] = coordinate_core()['censor_weights'](t[full], e[full], config.HORIZON_DAYS)
    ev = (A == 0) & full & (cw > 0)
    h, anchors, audit = choose_bandwidth(X, A, w, u, zmain, names_x)
    passing = [r['h'] for r in audit if r['pass']]
    h_sens = passing[1] if len(passing) > 1 else None
    coordinate = dict(
        analysis=analysis, coordinate='prs_' + SCORE, status='OK' if h is not None else 'LOCAL_DESIGN_UNSUPPORTED',
        h_main=h, h_sensitivity=h_sens,
        auc_comparator_horizon_event=float(roc_auc_score(y[ev], u[ev], sample_weight=cw[ev])),
        auc_main_coordinate_same_rows=float(roc_auc_score(y[ev], zmain[ev], sample_weight=cw[ev])),
        spearman_main_coordinate=float(spearmanr(u, zmain)[0]),
        cohort_with_genome_pct=100 * ml.mean(),
        **{'source%d_A%d_with_genome_pct' % (s, a): 100 * mp[(D['source_pool'] == s) & (D['A_pool'] == a)].mean()
           for s in (1, 2) for a in (1, 0)})
    bandwidth = [dict(analysis=analysis, coordinate='prs_' + SCORE, **r) for r in audit]
    # transport of each source with the coordinate in the balance set
    Ds['person_id'], Ds['person_pool'] = person_codes(Ds['person_id']), person_codes(Ds['person_pool'])
    names = [str(x) for x in Ds['z_names']]
    DL, names_local = with_coordinate(Ds, names, u, up)
    records, diagnostics = {}, []
    transport_all('risk_localized', 'prs_' + SCORE, DL, names_local, F, G, records, diagnostics)
    diagnostics = [dict(comparison=analysis, **x) for x in diagnostics]
    rows = []
    for role, hh in (('main', h), ('sensitivity', h_sens)):
        if hh is None:
            continue
        for q, zq in zip(ANCHOR_QUANTILES, anchors):
            v = w * np.exp(-0.5 * ((u - zq) / hh) ** 2)
            res, fit = weighted_effect(t, e, A, person, v)
            row = dict(analysis=analysis, coordinate='prs_' + SCORE, bandwidth_role=role, h=float(hh), quantile=q,
                       anchor_z=float(zq), **{k: x for k, x in res.items() if k not in COUNT_COLUMNS})
            if fit is not None:
                kp = np.exp(-0.5 * ((up - zq) / hh) ** 2)
                V = {a: float(v[A == a].sum()) for a in (1, 0)}
                Fl = localized_controls(F, w, v, A, W, V)
                Gl = localized_controls(G, w_pool, w_pool * kp, A_pool, W, V)
                for variance, honest in VARIANCES.items():
                    rr = localized_pp(DL, names_local, Fl, Gl, fit['infl'], fit['theta'], fit['se'], records,
                                      'risk_localized', 'prs_' + SCORE, honest)
                    row.update(pp_columns(rr, fit['theta'], fit['se'], PP_LABELS[variance]))
                row['external_local_rows_equivalent'] = float(kp.sum())
            rows.append(row)
    ok = [r for r in rows if r.get('status') == 'OK' and r['bandwidth_role'] == 'main']
    log(analysis, 'h', h, 'AUC %.3f (main %.3f)' % (coordinate['auc_comparator_horizon_event'],
                                                   coordinate['auc_main_coordinate_same_rows']),
        'genome %.1f%%' % coordinate['cohort_with_genome_pct'],
        'narrowing %s' % ' '.join('%.0f' % r.get('PP_fixed_ci_narrowing_pct', np.nan) for r in ok),
        round(time.time() - t0), 's')
    return coordinate, bandwidth, diagnostics, rows


if __name__ == '__main__':
    RESULTS.mkdir(parents=True, exist_ok=True)
    prs = pd.read_parquet(PRS).set_index('person_id')['prs_' + SCORE]
    labelled_table = cohort_table('labelled')
    only = sys.argv[2:]                                    # optional: a subset of analyses (smoke test)
    out = [run(a, prs, labelled_table) for a in ANALYSES if not only or a in only]
    tag = '' if not only else '_smoke'
    for i, name in enumerate(('coordinate', 'bandwidth', 'transport_diagnostics', 'local_effects')):
        rows = [x for o in out for x in (o[i] if isinstance(o[i], list) else [o[i]])]
        pd.DataFrame(rows).to_csv(RESULTS / ('%s_prs_%s%s.csv' % (BRANCH, name, tag)), index=False)
    log('done', BRANCH)
