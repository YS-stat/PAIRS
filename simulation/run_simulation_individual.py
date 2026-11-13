"""Coverage simulation of the prediction-powered (PP) estimates at the individual (risk-localized) level, with the
population estimate and two subgroup levels of the same replicates. Runs the production code of kidney/population and
kidney/subgroup_and_individual (imported unchanged) on simulated data at the size of the kidney analysis; no All of Us
data are used.

    python3 run_simulation_individual.py <scenario> <reps> <workers>

Data: the data-generating process of run_simulation.py (imported) with 14,000 labelled rows and external sources of
3,300 and 6,500 rows, as in the kidney analysis; no censoring before the 3-year horizon. Per replicate, as in the final
kidney analysis:
  population - overlap-weighted noPP estimate (local_estimation.weighted_effect, i.e. estimation_core.km and summary),
               two cross-fitted predictors of its influence contributions, G3 transports of both sources
               (transports.transport_all), PP estimate with fixed and honest transport weights
               (prediction_powered_local.localized_pp);
  individual - coordinate: a published-type prognostic score (a fixed logistic equation of the comparator risk that
               differs from the true outcome model), standardized logit; bandwidth by risk_localized.choose_bandwidth;
               nine quantile anchors; local noPP with overlap weight x Gaussian kernel; local PP with the controls of
               local_estimation.localized_controls and transports with the coordinate in the balance set
               (transports.with_coordinate);
  subgroup   - baseline eGFR < 60 and >= 60: propensity score refitted within the level, the August 2026 subgroup PP
               design (level embedded in the cohort, population transports), and the difference between the levels.
Truth: overlap-weighted risk differences under the true propensity score (population, level, and local at the
replicate's own anchors and bandwidth), computed on a fixed Monte Carlo sample of 1,000,000 cohort rows.
"""
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ('population', 'subgroup_and_individual'):
    sys.path.insert(0, os.path.join(HERE, '..', 'kidney', folder))
import estimation_core  # noqa: E402  (the production module, imported before run_simulation installs its stub)
from config import HORIZON_DAYS, SEED  # noqa: E402
from features import person_folds  # noqa: E402
from local_estimation import contrast, localized_controls, weighted_effect  # noqa: E402
from prediction_powered import VARIANCES  # noqa: E402
from prediction_powered_local import PP_LABELS, localized_pp  # noqa: E402
from protocol import ANCHOR_QUANTILES  # noqa: E402
from risk_localized import choose_bandwidth  # noqa: E402
from transports import transport_all, with_coordinate  # noqa: E402
import run_simulation as base  # noqa: E402
sys.modules['estimation_core'] = estimation_core

SCENARIOS = {  # labelled n; (rows, shift) of source 1 and source 2: the sizes of the kidney analysis
    'kidney': (14000, (3300, 0.25), (6500, 0.6)),
    'kidney_strong': (14000, (3300, 0.8), (6500, 1.2)),
    'kidney_outcome_shift_mild': (14000, (3300, 0.25), (6500, 0.6)),
}
POOL_RISK_SHIFT = {'kidney_outcome_shift_mild': 0.2}  # external outcome risk shift, logit scale
COVARIATES = base.NAMES[:8]
COLUMNS = ['scenario', 'rep', 'target', 'level', 'quantile', 'anchor_z', 'h', 'status', 'truth', 'theta_noPP',
           'se_noPP', 'theta_fixed', 'se_fixed', 'sources_fixed', 'theta_honest', 'se_honest', 'sources_honest',
           'ess_A1', 'ess_A0', 'unlabelled_local_rows_equivalent', 'r2_hgb', 'r2_ridge', 'valid_population_s1',
           'valid_population_s2', 'valid_local_s1', 'valid_local_s2', 'guard_population_s1', 'guard_population_s2',
           'guard_local_s1', 'guard_local_s2', 'seconds']
MC = {}


def score(X):
    """Published-type prognostic score of the comparator 3-year risk (logit): no quadratic eGFR term, other weights and
    a BMI term, so it differs from the true outcome model of run_simulation.risk."""
    za, fem, ze, zy, zh, zb, cvd = base._z(X)
    return -2.3 - 0.5 * ze + 0.25 * za + 0.15 * zh + 0.35 * cvd + 0.05 * zb


def monte_carlo():
    if not MC:
        X = base.draw(np.random.default_rng(11), 1_000_000, 0.0)
        e = base.ps_true(X)
        MC.update(g=e * (1 - e), delta=base.risk(X, 0) - base.risk(X, 1), eta=score(X), lt60=X[:, 2] < 60)
    return MC


def truth(below60=None, kernel=None):
    """Overlap-weighted risk difference (comparator minus target) under the true propensity score in the Monte Carlo
    sample: all rows, one eGFR level (below60 True / False), or kernel-weighted rows."""
    m = monte_carlo()
    g = m['g'] if below60 is None else m['g'] * (m['lt60'] == below60)
    if kernel is not None:
        g = g * kernel
    return float((g * m['delta']).sum() / g.sum())


def overlap(X, A, X_pool=None):
    """Propensity score as in run_simulation (LogisticRegressionCV, clipped to [0.01, 0.99]) and overlap weights."""
    sc = StandardScaler().fit(X)
    ps = LogisticRegressionCV(Cs=np.logspace(-3, 3, 9), cv=5, scoring='neg_log_loss', max_iter=5000)
    ps.fit(sc.transform(X), A)
    e = np.clip(ps.predict_proba(sc.transform(X))[:, 1], 0.01, 0.99)
    w = np.where(A == 1, 1 - e, e)
    if X_pool is None:
        return w
    return w, np.clip(ps.predict_proba(sc.transform(X_pool))[:, 1], 0.01, 0.99)


def estimates(row, d, names, F, G, fit, y, records, analysis, key, **kw):
    """noPP and PP (fixed and honest transport weights) of one target through prediction_powered_local.localized_pp."""
    row = dict(row, status='OK', theta_noPP=fit['theta'], se_noPP=fit['se'])
    pp = {}
    for variance, honest in VARIANCES.items():
        rr = localized_pp(d, names, F, G, y, fit['theta'], fit['se'], records, analysis, key, honest, **kw)
        name = PP_LABELS[variance].split('_')[1]
        row.update({'theta_' + name: rr['theta'], 'se_' + name: rr['se'], 'sources_' + name: rr['sources']})
        pp[name] = (rr['corrected'], rr['person'], rr['theta'])
    return row, pp


def transport_summary(records):
    out = {}
    for (analysis, _, source), rec in records.items():
        tag = '%s_s%s' % ('population' if analysis == 'population' else 'local', source)
        ok = rec['status'] == 'OK'
        out['valid_' + tag] = bool(ok and rec['valid'])
        out['guard_' + tag] = sum(len(rec['arms'][a]['guarded']) for a in (1, 0)) if ok else -1
    return out


def one_rep(args):
    scenario, r = args
    t0 = time.time()
    n, (n1, s1), (n2, s2) = SCENARIOS[scenario]
    rng = np.random.default_rng(2_000_003 * (1 + list(SCENARIOS).index(scenario)) + r)
    XL = base.draw(rng, n, 0.0)
    AL = rng.binomial(1, base.ps_true(XL))
    YL, ZL = base.outcome_and_features(rng, XL, AL)
    parts = []
    for size, shift in ((n1, s1), (n2, s2)):
        X = base.draw(rng, size, shift)
        A = rng.binomial(1, base.ps_true(X))
        _, Z = base.outcome_and_features(rng, X, A, POOL_RISK_SHIFT.get(scenario, 0.0))  # outcome never used
        parts.append((Z, A))
    ZP, AP = np.vstack([p[0] for p in parts]), np.r_[parts[0][1], parts[1][1]]
    SP = np.r_[np.ones(n1, int), 2 * np.ones(n2, int)]
    t = np.where(YL == 1, rng.uniform(1, HORIZON_DAYS, n), float(HORIZON_DAYS))   # no censoring before 3 years
    wL, eP = overlap(XL, AL, ZP[:, :8])
    wP = np.where(AP == 1, 1 - eP, eP)
    person, person_pool = np.arange(n), n + np.arange(len(AP))
    d = dict(A=AL, Z=ZL, Z_pool=ZP, A_pool=AP, source_pool=SP, person_id=person, person_pool=person_pool,
             ow_feature=wL, ow_feature_pool=wP)
    # population
    _, fit = weighted_effect(t, YL, AL, person, wL)
    psi = fit['infl']
    F, G = base.predictors(ZL, AL, psi, person_folds(person, seed=SEED), ZP, AP)
    records, diagnostics = {}, []
    transport_all('population', 'all', d, base.NAMES, F, G, records, diagnostics)
    common = dict(scenario=scenario, rep=r, r2_hgb=r2_score(psi, F[:, 0]), r2_ridge=r2_score(psi, F[:, 1]))
    rows = [estimates(dict(common, target='population', truth=truth()), d, base.NAMES, F, G, fit, psi, records,
                      'population', 'all', require_valid=False)[0]]
    # subgroup: eGFR < 60 and >= 60, each refitted within the level and embedded in the cohort
    fits = {}
    for below in (True, False):
        level = 'eGFR_lt60' if below else 'eGFR_ge60'
        lab = np.flatnonzero((XL[:, 2] < 60) == below)
        pool = (ZP[:, 2] < 60) == below
        _, fl = weighted_effect(t[lab], YL[lab], AL[lab], person[lab], overlap(XL[lab], AL[lab]))
        y = np.zeros(n)
        y[lab] = fl['infl']
        Fe, Ge = np.zeros_like(F), np.zeros_like(G)
        Fe[lab], Ge[pool] = F[lab], G[pool]
        row, pp = estimates(dict(common, target='subgroup', level=level, truth=truth(below)), d, base.NAMES, Fe, Ge,
                            fl, y, records, 'population', 'all', pool_mask=pool)
        fits[level] = dict(noPP=(fl['infl'], person[lab], fl['theta']), **pp)
        rows.append(row)
    row = dict(common, target='subgroup_difference', level='eGFR_lt60_minus_ge60', status='OK',
               truth=rows[-2]['truth'] - rows[-1]['truth'])
    for est in ('noPP', 'fixed', 'honest'):
        c = contrast(*fits['eGFR_lt60'][est], *fits['eGFR_ge60'][est])
        row['theta_' + est], row['se_' + est] = c['interaction_pp'] / 100, c['se_pp'] / 100
    rows.append(row)
    # individual: risk-localized effects at the nine anchors of the prognostic coordinate
    eta, eta_pool = score(XL), score(ZP[:, :8])
    mu, sd = eta.mean(), eta.std()
    z, z_pool = (eta - mu) / sd, (eta_pool - mu) / sd
    h, anchors, _ = choose_bandwidth(XL, AL, wL, z, z, COVARIATES)
    if h is None:
        rows.append(dict(common, target='individual', status='LOCAL_DESIGN_UNSUPPORTED'))
    else:
        DL, names_local = with_coordinate(d, base.NAMES, z, z_pool)
        transport_all('risk_localized', 'score', DL, names_local, F, G, records, diagnostics)
        W = {a: float(wL[AL == a].sum()) for a in (1, 0)}
        z_mc = (monte_carlo()['eta'] - mu) / sd
        for q, anchor in zip(ANCHOR_QUANTILES, anchors):
            k_lab, k_pool = np.exp(-0.5 * ((z - anchor) / h) ** 2), np.exp(-0.5 * ((z_pool - anchor) / h) ** 2)
            v = wL * k_lab
            V = {a: float(v[AL == a].sum()) for a in (1, 0)}
            res, fl = weighted_effect(t, YL, AL, person, v)
            row = dict(common, target='individual', quantile=q, anchor_z=float(anchor), h=h, ess_A1=res['ess_A1'],
                       ess_A0=res['ess_A0'], unlabelled_local_rows_equivalent=float(k_pool.sum()),
                       truth=truth(kernel=np.exp(-0.5 * ((z_mc - anchor) / h) ** 2)))
            if fl is None:
                rows.append(dict(row, status=res['status']))
                continue
            rows.append(estimates(row, DL, names_local, localized_controls(F, wL, v, AL, W, V),
                                  localized_controls(G, wP, wP * k_pool, AP, W, V), fl, fl['infl'], records,
                                  'risk_localized', 'score')[0])
    extra = dict(transport_summary(records), seconds=round(time.time() - t0, 1))
    return [dict(row, **extra) for row in rows]


def main():
    scenario, reps, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = os.path.join(HERE, 'results', 'individual_%s.csv' % scenario)
    done = set(pd.read_csv(out).rep) if os.path.exists(out) else set()
    todo = [(scenario, r) for r in range(reps) if r not in done]
    t0 = time.time()
    with Pool(workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(one_rep, todo), 1):
            pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(out, mode='a', header=not os.path.exists(out),
                                                               index=False)
            if i % 10 == 0:
                print(scenario, i, 'of', len(todo), round(time.time() - t0), 's', flush=True)
    print('done', scenario, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
