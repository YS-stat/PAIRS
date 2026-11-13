"""Coverage simulation of the prediction-powered (PP) estimate with estimated transport weights: fixed versus honest
transport-weight variance. Runs the production transport and PP code of kidney/population (imported unchanged) on
simulated data; no All of Us data are used.

    python3 run_simulation.py <scenario> <reps> <workers>

Scenarios: aoulike, noshift, strong, large, outcome_shift, outcome_shift_mild (SCENARIOS, POOL_RISK_SHIFT).

Data-generating process (kidney-like): 8 baseline covariates, treatment by a logistic propensity score, a binary
3-year outcome (baseline risk about 10%), and post-index eGFR summaries named as in the production code (value
features egfr_min, ratio_min, any_low, n_low; process features n_egfr, last_day). Two external sources of the same
drugs with covariate shift; their outcomes are generated only to build the surrogates and are never used.
Estimand: overlap-weighted risk difference (comparator minus target) with the true propensity score.
"""
import os
import sys
import time
import types

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV, Ridge  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'kidney', 'population'))


def cluster_se(d, person):
    """Person-cluster standard error, as in the production estimation_core.cluster_se."""
    code, ids = pd.factorize(person, sort=True)
    v = np.bincount(code, weights=np.asarray(d, float), minlength=len(ids))
    v -= v.mean()
    return float(np.sqrt(np.dot(v, v) * len(v) / max(len(v) - 1, 1)))


_ec = types.ModuleType('estimation_core')
_ec.cluster_se = cluster_se
sys.modules['estimation_core'] = _ec
from config import SEED  # noqa: E402
from features import person_folds  # noqa: E402
from prediction_powered import pp_estimate, source_controls  # noqa: E402

NAMES = ['age_at_index', 'female', 'baseline_egfr', 'index_year', 'hba1c', 'bmi', 'prior_cvd', 'x8',
         'n_egfr', 'last_day', 'egfr_min', 'ratio_min', 'any_low', 'n_low']
SCENARIOS = {  # labelled n; (rows, shift) of source 1 and source 2
    'aoulike': (4000, (1000, 0.25), (2000, 0.6)),
    'noshift': (4000, (1000, 0.0), (2000, 0.0)),
    'strong': (4000, (1000, 0.8), (2000, 1.2)),
    'large': (4000, (4000, 0.25), (8000, 0.6)),
    'outcome_shift': (4000, (1000, 0.25), (2000, 0.6)),
    'outcome_shift_mild': (4000, (1000, 0.25), (2000, 0.6)),
}
POOL_RISK_SHIFT = {'outcome_shift': 0.5, 'outcome_shift_mild': 0.2}  # external outcome risk shift, logit scale


def draw(rng, n, shift):
    """Baseline covariates; shift moves age, eGFR, calendar year and a few risk factors."""
    age = np.clip(rng.normal(60 + 3 * shift, 10, n), 18, 100)
    female = rng.binomial(1, 0.5 - 0.05 * shift, n)
    egfr = np.clip(rng.normal(80 - 4 * shift, 18, n), 20, 130)
    year = 2013 + np.floor(10 * rng.beta(1.2 + shift, 1.2, n))
    hba1c = rng.normal(7.8 + 0.1 * shift, 1.2, n)
    bmi = rng.normal(33 + 0.5 * shift, 6, n)
    cvd = rng.binomial(1, 0.25 + 0.03 * shift, n)
    x8 = rng.normal(0, 1, n)
    return np.column_stack([age, female, egfr, year, hba1c, bmi, cvd, x8]).astype(float)


def _z(X):
    return ((X[:, 0] - 60) / 10, X[:, 1], (X[:, 2] - 80) / 18, (X[:, 3] - 2018) / 3, (X[:, 4] - 7.8) / 1.2,
            (X[:, 5] - 33) / 6, X[:, 6])


def ps_true(X):
    za, fem, ze, zy, zh, zb, cvd = _z(X)
    return expit(-0.1 + 0.3 * zb - 0.25 * za + 0.4 * zy + 0.2 * zh - 0.3 * cvd + 0.15 * fem)


def risk(X, a, shift=0.0):
    za, fem, ze, zy, zh, zb, cvd = _z(X)
    return expit(-2.4 - 0.6 * ze + 0.3 * za + 0.25 * zh + 0.3 * cvd + 0.15 * ze ** 2 - 0.35 * a + shift)


def outcome_and_features(rng, X, A, shift=0.0):
    """Outcome and predictor features (baseline covariates + post-index eGFR summaries)."""
    n = len(A)
    Y = rng.binomial(1, risk(X, A, shift))
    ratio = np.where(Y == 1, rng.uniform(0.30, 0.62, n), np.clip(0.97 - rng.gamma(2.0, 0.07, n), 0.45, 1.30))
    any_low = (ratio <= 0.6).astype(float)
    n_low = any_low * (1 + rng.poisson(1 + 2 * Y))
    n_egfr = 1 + rng.poisson(np.exp(1.5 + 0.2 * X[:, 6] + 0.3 * Y))
    last_day = rng.uniform(700, 1095, n)
    Z = np.column_stack([X, n_egfr, last_day, X[:, 2] * ratio, ratio, any_low, n_low]).astype(float)
    return Y, Z


def true_theta(m=2_000_000, seed=7):
    X = draw(np.random.default_rng(seed), m, 0.0)
    e = ps_true(X)
    g = e * (1 - e)
    return float((g * (risk(X, 0) - risk(X, 1))).sum() / g.sum())


def predictors(ZL, AL, psi, fold, ZP, AP):
    """Two cross-fitted predictors of psi per arm (gradient boosting, ridge); pool rows get the fold-model mean."""
    F, G = np.zeros((len(psi), 2)), np.zeros((len(ZP), 2))
    for a in (0, 1):
        pool = np.flatnonzero(AP == a)
        for k in range(5):
            tr = np.flatnonzero(~(fold == k) & (AL == a))
            te = np.flatnonzero((fold == k) & (AL == a))
            lo, hi = np.quantile(psi[tr], [0.0025, 0.9975])
            yt = np.clip(psi[tr], lo, hi)
            models = (HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                    min_samples_leaf=40, random_state=SEED + 10 * k + a),
                      make_pipeline(StandardScaler(), Ridge(alpha=1.0)))
            for j, m in enumerate(models):
                m.fit(ZL[tr], yt)
                F[te, j] = np.clip(m.predict(ZL[te]), lo, hi)
                G[pool, j] += np.clip(m.predict(ZP[pool]), lo, hi) / 5
    return F, G


def one_rep(args):
    scenario, r = args
    n, (n1, s1), (n2, s2) = SCENARIOS[scenario]
    rng = np.random.default_rng(1_000_003 * (1 + list(SCENARIOS).index(scenario)) + r)
    XL = draw(rng, n, 0.0)
    AL = rng.binomial(1, ps_true(XL))
    YL, ZL = outcome_and_features(rng, XL, AL)
    parts = []
    for size, shift in ((n1, s1), (n2, s2)):
        X = draw(rng, size, shift)
        A = rng.binomial(1, ps_true(X))
        _, Z = outcome_and_features(rng, X, A, POOL_RISK_SHIFT.get(scenario, 0.0))  # outcome never used
        parts.append((Z, A))
    ZP = np.vstack([p[0] for p in parts])
    AP = np.r_[parts[0][1], parts[1][1]]
    SP = np.r_[np.ones(n1, int), 2 * np.ones(n2, int)]
    sc = StandardScaler().fit(XL)
    ps = LogisticRegressionCV(Cs=np.logspace(-3, 3, 9), cv=5, scoring='neg_log_loss', max_iter=5000)
    ps.fit(sc.transform(XL), AL)
    eL = np.clip(ps.predict_proba(sc.transform(XL))[:, 1], 0.01, 0.99)
    eP = np.clip(ps.predict_proba(sc.transform(ZP[:, :8]))[:, 1], 0.01, 0.99)
    wL, wP = np.where(AL == 1, 1 - eL, eL), np.where(AP == 1, 1 - eP, eP)
    W1, W0 = wL[AL == 1].sum(), wL[AL == 0].sum()
    R1, R0 = (wL * YL)[AL == 1].sum() / W1, (wL * YL)[AL == 0].sum() / W0
    theta = R0 - R1
    psi = np.where(AL == 0, wL * (YL - R0) / W0, -wL * (YL - R1) / W1)
    person, person_pool = np.arange(n), n + np.arange(len(AP))
    se0 = cluster_se(psi, person)
    F, G = predictors(ZL, AL, psi, person_folds(person, seed=SEED), ZP, AP)
    d = dict(A=AL, Z=ZL, Z_pool=ZP, A_pool=AP, source_pool=SP, person_id=person, person_pool=person_pool,
             ow_feature=wL, ow_feature_pool=wP)
    transports = {s: source_controls(d, F, G, s, NAMES, diagnose=False)[2] for s in (1, 2)}
    row = dict(scenario=scenario, rep=r, theta=theta, se0=se0, r2_hgb=r2_score(psi, F[:, 0]),
               r2_ridge=r2_score(psi, F[:, 1]))
    for s in (1, 2):
        for a in (0, 1):
            row['ess_s%d_a%d' % (s, a)] = float(transports[s][a][2][0]['w'].sum() ** 2
                                               / (transports[s][a][2][0]['w'] ** 2).sum())
            row['guard_s%d_a%d' % (s, a)] = len(transports[s][a][3])
    for name, honest in (('fixed', False), ('honest', True)):
        comps = [source_controls(d, F, G, s, NAMES, transports=transports[s], diagnose=False, honest=honest)[0]
                 for s in (1, 2)]
        tp, sp = pp_estimate(d, comps, psi, theta)
        row['theta_' + name], row['se_' + name] = float(tp), float(sp)
    return row


def main():
    scenario, reps, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = os.path.join(HERE, 'results', 'replicates_%s.csv' % scenario)
    done = set(pd.read_csv(out).rep) if os.path.exists(out) else set()
    todo = [(scenario, r) for r in range(reps) if r not in done]
    t0 = time.time()
    with Pool(workers) as pool:
        for i, row in enumerate(pool.imap_unordered(one_rep, todo), 1):
            pd.DataFrame([row]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
            if i % 10 == 0:
                print(scenario, i, 'of', len(todo), round(time.time() - t0), 's', flush=True)
    print('done', scenario, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
