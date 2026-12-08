"""Extension scenarios of the population coverage simulation: censoring, and a MACE-like outcome.

censor_same    aoulike covariate shift; right censoring before the 3-year horizon (end of observation, and switching
               in the comparator arm); the follow-up measurements depend on the length of follow-up; the external
               sources have the cohort's censoring distribution.
censor_longer  as censor_same, but the external sources are followed longer (a later data release), so their follow-up
               schedule differs from the cohort's; the transport balances the schedule, as in production.
macelike       a rarer outcome (about 6% at 3 years) and a follow-up summary that nearly reproduces it (like
               outcome-component codes recorded on the day of an acute visit); aoulike covariate shift, censoring as in
               censor_longer, so the follow-up guard is triggered often, as in the MACE analysis.

The data-generating process and the two predictors are those of run_simulation.py; estimation as in production:
overlap weights from an estimated propensity score, the weighted Kaplan-Meier risk difference and its influence
contributions (estimation_core.km), production transports with the guard and the PP estimate (fixed and honest transport
weights). Truth: the overlap-weighted 3-year risk difference without censoring. No All of Us data are used.

    python3 -B -W ignore run_simulation_extensions.py <scenario> <reps> <workers>
    python3 -B -W ignore run_simulation_extensions.py summarize
Outputs: results/replicates_ext_<scenario>.csv (one row per replicate), results/summary_extensions.csv.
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
sys.path.insert(0, os.path.join(HERE, '..', 'kidney', 'population'))
import estimation_core as ec  # noqa: E402  production module (loaded before run_simulation installs its stub)
from prediction_powered import pp_estimate, source_controls  # noqa: E402
import run_simulation as base  # noqa: E402  data-generating process and predictors

TAU = 1095.0
SIZES = (4000, (1000, 0.25), (2000, 0.6))
SCENARIOS = {'censor_same': dict(risk=0.0, cens=(2000, 2000), mace=False),
             'censor_longer': dict(risk=0.0, cens=(2000, 3500), mace=False),
             'macelike': dict(risk=-0.6, cens=(2000, 3500), mace=True)}


def follow_up(rng, X, A, s):
    """Event and censoring times, the observed outcome and the predictor features of one sample."""
    n = len(A)
    y3 = rng.binomial(1, base.risk(X, A, s['risk']))
    T = np.where(y3 == 1, rng.uniform(1, TAU, n), np.inf)
    C = np.minimum(rng.uniform(200, s['cens_hi'], n), np.where(A == 0, rng.exponential(TAU / 0.1, n), np.inf))
    event = ((T <= C) & (T <= TAU)).astype(int)
    t = np.where(event == 1, T, np.minimum(C, TAU))
    fu = t / TAU
    ratio = np.where(event == 1, rng.uniform(0.30, 0.62, n), np.clip(0.97 - rng.gamma(2.0, 0.035 + 0.07 * fu, n), 0.45, 1.30))
    low = (ratio <= 0.6).astype(float)
    if s['mace']:
        low = np.where(event == 1, rng.binomial(1, 0.9, n), rng.binomial(1, 0.005, n)).astype(float)
    n_low = low * (1 + rng.poisson(1 + 2 * event))
    n_egfr = 1 + rng.poisson(np.exp(1.5 + 0.2 * X[:, 6] + 0.3 * event) * fu)
    last = t * rng.uniform(0.85, 1.0, n)
    Z = np.column_stack([X, n_egfr, last, X[:, 2] * ratio, ratio, low, n_low]).astype(float)
    return t, event, Z


def truth(risk_shift, m=2_000_000, seed=7):
    X = base.draw(np.random.default_rng(seed), m, 0.0)
    e = base.ps_true(X)
    g = e * (1 - e)
    return float((g * (base.risk(X, 0, risk_shift) - base.risk(X, 1, risk_shift))).sum() / g.sum())


def one_rep(args):
    scenario, r = args
    s = SCENARIOS[scenario]
    n, (n1, s1), (n2, s2) = SIZES
    rng = np.random.default_rng(2_000_003 * (1 + list(SCENARIOS).index(scenario)) + r)
    XL = base.draw(rng, n, 0.0)
    AL = rng.binomial(1, base.ps_true(XL))
    tL, eL_, ZL = follow_up(rng, XL, AL, dict(s, cens_hi=s['cens'][0]))
    parts = []
    for size, shift in ((n1, s1), (n2, s2)):
        X = base.draw(rng, size, shift)
        A = rng.binomial(1, base.ps_true(X))
        parts.append((follow_up(rng, X, A, dict(s, cens_hi=s['cens'][1]))[2], A))
    ZP, AP = np.vstack([p[0] for p in parts]), np.r_[parts[0][1], parts[1][1]]
    SP = np.r_[np.ones(n1, int), 2 * np.ones(n2, int)]
    sc = StandardScaler().fit(XL)
    ps = LogisticRegressionCV(Cs=np.logspace(-3, 3, 9), cv=5, scoring='neg_log_loss', max_iter=5000)
    ps.fit(sc.transform(XL), AL)
    eL = np.clip(ps.predict_proba(sc.transform(XL))[:, 1], 0.01, 0.99)
    eP = np.clip(ps.predict_proba(sc.transform(ZP[:, :8]))[:, 1], 0.01, 0.99)
    wL, wP = np.where(AL == 1, 1 - eL, eL), np.where(AP == 1, 1 - eP, eP)
    theta, psi = ec.km(tL, eL_, AL, wL, TAU)[:2]
    psi = np.asarray(psi, float)
    person, person_pool = np.arange(n), n + np.arange(len(AP))
    se0 = ec.cluster_se(psi, person)
    F, G = base.predictors(ZL, AL, psi, base.person_folds(person, seed=base.SEED), ZP, AP)
    d = dict(A=AL, Z=ZL, Z_pool=ZP, A_pool=AP, source_pool=SP, person_id=person, person_pool=person_pool,
             ow_feature=wL, ow_feature_pool=wP)
    tr = {k: source_controls(d, F, G, k, base.NAMES, diagnose=False)[2] for k in (1, 2)}
    row = dict(scenario=scenario, rep=r, theta=theta, se0=se0, r2_hgb=r2_score(psi, F[:, 0]),
               r2_ridge=r2_score(psi, F[:, 1]), censored_pct=100 * float(((eL_ == 0) & (tL < TAU)).mean()))
    for k in (1, 2):
        for a in (0, 1):
            row['guard_s%d_a%d' % (k, a)] = len(tr[k][a][3])
    for name, honest in (('fixed', False), ('honest', True)):
        comps = [source_controls(d, F, G, k, base.NAMES, transports=tr[k], diagnose=False, honest=honest)[0] for k in (1, 2)]
        tp, sp = pp_estimate(d, comps, psi, theta)
        row['theta_' + name], row['se_' + name] = float(tp), float(sp)
    return row


def summarize():
    out = []
    for scenario, s in SCENARIOS.items():
        f = os.path.join(HERE, 'results', 'replicates_ext_%s.csv' % scenario)
        if not os.path.exists(f):
            continue
        d, tv = pd.read_csv(f), truth(s['risk'])
        row = dict(scenario=scenario, reps=len(d), truth_pp=100 * tv, censored_pct=d.censored_pct.mean(),
                   guard_pct=100 * (d.filter(like='guard_').sum(1) > 0).mean())
        for est, se in (('theta', 'se0'), ('theta_fixed', 'se_fixed'), ('theta_honest', 'se_honest')):
            row['cover_' + est] = 100 * float((abs(d[est] - tv) <= 1.96 * d[se]).mean())
            row['bias_pp_' + est] = 100 * float(d[est].mean() - tv)
            row['se_sd_' + est] = float(d[se].mean() / d[est].std())
        for k in ('fixed', 'honest'):
            row['claimed_narrowing_' + k] = 100 * (1 - d['se_' + k].mean() / d.se0.mean())
            row['real_narrowing_' + k] = 100 * (1 - d['theta_' + k].std() / d.theta.std())
        v = d.se0 ** 2 - d.se_fixed ** 2
        z = (d.theta_fixed - d.theta) / np.sqrt(v.where(v > 0))
        row['z_exceed_pct'] = 100 * float((z.abs() > 1.96).mean())
        out.append(row)
    pd.DataFrame(out).round(4).to_csv(os.path.join(HERE, 'results', 'summary_extensions.csv'), index=False)
    print(pd.DataFrame(out).round(2).T.to_string())


def main():
    if sys.argv[1] == 'summarize':
        return summarize()
    scenario, reps, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = os.path.join(HERE, 'results', 'replicates_ext_%s.csv' % scenario)
    done = set(pd.read_csv(out).rep) if os.path.exists(out) else set()
    todo = [(scenario, r) for r in range(reps) if r not in done]
    t0 = time.time()
    with Pool(workers) as pool:
        for row in pool.imap_unordered(one_rep, todo):
            pd.DataFrame([row]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
    print('done', scenario, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
