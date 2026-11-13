"""Comparison with Cox regression: one global hazard ratio against the local (individual) estimates (aggregate output).

The ten main analyses (kidney outcome 3, MACE 3, weight loss of 15% or more 4), each on its study cohort with its overlap
weights; the outcomes of the external records are not used. Follow-up is capped at the horizon of the estimand (3 years;
weight loss 1 year).
  global hazard ratio  overlap-weighted Cox regression on the treatment alone: one hazard ratio for every patient and
                       every time point (Breslow ties, person-cluster sandwich variance);
  time                 proportional hazards over follow-up: a treatment effect beta0 + beta1 log(t) (Wald test of beta1),
                       and the hazard ratios before and after half the horizon (descriptive);
  coordinate           Cox regression on the treatment, the main coordinate and their product (Wald test of the product);
  individual           at the 81 anchors of the main coordinate (main bandwidth; the local estimates of decision_grid.csv,
                       recomputed and checked), the effect that the global hazard ratio implies at the local comparator
                       risk R0, R1 = 1 - (1 - R0)^HR, against the local estimate. Joint Wald test, fixed before the
                       analysis, that the local target-arm risk equals the implied one at the 10th, 50th and 90th
                       percentile anchors, from the influence contributions of the local arm risks and of the Cox
                       coefficient, clustered by person.
The variance convention is that of estimation_core.cluster_se (centred person sums, factor G / (G - 1)).
Writes results/cox_comparison.csv (one row per analysis) and results/cox_local.csv (one row per anchor).
Run from AoU_GLP1_analysis/: python3 paper_tables/cox_comparison.py
"""
import ast
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

BASE = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'
MAIN = {'kidney': ('ckdpc', ''), 'cvd': ('prevent', ''), 'weight': ('bmi', '_ge15')}   # main coordinate and target
SIGN = {'kidney': 1, 'cvd': 1, 'weight': -1}     # effect = SIGN * (R0 - R1): risk reduction, or extra responders
TEST_QUANTILES = (0.10, 0.50, 0.90)
Z95 = 1.96


def constant(outcome, name):
    tree = ast.parse((BASE / outcome / 'population' / 'config.py').read_text())
    found = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and any(getattr(t, 'id', '') == name for t in n.targets)]
    assert len(found) == 1, (outcome, name)
    return found[0]


def core(outcome):
    """The estimation code of the outcome's population folder (km_arm, cluster_se)."""
    spec = importlib.util.spec_from_file_location('estimation_core_' + outcome,
                                                  BASE / outcome / 'population' / 'estimation_core.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------- weighted Cox regression
def newton(parts, p, tol=1e-11, max_iter=60):
    beta = np.zeros(p)
    ll, score, info = parts(beta)[:3]
    for _ in range(max_iter):
        step = np.linalg.solve(info, score)
        new, halvings = beta + step, 0
        while parts(new)[0] < ll - 1e-12 and halvings < 30:
            step, halvings = step / 2, halvings + 1
            new = beta + step
        beta = new
        ll, score, info = parts(beta)[:3]
        if np.max(np.abs(step)) < tol:
            return beta
    raise RuntimeError('Cox fit did not converge')


def cox_fixed(t, d, X, w):
    """Weighted Cox regression with time-fixed covariates X, Breslow ties. Returns beta, the information and the per-row
    score residuals (Lin and Wei), whose person sums give the sandwich variance."""
    X = np.asarray(X, float).reshape(len(t), -1)
    p = X.shape[1]
    order = np.argsort(t, kind='mergesort')
    ut = np.unique(t[d == 1])
    first = np.searchsorted(t[order], ut, side='left')           # risk set at ut[j]: sorted rows first[j]..end
    ev = np.searchsorted(ut, t[d == 1])
    D = np.bincount(ev, weights=w[d == 1], minlength=len(ut))
    E = np.column_stack([np.bincount(ev, weights=(w * X[:, k])[d == 1], minlength=len(ut)) for k in range(p)])

    def parts(b):
        r, xs = (w * np.exp(X @ b))[order], X[order]
        s0 = np.cumsum(r[::-1])[::-1][first]
        s1 = np.cumsum((r[:, None] * xs)[::-1], axis=0)[::-1][first]
        s2 = np.cumsum((r[:, None, None] * xs[:, :, None] * xs[:, None, :])[::-1], axis=0)[::-1][first]
        xbar = s1 / s0[:, None]
        info = (D[:, None, None] * (s2 / s0[:, None, None] - xbar[:, :, None] * xbar[:, None, :])).sum(0)
        return float((E @ b).sum() - D @ np.log(s0)), (E - D[:, None] * xbar).sum(0), info, s0, xbar

    beta = newton(parts, p)
    _, _, info, s0, xbar = parts(beta)
    dlam = D / s0
    k = np.searchsorted(ut, t, side='right') - 1                  # last event time <= t
    lam = np.where(k >= 0, np.cumsum(dlam)[np.maximum(k, 0)], 0.0)
    xlam = np.where((k >= 0)[:, None], np.cumsum(xbar * dlam[:, None], axis=0)[np.maximum(k, 0)], 0.0)
    U = -np.exp(X @ beta)[:, None] * (X * lam[:, None] - xlam)
    U[d == 1] += X[d == 1] - xbar[ev]
    return beta, info, U * w[:, None]


def cox_time(t, d, A, w, g):
    """Weighted Cox regression with a treatment effect beta0 + beta1 g(t), Breslow ties. The risk-set sums depend on the
    arm only, so the fit runs on the arm totals at the event times. Returns beta, the information and the score residuals."""
    ut = np.unique(t[d == 1])
    G = np.column_stack([np.ones(len(ut)), g(ut)])
    ev, Ae, we = np.searchsorted(ut, t[d == 1]), A[d == 1], w[d == 1]
    Dk = {a: np.bincount(ev[Ae == a], weights=we[Ae == a], minlength=len(ut)) for a in (0, 1)}
    order = np.argsort(t, kind='mergesort')
    first = np.searchsorted(t[order], ut, side='left')
    W = {a: np.cumsum((w * (A == a))[order][::-1])[::-1][first] for a in (0, 1)}
    D = Dk[0] + Dk[1]

    def parts(b):
        e = np.exp(G @ b)
        s0 = W[0] + W[1] * e
        pr = W[1] * e / s0
        info = ((D * pr * (1 - pr))[:, None, None] * G[:, :, None] * G[:, None, :]).sum(0)
        return float(Dk[1] @ (G @ b) - D @ np.log(s0)), ((Dk[1] - D * pr)[:, None] * G).sum(0), info, e, s0, pr

    beta = newton(parts, 2)
    _, _, info, e, s0, pr = parts(beta)
    dlam = D / s0
    C1 = np.cumsum(((1 - pr) * e * dlam)[:, None] * G, axis=0)
    C0 = np.cumsum((-pr * dlam)[:, None] * G, axis=0)
    k = np.searchsorted(ut, t, side='right') - 1
    U = -np.where((A == 1)[:, None], C1[np.maximum(k, 0)], C0[np.maximum(k, 0)])
    U[k < 0] = 0.0
    U[d == 1] += (A[d == 1] - pr[ev])[:, None] * G[ev]
    return beta, info, U * w[:, None]


def cluster_cov(M, person):
    """Covariance of the person sums of the rows of M (the convention of estimation_core.cluster_se)."""
    code = pd.factorize(np.asarray(person), sort=True)[0]
    M = np.asarray(M, float).reshape(len(code), -1)
    S = np.zeros((code.max() + 1, M.shape[1]))
    np.add.at(S, code, M)
    S -= S.mean(0)
    return S.T @ S * len(S) / max(len(S) - 1, 1)


def sandwich(fit, person):
    beta, info, U = fit
    infl = U @ np.linalg.inv(info)
    return beta, cluster_cov(infl, person), infl


def ratio(b, se):
    return np.exp(b), np.exp(b - Z95 * se), np.exp(b + Z95 * se), float(2 * norm.sf(abs(b / se)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out


# ---------------------------------------------------------------------------- local estimates and the global hazard ratio
def implied(NC, t, e, A, v, person, tau, sign, hr, infl_b):
    """Local arm risks (weights v) and the effect implied by the global hazard ratio at the local comparator risk, with
    influence contributions (rows)."""
    r0, d0 = NC.km_arm(t, e, v, 0, tau, A)
    r1, d1 = NC.km_arm(t, e, v, 1, tau, A)
    s = (1.0 - r0) ** hr
    r1_cox = 1.0 - s
    d1_cox = hr * (1.0 - r0) ** (hr - 1.0) * d0 - s * np.log(1.0 - r0) * hr * infl_b
    return dict(r0=r0, r1=r1, r1_cox=r1_cox, local=sign * (r0 - r1), cox=sign * (r0 - r1_cox),
                d_local=sign * (d0 - d1), d_cox=sign * (d0 - d1_cox), d_gap=d1 - d1_cox)


def analyse(outcome, analysis, grid, NC, tau):
    coordinate, sign = MAIN[outcome][0], SIGN[outcome]
    L = np.load(Path.home() / ('%s_population_work' % outcome) / ('labelled_%s.npz' % analysis))
    t, e, A = L['time_days'].astype(float), L['event'].astype(int), L['A'].astype(int)
    w, person = L['overlap_weight'].astype(float), L['person_id'].astype(np.int64)
    with open(Path.home() / ('%s_subgroup_and_individual_work' % outcome) / ('local_%s.pkl' % analysis), 'rb') as f:
        z = np.asarray(pickle.load(f)['coordinates'][coordinate]['z'], float)
    assert len(z) == len(t) and set(np.unique(A)) == {0, 1}
    tc, ec = np.minimum(t, tau), e * (t <= tau)
    row = dict(outcome=outcome, analysis=analysis, horizon_days=tau)
    # one global hazard ratio
    beta, V, infl = sandwich(cox_fixed(tc, ec, A[:, None], w), person)
    hr = float(np.exp(beta[0]))
    row.update(zip(('hr', 'hr_lo', 'hr_hi', 'hr_p'), ratio(beta[0], np.sqrt(V[0, 0]))))
    # proportional hazards over follow-up
    centre = np.average(np.log(np.maximum(tc[ec == 1], 1.0)), weights=w[ec == 1])
    bt, Vt, _ = sandwich(cox_time(tc, ec, A, w, lambda s: np.log(np.maximum(s, 1.0)) - centre), person)
    row['logtime_coef'], row['logtime_p'] = bt[1], ratio(bt[1], np.sqrt(Vt[1, 1]))[3]
    bh, Vh, _ = sandwich(cox_time(tc, ec, A, w, lambda s: (s > tau / 2).astype(float)), person)
    for lab, c in (('first_half', np.array([1.0, 0.0])), ('second_half', np.array([1.0, 1.0]))):
        row.update(zip(('hr_' + lab, 'hr_%s_lo' % lab, 'hr_%s_hi' % lab), ratio(c @ bh, np.sqrt(c @ Vh @ c))[:3]))
    row['halves_p'] = ratio(bh[1], np.sqrt(Vh[1, 1]))[3]
    # effect modification along the main coordinate inside the Cox model
    zs = (z - z.mean()) / z.std()
    bz, Vz, _ = sandwich(cox_fixed(tc, ec, np.column_stack([A, zs, A * zs]), w), person)
    row.update(zip(('coordinate_hr_ratio_per_sd', 'coordinate_hr_ratio_lo', 'coordinate_hr_ratio_hi', 'coordinate_p'),
                   ratio(bz[2], np.sqrt(Vz[2, 2]))))
    # population: product-limit effect against the global hazard ratio
    pop = implied(NC, t, e, A, w, person, tau, sign, hr, infl[:, 0])
    assert abs(abs(pop['local']) - abs(float(L['theta'][0]))) < 1e-12, (analysis, 'population estimate')
    row.update(product_limit_effect_pp=100 * pop['local'], cox_effect_pp=100 * pop['cox'],
               population_gap_p=float(2 * norm.sf(abs(pop['r1'] - pop['r1_cox'])
                                                  / np.sqrt(cluster_cov(pop['d_gap'], person)[0, 0]))))
    # individual: the 81 anchors of decision_grid.csv
    g = grid.loc[grid.comparison.eq(analysis)].sort_values('quantile').reset_index(drop=True)
    assert len(g) == 81 and g.status.eq('OK').all() and g.h.nunique() == 1, analysis
    assert np.abs(np.quantile(z, g['quantile'].to_numpy()) - g.anchor_z.to_numpy()).max() < 1e-9, (analysis, 'anchors')
    local, gaps, check = [], {}, []
    for r in g.itertuples():
        x = implied(NC, t, e, A, w * np.exp(-0.5 * ((z - r.anchor_z) / r.h) ** 2), person, tau, sign, hr, infl[:, 0])
        se_local = float(np.sqrt(cluster_cov(x['d_local'], person)[0, 0]))
        check.append((abs(x['r0'] - r.control_risk), abs(x['r1'] - r.treatment_risk), abs(100 * x['local'] - r.effect_pp),
                      abs(100 * se_local / ((r.hi_pp - r.lo_pp) / (2 * Z95)) - 1)))
        se_cox = float(np.sqrt(cluster_cov(x['d_cox'], person)[0, 0]))
        se_diff = float(np.sqrt(cluster_cov(x['d_local'] - x['d_cox'], person)[0, 0]))
        local.append(dict(outcome=outcome, analysis=analysis, quantile=r.quantile, anchor_z=r.anchor_z, h=r.h,
                          control_risk=x['r0'], local_effect_pp=r.effect_pp, local_lo_pp=r.lo_pp, local_hi_pp=r.hi_pp,
                          pp_effect_pp=r.PP_fixed_effect_pp, pp_lo_pp=r.PP_fixed_lo_pp, pp_hi_pp=r.PP_fixed_hi_pp,
                          cox_effect_pp=100 * x['cox'], cox_lo_pp=100 * (x['cox'] - Z95 * se_cox),
                          cox_hi_pp=100 * (x['cox'] + Z95 * se_cox), difference_pp=100 * (x['local'] - x['cox']),
                          difference_se_pp=100 * se_diff))
        if any(abs(r.quantile - q) < 1e-9 for q in TEST_QUANTILES):
            gaps[r.quantile] = (x['r1'] - x['r1_cox'], x['d_gap'])
    check = np.array(check)
    assert check[:, :3].max() < 1e-9 and check[:, 3].max() < 1e-6, (analysis, 'local estimates differ', check.max(0))
    assert len(gaps) == len(TEST_QUANTILES)
    gap = np.array([gaps[q][0] for q in sorted(gaps)])
    S = cluster_cov(np.column_stack([gaps[q][1] for q in sorted(gaps)]), person)
    stat = float(gap @ np.linalg.solve(S, gap))
    corr = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    lt = pd.DataFrame(local)
    worst = int(np.argmax(np.abs(lt.difference_pp)))
    row.update(local_test_chi2=stat, local_test_df=len(gap), local_test_p=float(chi2.sf(stat, len(gap))),
               local_test_condition=float(np.linalg.cond(corr)),
               largest_difference_pp=float(lt.difference_pp[worst]), largest_difference_quantile=float(lt['quantile'][worst]),
               anchors_cox_outside_local_ci=int(((lt.cox_effect_pp < lt.local_lo_pp)
                                                  | (lt.cox_effect_pp > lt.local_hi_pp)).sum()),
               check_max_abs_risk_difference=float(check[:, :2].max()), check_max_rel_se_difference=float(check[:, 3].max()))
    return row, local


def main():
    rows, local = [], []
    for outcome in ('kidney', 'cvd', 'weight'):
        NC, tau = core(outcome), int(constant(outcome, 'HORIZON_DAYS'))
        grid = pd.read_csv(BASE / outcome / 'subgroup_and_individual' / 'results' / 'decision_grid.csv')
        suffix = MAIN[outcome][1]
        names = sorted(c for c in grid.comparison.unique() if c.endswith(suffix))
        ok = grid.loc[grid.status.eq('OK')]
        assert np.allclose(ok.effect_pp, 100 * SIGN[outcome] * (ok.control_risk - ok.treatment_risk), atol=1e-9), outcome
        for analysis in names:
            r, l = analyse(outcome, analysis, grid, NC, tau)
            rows.append(r)
            local += l
            print('%-36s HR %.3f (%.3f-%.3f) | log-time P %.3f | coordinate P %.3f | local test P %.4f' % (
                analysis, r['hr'], r['hr_lo'], r['hr_hi'], r['logtime_p'], r['coordinate_p'], r['local_test_p']),
                flush=True)
    out = pd.DataFrame(rows)
    assert len(out) == 10, len(out)
    for col in ('logtime_p', 'coordinate_p', 'local_test_p'):
        out[col + '_holm'] = holm(out[col])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / 'cox_comparison.csv', index=False)
    pd.DataFrame(local).to_csv(RESULTS / 'cox_local.csv', index=False)


if __name__ == '__main__':
    main()
