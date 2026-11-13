"""Summary of the coverage simulation: reads results/replicates_<scenario>.csv written by run_simulation.py, writes
results/summary.csv and prints a table. Coverage = share of replicates whose 95% CI (estimate +/- 1.96 SE) contains
the true overlap-weighted risk difference. Rule-of-thumb narrowing = 1 - sqrt(1 - R2 E / (E + n)), with R2 of the
gradient-boosting predictor, E the summed transport effective sample size of the external sources and n the cohort."""
import os

import numpy as np
import pandas as pd

import run_simulation as ppsim

HERE = os.path.dirname(os.path.abspath(__file__))
THETA = ppsim.true_theta()
rows = []
for scenario in ppsim.SCENARIOS:
    path = os.path.join(HERE, 'results', 'replicates_%s.csv' % scenario)
    if not os.path.exists(path):
        continue
    d = pd.read_csv(path)
    n, (n1, s1), (n2, s2) = ppsim.SCENARIOS[scenario]
    ess = d.filter(like='ess_').sum(1)
    sd0 = d.theta.std()
    row = dict(scenario=scenario, reps=len(d), external_over_cohort=(n1 + n2) / n, shift=(s1, s2),
               pool_risk_shift=ppsim.POOL_RISK_SHIFT.get(scenario, 0.0),
               r2_hgb=d.r2_hgb.mean(), r2_ridge=d.r2_ridge.mean(),
               ess_fraction_s1=np.mean([d['ess_s1_a%d' % a] for a in (0, 1)]) / (n1 / 2),
               ess_fraction_s2=np.mean([d['ess_s2_a%d' % a] for a in (0, 1)]) / (n2 / 2),
               guard_rate=float((d.filter(like='guard_').sum(1) > 0).mean()),
               se_ratio_fixed_honest=float((d.se_fixed / d.se_honest).median()),
               rule_narrowing=float((1 - np.sqrt(1 - d.r2_hgb * ess / (ess + n))).mean()))
    for name, est, se in (('noPP', d.theta, d.se0), ('PP_fixed', d.theta_fixed, d.se_fixed),
                          ('PP_honest', d.theta_honest, d.se_honest)):
        cover = (np.abs(est - THETA) <= 1.96 * se)
        row['coverage_' + name] = cover.mean()
        row['coverage_mcse_' + name] = np.sqrt(cover.mean() * (1 - cover.mean()) / len(d))
        row['bias_pp_' + name] = 100 * (est.mean() - THETA)
        row['se_over_sd_' + name] = se.mean() / est.std()
        if name in ('PP_fixed', 'PP_honest'):
            row['claimed_narrowing_' + name] = 1 - se.mean() / d.se0.mean()
            row['real_narrowing_' + name] = 1 - est.std() / sd0
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, 'results', 'summary.csv'), index=False)
print('true theta (pp) %.3f' % (100 * THETA))
for _, r in out.iterrows():
    print()
    print('%s: reps %d, external/cohort %.2f, shift %s, pool risk shift %.1f, R2 hgb %.2f ridge %.2f, '
          'ESS fraction %.2f / %.2f, guard %.2f, SE fixed/honest %.3f, rule-of-thumb narrowing %.1f%%'
          % (r.scenario, r.reps, r.external_over_cohort, r['shift'], r.pool_risk_shift, r.r2_hgb, r.r2_ridge,
             r.ess_fraction_s1, r.ess_fraction_s2, r.guard_rate, r.se_ratio_fixed_honest, 100 * r.rule_narrowing))
    for name in ('noPP', 'PP_fixed', 'PP_honest'):
        extra = ('' if name == 'noPP' else '  narrowing claimed %.1f%% real %.1f%%'
                 % (100 * r['claimed_narrowing_' + name], 100 * r['real_narrowing_' + name]))
        print('  %-9s coverage %.3f (MC SE %.3f)  bias %+.3f pp  SE/SD %.3f%s'
              % (name, r['coverage_' + name], r['coverage_mcse_' + name], r['bias_pp_' + name],
                 r['se_over_sd_' + name], extra))
