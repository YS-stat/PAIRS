"""Summary of the individual-level coverage simulation: reads results/individual_<scenario>.csv written by
run_simulation_individual.py, writes results/summary_individual.csv and prints a table.

For every target (the population estimate, the two eGFR levels and their difference, each of the nine anchors, and the
anchors pooled) and every estimate (noPP, PP with fixed transport weights, PP with honest transport weights):
coverage of the 95% CI (estimate +/- 1.96 SE) with its Monte Carlo SE (clustered by replicate, since the anchors of
a replicate are correlated), bias, mean SE / SD of the errors, claimed narrowing (1 - mean PP SE / mean noPP SE) and
real narrowing (1 - SD of the PP errors / SD of the noPP errors). An error is the distance of an estimate to the
replicate's own truth. The pooled anchor row averages the per-anchor narrowing.
"""
import os

import numpy as np
import pandas as pd

import run_simulation_individual as sim

HERE = os.path.dirname(os.path.abspath(__file__))
ESTIMATES = ('noPP', 'fixed', 'honest')


def measures(g):
    row = dict(replicates=int(g.rep.nunique()), estimates=len(g), truth_pp=100 * g.truth.mean())
    err = {e: g['theta_' + e] - g.truth for e in ESTIMATES}
    for e in ESTIMATES:
        cover = (err[e].abs() <= 1.96 * g['se_' + e]).astype(float)
        by_rep = cover.groupby(g.rep).mean()
        row['coverage_' + e] = cover.mean()
        row['coverage_mcse_' + e] = by_rep.std() / np.sqrt(len(by_rep))
        row['bias_pp_' + e] = 100 * err[e].mean()
        row['se_over_sd_' + e] = g['se_' + e].mean() / err[e].std()
        if e in ('fixed', 'honest'):
            row['claimed_narrowing_' + e] = 1 - g['se_' + e].mean() / g.se_noPP.mean()
            row['real_narrowing_' + e] = 1 - err[e].std() / err['noPP'].std()
    return row


rows = []
for scenario in sim.SCENARIOS:
    path = os.path.join(HERE, 'results', 'individual_%s.csv' % scenario)
    if not os.path.exists(path):
        continue
    d = pd.read_csv(path)
    ok = d[d.status.eq('OK')]
    ind = d[d.target.eq('individual')]
    unsupported = ind.status.eq('LOCAL_DESIGN_UNSUPPORTED').groupby(ind.rep).any()
    bandwidths = ind.drop_duplicates('rep').h.value_counts().sort_index()
    info = dict(scenario=scenario, local_support=float(1 - unsupported.mean()),
                h_distribution=' '.join('%s:%d' % (h, k) for h, k in bandwidths.items()))
    for target, level in (('population', None), ('subgroup', 'eGFR_lt60'), ('subgroup', 'eGFR_ge60'),
                          ('subgroup_difference', 'eGFR_lt60_minus_ge60')):
        g = ok[ok.target.eq(target) & (ok.level.eq(level) if level else True)]
        rows.append(dict(info, target=target if level is None else level, **measures(g)))
    local = ok[ok.target.eq('individual')]
    per_anchor = []
    for q, g in local.groupby('quantile'):
        r = dict(info, target='anchor_q%02d' % round(100 * q), local_ess=float(np.minimum(g.ess_A1, g.ess_A0).mean()),
                 both_sources=float(g.sources_fixed.str.contains('[+]', regex=True).mean()), **measures(g))
        per_anchor.append(r)
    pooled = dict(info, target='anchors_pooled', **measures(local))
    for e in ('fixed', 'honest'):
        for k in ('claimed_narrowing_', 'real_narrowing_'):
            pooled[k + e] = float(np.mean([r[k + e] for r in per_anchor]))
    rows += per_anchor + [pooled]
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, 'results', 'summary_individual.csv'), index=False)
for scenario, s in out.groupby('scenario', sort=False):
    print()
    print('%s: local design supported in %.0f%% of replicates; bandwidth %s'
          % (scenario, 100 * s.local_support.iloc[0], s.h_distribution.iloc[0]))
    print('%-21s %5s %7s | %-21s | %-21s | %-21s | %-13s | %-13s'
          % ('target', 'reps', 'truth', 'noPP cov (SE/SD)', 'fixed cov (SE/SD)', 'honest cov (SE/SD)',
             'fixed cl/real', 'honest cl/real'))
    for _, r in s.iterrows():
        print('%-21s %5d %7.3f | %.3f+-%.3f (%.3f) | %.3f+-%.3f (%.3f) | %.3f+-%.3f (%.3f) | '
              '%5.1f / %5.1f | %5.1f / %5.1f'
              % (r.target, r.replicates, r.truth_pp,
                 r.coverage_noPP, r.coverage_mcse_noPP, r.se_over_sd_noPP,
                 r.coverage_fixed, r.coverage_mcse_fixed, r.se_over_sd_fixed,
                 r.coverage_honest, r.coverage_mcse_honest, r.se_over_sd_honest,
                 100 * r.claimed_narrowing_fixed, 100 * r.real_narrowing_fixed,
                 100 * r.claimed_narrowing_honest, 100 * r.real_narrowing_honest))
