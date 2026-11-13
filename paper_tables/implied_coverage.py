"""Implied coverage of the PP intervals with fixed transport weights, for every reported result (aggregate output).

The fixed-weight variance treats the transport weights as known; the honest variance also carries their estimation.
With the honest standard error as the reference for the true standard deviation of the PP estimate, the fixed 95%
interval (estimate +/- 1.96 SE_fixed) covers the truth with probability 2 Phi(1.96 SE_fixed / SE_honest) - 1. The truth
is unknown in real data, so this is the coverage implied by the two variance conventions of the same estimate, not an
observed coverage. Results: population effects (every target), subgroup levels, and the 81 anchors of the main
coordinate (main bandwidth; ratio of the CI widths).
Writes results/implied_coverage.csv. Run from AoU_GLP1_analysis/: python3 -B paper_tables/implied_coverage.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

BASE = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'
OUTCOMES = ('kidney', 'cvd', 'weight')
Z = norm.ppf(0.975)


def implied(ratio):
    return 100.0 * (2.0 * norm.cdf(Z * np.asarray(ratio, float)) - 1.0)


def main_analysis(c):
    return not c.endswith(('_ge5', '_ge10'))


rows = []
for o in OUTCOMES:
    pp = pd.read_csv(BASE / o / 'population' / 'results' / 'pp.csv')
    se = pp.pivot(index='comparison', columns='variance', values='se_pct').rename(columns=lambda v: v.split('_')[0])
    for c, r in se.iterrows():
        rows.append(dict(outcome=o, kind='population', comparison=c, se_ratio=r['fixed'] / r['honest']))
    sub = pd.read_csv(BASE / o / 'subgroup_and_individual' / 'results' / 'subgroup_levels.csv')
    for r in sub.itertuples():
        if np.isfinite(r.PP_fixed_se_pp) and np.isfinite(r.PP_honest_se_pp):
            rows.append(dict(outcome=o, kind='subgroup', comparison=r.comparison, family=r.family, level=r.level,
                             gate_passed=bool(r.gate_passed), se_ratio=r.PP_fixed_se_pp / r.PP_honest_se_pp))
    grid = pd.read_csv(BASE / o / 'subgroup_and_individual' / 'results' / 'decision_grid.csv')
    for r in grid.itertuples():
        rows.append(dict(outcome=o, kind='local', comparison=r.comparison, quantile=r.quantile,
                         se_ratio=(r.PP_fixed_hi_pp - r.PP_fixed_lo_pp) / (r.PP_honest_hi_pp - r.PP_honest_lo_pp)))
t = pd.DataFrame(rows)
assert t.se_ratio.notna().all() and (t.se_ratio > 0).all()
t['implied_coverage_pct'] = implied(t.se_ratio)
RESULTS.mkdir(parents=True, exist_ok=True)
t.to_csv(RESULTS / 'implied_coverage.csv', index=False)

print('subgroup families:', sorted(set(t.family.dropna().astype(str))))
checks = {}
for o in OUTCOMES:
    x = t[t.outcome.eq(o) & t.kind.eq('population')]
    for r in x.itertuples():
        print('P %s %-34s %.4f %.1f' % (o[0], r.comparison, r.se_ratio, r.implied_coverage_pct))
        checks['P'] = checks.get('P', 0) + round(r.implied_coverage_pct, 1)
for o in OUTCOMES:
    x = t[t.outcome.eq(o) & t.kind.eq('local') & t.comparison.map(main_analysis)]
    for c, d in x.groupby('comparison', sort=False):
        dec = d[np.isclose(d['quantile'] * 10, np.round(d['quantile'] * 10))].sort_values('quantile')
        assert len(dec) == 9 and len(d) == 81, c
        print('L %s %-34s %s' % (o[0], c, ' '.join('%.1f' % v for v in dec.implied_coverage_pct)))
        checks['L'] = checks.get('L', 0) + sum(round(v, 1) for v in dec.implied_coverage_pct)
for o in OUTCOMES:
    x = t[t.outcome.eq(o) & t.kind.eq('subgroup') & t.comparison.map(main_analysis) & t.family.astype(str).str.startswith('prim')]
    for c, d in x.groupby('comparison', sort=False):
        print('S %s %-34s %s' % (o[0], c, ' | '.join('%s %.1f' % (r.level, r.implied_coverage_pct) for r in d.itertuples())))
        checks['S'] = checks.get('S', 0) + sum(round(v, 1) for v in d.implied_coverage_pct)
print('sums of the printed values:', ' '.join('%s %.1f' % kv for kv in checks.items()))
t['fam'] = t.family.fillna('').astype(str)
for (o, k, f), d in t[t.comparison.map(main_analysis)].groupby(['outcome', 'kind', 'fam'], sort=False):
    v = d.implied_coverage_pct
    print('R %-6s %-10s %-8s n %3d | ratio %.3f-%.3f | coverage min %.1f median %.1f max %.1f | below 93%%: %d' % (
        o, k, f[:8], len(d), d.se_ratio.min(), d.se_ratio.max(), v.min(), v.median(), v.max(), int((v < 93).sum())))
