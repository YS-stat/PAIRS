"""Step 6: individual benefit of the risk-localized estimates (main coordinate), noPP and PP.

Every labelled episode gets the local effect and its 95% CI of the step-5 grid (results/decision_grid.csv) at its own
coordinate value, interpolated as in step 5 (decision_support.py; outside the grid the end values are used). With the
two benefit thresholds of step 5, MCID and 2 x MCID (THRESHOLDS_PP), each episode is classified for noPP and both PP
variance conventions:
  tier 1      conclusive difference: the CI excludes 0. The favoured drug is the first-named drug when the lower limit
              is above 0 and the second-named drug when the upper limit is below 0;
  tier 2      conclusive clinically meaningful difference: the CI lies above MCID or below -MCID;
  tier 3      large difference excluded: the CI lies within (-2 x MCID, 2 x MCID);
  unresolved  neither tier 1 nor tier 3.
Exclusive categories: meaningful (tier 2), established (tier 1 only), real but small (tiers 1 and 3, not 2), no large
difference (tier 3 only) and unresolved. Impact of the tier-1 episodes: the share that initiated the drug not favoured
(treatment gap); the events prevented (weight: additional responders) per 1,000 initiators if those episodes had
initiated the favoured drug, the sum of their |effect| over all episodes; and the number needed to switch, 100 / mean
|effect| of those episodes. Pointwise intervals; shares are of labelled episodes; a share or a total that would reveal
1..20 episodes is not shown. A comparison whose outcome threshold is >=5% or >=10% (weight) is a sensitivity analysis;
every other comparison is a main analysis.
Check: the confident-benefit shares of step 5 (results/decision_summary.csv) are reproduced.
Output: results/benefit.csv.
"""
import time

import numpy as np
import pandas as pd

from decision_support import COMPARISONS, COORDINATE, GRID, THRESHOLDS_PP
from disclosure import AOU_SMALL_MAX, assert_aou_safe
from local_estimation import load, population_inputs
from prediction_powered_local import PP_LABELS
from protocol import RESULTS_DIR

ESTIMATES = [('noPP', '')] + [(lab, lab + '_') for lab in PP_LABELS.values()]
MCID, LARGE = THRESHOLDS_PP
assert LARGE == 2 * MCID


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def small(k):
    return 1 <= int(k) <= AOU_SMALL_MAX


def share(mask, base):
    """Percentage of the base episodes in mask; not shown when it would reveal 1..20 episodes."""
    m, n = int((mask & base).sum()), int(base.sum())
    return np.nan if n == 0 or small(m) or small(n - m) or small(n) else 100.0 * m / n


def run(comparison, grid, summary):
    d = grid[grid.comparison.eq(comparison)].sort_values('anchor_z')
    if len(d) != len(GRID) or not d.status.eq('OK').all():
        log(comparison, 'grid incomplete: no benefit')
        return []
    L, D = population_inputs(comparison)
    A = D['A'].astype(int)
    z = np.asarray(load('local_%s.pkl' % comparison)['coordinates'][COORDINATE]['z'], float)
    assert len(z) == len(A)
    every = np.ones(len(z), bool)
    rows = []
    for est, pre in ESTIMATES:
        lo, hi, effect = (np.interp(z, d.anchor_z, d[pre + c]) for c in ('lo_pp', 'hi_pp', 'effect_pp'))
        for t in THRESHOLDS_PP:
            ref = summary[summary.comparison.eq(comparison) & summary.threshold_pp.eq(t) & summary.estimate.eq(est)]
            assert len(ref) == 1, (comparison, t, est)
            ref = ref.confident_benefit_pct.iloc[0]
            assert pd.isna(ref) or abs(100 * (lo > t).mean() - ref) < 1e-9, (comparison, t, est)
        t1, t2, t3 = (lo > 0) | (hi < 0), (lo > MCID) | (hi < -MCID), (lo > -LARGE) & (hi < LARGE)
        switch = t1 & (A != np.where(lo > 0, 1, 0))
        k = int(switch.sum())
        rows.append(dict(
            comparison=comparison, role='sensitivity' if comparison.endswith(('_ge5', '_ge10')) else 'main',
            mcid_pp=MCID, estimate=est,
            tier1_conclusive_pct=share(t1, every), tier1_favours_first_pct=share(lo > 0, every),
            tier1_favours_second_pct=share(hi < 0, every), tier2_meaningful_pct=share(t2, every),
            tier3_no_large_difference_pct=share(t3, every), unresolved_pct=share(~t1 & ~t3, every),
            category_meaningful_pct=share(t2, every), category_established_pct=share(t1 & ~t2 & ~t3, every),
            category_real_but_small_pct=share(t1 & t3 & ~t2, every),
            category_no_large_difference_pct=share(t3 & ~t1, every), category_unresolved_pct=share(~t1 & ~t3, every),
            treatment_gap_pct=share(switch, t1),
            prevented_per_1000=np.nan if small(k) else 1000.0 * (np.abs(effect[switch]) / 100).sum() / len(z),
            number_needed_to_switch=100.0 / np.abs(effect[switch]).mean() if k > AOU_SMALL_MAX else np.nan))
    log(comparison, 'benefit done')
    return rows


if __name__ == '__main__':
    grid = pd.read_csv(RESULTS_DIR / 'decision_grid.csv')
    summary = pd.read_csv(RESULTS_DIR / 'decision_summary.csv')
    out = pd.DataFrame([r for c in COMPARISONS for r in run(c, grid, summary)])
    assert_aou_safe(out, 'benefit').to_csv(RESULTS_DIR / 'benefit.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(out.round(1).to_string(index=False))
    log('benefit done')
