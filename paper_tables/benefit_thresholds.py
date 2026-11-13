"""Sensitivity of the decision groups to the minimal clinically important difference (MCID) (aggregate output).

Main thresholds: the MCIDs of the analysis code (kidney outcome and MACE 1 percentage point, weight loss 5), with twice the
MCID for the no-large-difference group. Sensitivity: one lower and one higher MCID per outcome, half and one and a half
times the main value (kidney outcome and MACE 0.5 and 1.5 percentage points, weight loss 2.5 and 7.5), again with twice
the MCID for the no-large-difference group.
The groups are computed by the analysis code itself (benefit.run of each outcome's subgroup_and_individual folder, run in
its own process) with the MCID replaced; with the main thresholds the output must equal results/benefit.csv. Groups: beyond
MCID (tier 2), conclusive but not beyond MCID (tier 1 without tier 2), no large difference (tier 3 without tier 1),
unresolved. A row with a withheld group (1..20 episodes) is withheld entirely, as the four groups add up to 100%.
Writes results/benefit_thresholds.csv. Run from AoU_GLP1_analysis/: python3 -B paper_tables/benefit_thresholds.py
"""
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'
OUTCOMES = ('kidney', 'cvd', 'weight')
THRESHOLD_SETS = (('main', 1.0), ('lower', 0.5), ('higher', 1.5))     # multiples of the outcome's main MCID
GROUPS = ['beyond_mcid_pct', 'conclusive_not_beyond_mcid_pct', 'no_large_difference_pct', 'unresolved_pct']


def worker(outcome):
    """Runs in its own process: the outcome folder's modules (benefit, decision_support, ...) shadow the other outcomes'."""
    sys.path.insert(0, str(BASE / outcome / 'subgroup_and_individual'))
    import benefit
    from protocol import RESULTS_DIR
    grid = pd.read_csv(RESULTS_DIR / 'decision_grid.csv')
    summary = pd.read_csv(RESULTS_DIR / 'decision_summary.csv')
    main = benefit.MCID
    rows = []
    for comparison in benefit.COMPARISONS:
        if comparison.endswith(('_ge5', '_ge10')):
            continue
        for label, factor in THRESHOLD_SETS:
            benefit.MCID, benefit.LARGE = factor * main, 2.0 * factor * main
            with contextlib.redirect_stdout(io.StringIO()):
                out = benefit.run(comparison, grid, summary)
            assert out, comparison
            rows += [dict(r, outcome=outcome, threshold_set=label) for r in out]
    benefit.MCID, benefit.LARGE = main, 2.0 * main
    print(json.dumps(rows))


def main():
    rows = []
    for outcome in OUTCOMES:
        done = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', outcome], cwd=BASE,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        rows += json.loads(done.stdout)
    t = pd.DataFrame(rows)
    for outcome in OUTCOMES:      # the main thresholds reproduce the analysis code's own results exactly
        ref = pd.read_csv(BASE / outcome / 'subgroup_and_individual' / 'results' / 'benefit.csv')
        ref = ref[ref.role.eq('main')].set_index(['comparison', 'estimate']).sort_index()
        mine = t[t.outcome.eq(outcome) & t.threshold_set.eq('main')].set_index(['comparison', 'estimate']).sort_index()
        assert list(mine.index) == list(ref.index), outcome
        for col in ref.columns.drop('role'):
            a, b = mine[col].to_numpy(float), ref[col].to_numpy(float)
            assert np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True), (outcome, col)
    t['beyond_mcid_pct'] = t.category_meaningful_pct
    t['conclusive_not_beyond_mcid_pct'] = t.category_established_pct + t.category_real_but_small_pct
    t['no_large_difference_pct'] = t.category_no_large_difference_pct
    t['unresolved_pct'] = t.category_unresolved_pct
    withheld = t[GROUPS].isna().any(axis=1)
    t.loc[withheld, GROUPS] = np.nan
    ok = ~withheld
    assert np.allclose(t.loc[ok, GROUPS].sum(axis=1), 100.0, atol=1e-6)
    cols = ['outcome', 'comparison', 'threshold_set', 'mcid_pp', 'estimate', 'tier1_conclusive_pct'] + GROUPS + [
        'prevented_per_1000']
    RESULTS.mkdir(parents=True, exist_ok=True)
    t[cols].to_csv(RESULTS / 'benefit_thresholds.csv', index=False)
    view = t[t.estimate.isin(['noPP', 'PP_fixed'])][['comparison', 'threshold_set', 'mcid_pp', 'estimate'] + GROUPS]
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 200):
        print(view.round(2).to_string(index=False))
    print('rows', len(t), '| withheld rows', int(withheld.sum()), '| main thresholds reproduce benefit.csv')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(sys.argv[2])
    else:
        main()
