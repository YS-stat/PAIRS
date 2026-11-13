"""Summary data of the article (aggregate only), written to AoU_GLP1_analysis/PAIRS_summary_data/:

  supplementary_data_1/covariate_concepts.csv  concept sets of the propensity-score covariates with OMOP concept ids
  supplementary_data_1/covariate_balance.csv   SMD of every design column, unweighted and overlap-weighted
  supplementary_data_2/local_effects.csv       every individualized estimate (all coordinates and bandwidths)
  supplementary_data_2/subgroup_levels.csv     every subgroup estimate (person and event counts removed)
  individualized_intervals.csv                 the 81 anchors of the main coordinate and bandwidth of every comparison
                                               (weight loss: every target), with the coordinate on its original scale,
                                               the cohort-only, PP and residualized PP estimates with 95% CIs and the
                                               decision group of each interval
  coordinate_scale.csv                         per comparison: mean and SD of the coordinate before standardization
Inputs: paper_tables/results (supplement_tables.py), the decision_grid.csv and benefit.csv of the three
subgroup_and_individual folders, weight/subgroup_and_individual/results/bmi_inputs.csv, and, read-only, the main
coordinates of the kidney outcome (CKD-PC) and MACE (PREVENT), recomputed by their own code to recover the mean and SD
of the logit risk. Checks: the recomputed coordinate equals the stored one; the decision groups of the anchors
reproduce the shares in benefit.csv; no count column is written.
Run from AoU_GLP1_analysis/: python3 paper_tables/summary_data.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RES = BASE / 'paper_tables' / 'results'
OUT = BASE / 'PAIRS_summary_data'
OUTCOMES = ('kidney', 'cvd', 'weight')
MCID = dict(kidney=1.0, cvd=1.0, weight=5.0)
COORDINATE = dict(kidney=('ckdpc', 'CKD-PC 3-year risk of kidney failure or 40% eGFR decline, %'),
                  cvd=('prevent', 'PREVENT 10-year total cardiovascular disease risk, %'),
                  weight=('bmi', 'baseline BMI, kg/m2'))
COUNT_LIKE = ('persons', 'n_A1', 'n_A0', 'events_A1', 'events_A0', 'arm_risks')
DESIGN_COUNTS = ('n_features', 'n_covariates_smd_ge_gate')      # numbers of design columns, not of persons
ESTIMATES = (('cohort_only', ''), ('pp', 'PP_fixed_'), ('pp_residualized', 'PP_honest_'))
GROUPS = ('beyond_mcid', 'conclusive', 'no_large_difference', 'unresolved')

SCALE_CODE = r'''
import json, pickle
import numpy as np
from {module} import Coordinate
from config import COMPARISONS
from protocol import WORK_DIR
c = Coordinate()
out = {{}}
for comparison in COMPARISONS:
    r = c(comparison)
    z = np.asarray(r['z'], float)
    p = np.asarray(r['pred'], float)
    eta = np.log(p / (1 - p))
    sd, mu = np.polyfit(z, eta, 1)
    stored = np.asarray(pickle.load(open(WORK_DIR / ('local_%s.pkl' % comparison), 'rb'))['coordinates']['{module}']['z'])
    out[comparison] = dict(mean=float(mu), sd=float(sd), n_check=int(len(z) == len(stored)),
                           max_abs_diff_stored=float(np.max(np.abs(stored - z))) if len(z) == len(stored) else None,
                           max_abs_fit_residual=float(np.max(np.abs(eta - mu - sd * z))))
print('SCALE' + json.dumps(out))
'''


def logit_scale(outcome):
    module = COORDINATE[outcome][0]
    r = subprocess.run([sys.executable, '-B', '-c', SCALE_CODE.format(module=module)],
                       cwd=BASE / outcome / 'subgroup_and_individual', capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith('SCALE')]
    assert r.returncode == 0 and lines, (outcome, r.stderr[-2000:])
    return json.loads(lines[-1][5:])


def group(lo, hi, mcid):
    t1 = (lo > 0) | (hi < 0)
    t2 = (lo > mcid) | (hi < -mcid)
    t3 = (lo > -2 * mcid) & (hi < 2 * mcid)
    return np.select([t2, t1 & ~t2, t3 & ~t1], ['beyond_mcid', 'conclusive', 'no_large_difference'], 'unresolved')


def scales():
    rows = []
    for outcome in ('kidney', 'cvd'):
        for comparison, s in logit_scale(outcome).items():
            assert s['n_check'] == 1 and s['max_abs_diff_stored'] < 1e-9 and s['max_abs_fit_residual'] < 1e-9, s
            rows.append(dict(outcome=outcome, comparison=comparison, coordinate=COORDINATE[outcome][0],
                             scale='logit of the predicted risk', mean=s['mean'], sd=s['sd']))
    b = pd.read_csv(BASE / 'weight' / 'subgroup_and_individual' / 'results' / 'bmi_inputs.csv')
    for _, r in b.iterrows():
        rows.append(dict(outcome='weight', comparison=r['comparison'], coordinate='bmi', scale='log BMI',
                         mean=float(r['log_bmi_mean']), sd=float(r['log_bmi_sd'])))
    return pd.DataFrame(rows)


def intervals(scale):
    out, checks = [], []
    for outcome in OUTCOMES:
        g = pd.read_csv(BASE / outcome / 'subgroup_and_individual' / 'results' / 'decision_grid.csv')
        s = scale[scale.outcome == outcome].set_index('comparison')
        for comparison, d in g.groupby('comparison', sort=False):
            assert len(d) == 81, (comparison, len(d))
            m, sd = s.loc[comparison, 'mean'], s.loc[comparison, 'sd']
            x = m + sd * d['anchor_z'].to_numpy()
            value = np.exp(x) if outcome == 'weight' else 100 / (1 + np.exp(-x))
            base, _, target = comparison.partition('_ge')
            row = pd.DataFrame(dict(outcome=outcome, comparison=base, weight_loss_target_pct=target and int(target),
                                    percentile=np.round(100 * d['quantile'].to_numpy()).astype(int),
                                    anchor_z=d['anchor_z'].to_numpy(), coordinate=COORDINATE[outcome][1],
                                    coordinate_value=value, bandwidth=d['h'].to_numpy(), status=d['status'].to_numpy(),
                                    comparator_risk=d['control_risk'].to_numpy(),
                                    target_risk=d['treatment_risk'].to_numpy()))
            ok = d['status'].eq('OK').to_numpy()
            for name, prefix in ESTIMATES:
                lo, hi = d[prefix + 'lo_pp'].to_numpy(), d[prefix + 'hi_pp'].to_numpy()
                row[name + '_effect_pp'] = d[prefix + ('effect_pp')].to_numpy()
                row[name + '_lo_pp'], row[name + '_hi_pp'] = lo, hi
                row[name + '_decision_group'] = np.where(ok, group(lo, hi, MCID[outcome]), '')
            out.append(row)
            checks.append((outcome, comparison, row))
    return pd.concat(out, ignore_index=True), checks


def check_benefit(checks):
    """Reproduce benefit.csv from the exported anchors: every study-cohort initiator gets the interval of its own
    coordinate value, interpolated linearly between the anchors (end values outside), as benefit.py does; returns the
    largest difference of the decision-group shares (percentage points) and the number of rows compared."""
    import pickle
    worst, matched = 0.0, 0
    cols = dict(beyond_mcid=['category_meaningful_pct'],
                conclusive=['category_established_pct', 'category_real_but_small_pct'],
                no_large_difference=['category_no_large_difference_pct'], unresolved=['category_unresolved_pct'])
    for outcome in OUTCOMES:
        b = pd.read_csv(BASE / outcome / 'subgroup_and_individual' / 'results' / 'benefit.csv')
        work = Path.home() / ('%s_subgroup_and_individual_work' % outcome)
        for _, comparison, row in [c for c in checks if c[0] == outcome]:
            z = np.asarray(pickle.load(open(work / ('local_%s.pkl' % comparison), 'rb'))['coordinates']
                           [COORDINATE[outcome][0]]['z'], float)
            d = row.sort_values('anchor_z')
            for name, label in (('cohort_only', 'noPP'), ('pp', 'PP_fixed'), ('pp_residualized', 'PP_honest')):
                ref = b[(b['comparison'] == comparison) & (b['estimate'] == label)]
                assert len(ref) == 1, (outcome, comparison, label, len(ref))
                lo = np.interp(z, d['anchor_z'], d[name + '_lo_pp'])
                hi = np.interp(z, d['anchor_z'], d[name + '_hi_pp'])
                share = pd.Series(group(lo, hi, MCID[outcome])).value_counts(normalize=True) * 100
                for grp, cs in cols.items():
                    worst = max(worst, abs(float(share.get(grp, 0.0)) - sum(float(ref[c].iloc[0]) for c in cs)))
                matched += 1
    return worst, matched


def write_readme(n):
    text = """# Summary data of the article (aggregate results only)

Aggregate results of the All of Us analyses of the article "Imperfect AI predictions across data sources reduce
uncertainty in individualized treatment decisions". No participant-level data and no counts of persons or events are
included; every estimate rests on study cohorts of more than 2,000 initiators. Written by paper_tables/summary_data.py.

## Supplementary Data 1
- covariate_concepts.csv: concept sets of the propensity-score covariates (outcome, concept set, component, OMOP domain,
  OMOP concept id).
- covariate_balance.csv: standardized mean difference of every design column of every comparison, unweighted and
  overlap-weighted.

## Supplementary Data 2
- local_effects.csv: every individualized estimate (81 anchors of the main coordinate with the main bandwidth; nine
  decile anchors of every coordinate and bandwidth), cohort only (no prefix), PP (PP_fixed_) and residualized PP
  (PP_honest_), with local diagnostics.
- subgroup_levels.csv: every subgroup estimate, cohort only, PP and residualized PP (person and event counts removed;
  the persons per subgroup are in Supplementary Tables 6-8).

## individualized_intervals.csv
One row per anchor: the 81 percentiles (10th to 90th) of the main coordinate in the study cohort of each comparison
(weight loss: of each target, 5, 10 or 15% weight loss), main bandwidth.
- comparison: first-named drug is the target drug (GLP1, GLP-1 RA; SGLT2, SGLT2i; DPP4_SU, DPP-4i or SU).
- coordinate_value: the coordinate at the anchor on its original scale: CKD-PC predicted 3-year risk (%) for the kidney
  outcome, PREVENT predicted 10-year total cardiovascular disease risk (%) for MACE, baseline BMI (kg/m2) for weight
  loss. anchor_z is the standardized coordinate (coordinate_scale.csv gives the mean and SD used).
- comparator_risk, target_risk: locally weighted risks at the anchor (kidney outcome and MACE: 3-year risk; weight loss:
  probability of reaching the target by day 365).
- effect_pp: kidney outcome and MACE, risk under the comparator minus risk under the target drug (positive favours the
  target drug); weight loss, probability under the target minus under the comparator (positive favours the target).
- cohort_only_, pp_, pp_residualized_: estimate and 95% CI in percentage points.
- decision_group (MCID 1 percentage point for the kidney outcome and MACE, 5 for weight loss): beyond_mcid, the CI
  lies above the MCID or below minus the MCID; conclusive, the CI excludes 0 but is not beyond the MCID;
  no_large_difference, the CI includes 0 and lies within plus and minus twice the MCID; unresolved, otherwise.
- status: OK when the anchor passed the design gates of the article (other anchors have no decision group).

To place a new patient: compute the coordinate from baseline covariates with the published equation (CKD-PC, PREVENT)
or the baseline BMI, find the nearest anchor of the comparison, and read its interval. Patients outside the 10th to
90th percentile of the study cohort are outside the supported range. The intervals describe initiators of the study
cohort with a similar coordinate; they are not person-specific predictions.

Rows: ROWS_N.
""".replace("ROWS_N", str(n))
    (OUT / 'README.md').write_text(text)


if __name__ == '__main__':
    (OUT / 'supplementary_data_1').mkdir(parents=True, exist_ok=True)
    (OUT / 'supplementary_data_2').mkdir(parents=True, exist_ok=True)
    for f in ('covariate_concepts', 'covariate_balance'):
        pd.read_csv(RES / (f + '.csv')).to_csv(OUT / 'supplementary_data_1' / (f + '.csv'), index=False)
    pd.read_csv(RES / 'local_effects.csv').to_csv(OUT / 'supplementary_data_2' / 'local_effects.csv', index=False)
    sub = pd.read_csv(RES / 'subgroup_levels.csv')
    sub.drop(columns=[c for c in COUNT_LIKE if c in sub]).to_csv(OUT / 'supplementary_data_2' / 'subgroup_levels.csv',
                                                                   index=False)
    scale = scales()
    scale.to_csv(OUT / 'coordinate_scale.csv', index=False)
    iv, checks = intervals(scale)
    iv.to_csv(OUT / 'individualized_intervals.csv', index=False)
    write_readme(len(iv))
    # checks (printed as aggregate diagnostics only)
    for f in sorted(OUT.rglob('*.csv')):
        cols = list(pd.read_csv(f, nrows=0).columns)
        bad = [c for c in cols if (c in COUNT_LIKE or c.startswith(('n_', 'events'))) and c not in DESIGN_COUNTS]
        assert not bad, (f, bad)
    worst, matched = check_benefit(checks)
    print('decision-group shares vs benefit.csv: %d comparison x estimate rows, max abs difference %.10f pct points'
          % (matched, worst))
    print('coordinate check passed for', ', '.join(scale.comparison[scale.outcome != 'weight']))
    print(iv.groupby(['outcome']).size().to_string())
    print('files:', ', '.join(str(f.relative_to(OUT)) for f in sorted(OUT.rglob('*') ) if f.is_file()))
