"""Share of simulation replicates whose standardized change of the PP estimate exceeds 1.96 in absolute value.

Under the transport condition, the standardized change (theta_fixed - theta) / sqrt(se0^2 - se_fixed^2) of the PP
estimate with fixed transport weights is approximately standard normal (Proposition 1(iv) of the article), so about
5% of replicates should exceed 1.96. The script reads the replicate files in results/ written by run_simulation.py and
run_simulation_extensions.py (replicates_*.csv, population effects, study cohort 4,000) and by
run_simulation_individual.py (individual_*.csv, kidney scale; population, subgroups, their difference and the anchors)
and writes results/standardized_change.csv, one row per scenario and target. No All of Us data are used.

    python3 -B standardized_change.py
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')


def exceedance(pp, cohort_only, se_cohort_only, se_pp):
    """Share (%) of replicates with |standardized change| > 1.96; undefined when se_pp >= se_cohort_only."""
    v = se_cohort_only ** 2 - se_pp ** 2
    z = (pp - cohort_only) / np.sqrt(v.where(v > 0))
    return dict(replicates=len(z), undefined=int(z.isna().sum()), exceed_pct=100 * float((z.abs() > 1.96).mean()),
                mean_z=float(z.mean()), sd_z=float(z.std()))


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, 'replicates_*.csv'))):
        d = pd.read_csv(f)
        rows.append(dict(simulation='population_4000', scenario=os.path.basename(f)[len('replicates_'):-4],
                         target='population', **exceedance(d.theta_fixed, d.theta, d.se0, d.se_fixed)))
    for f in sorted(glob.glob(os.path.join(RES, 'individual_*.csv'))):
        d = pd.read_csv(f)
        for target, g in d.groupby('target', sort=False):
            rows.append(dict(simulation='kidney_scale', scenario=os.path.basename(f)[len('individual_'):-4],
                             target=target, **exceedance(g.theta_fixed, g.theta_noPP, g.se_noPP, g.se_fixed)))
    out = pd.DataFrame(rows)
    out.round(4).to_csv(os.path.join(RES, 'standardized_change.csv'), index=False)
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
