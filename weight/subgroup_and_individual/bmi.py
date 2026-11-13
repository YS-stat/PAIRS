"""Main localization coordinate: baseline body mass index (BMI), the World Health Organization measure of obesity
severity, on the log scale. No outcome of this study enters the coordinate.

BMI is that of the cohort code (bmi0: the baseline weight divided by the squared height, else the latest recorded BMI in
the 90 days before the index date); every eligible episode has one, since a BMI of 30 or more is an eligibility
criterion. The coordinate is log(BMI), standardized with the labelled mean and standard deviation of the comparison, as
every coordinate is; its quantile anchors are BMI quantiles and are reported in kg/m2. No published equation predicts
the weight-loss response from baseline data alone, so the main coordinate is the obesity-severity axis along which
anti-obesity drugs are indicated, not a risk score.
"""
import db_dtypes  # noqa: F401  (the BigQuery date type of the cohort tables)
import numpy as np
import pandas as pd

from protocol import pair_of

from config import POOL_SOURCES, WORK_DIR as POPULATION_WORK  # noqa: E402  (weight/population)

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WHO_CLASSES = dict(class_I=(30, 35), class_II=(35, 40), class_III=(40, np.inf))   # kg/m2, lower limit included


def cohort_rows(run):
    """Cohort table of a run."""
    return pd.read_parquet(POPULATION_WORK / ('cohort_%s' % run) / 'baseline_X.parquet')


class Coordinate:
    """The BMI coordinate of every analysis."""

    def __init__(self):
        self.labelled, self.unlabelled = cohort_rows('labelled'), cohort_rows('unlabelled')

    @staticmethod
    def rows(table, pair, episode_ids):
        t = table.loc[table.pair_id.eq(pair)].drop_duplicates('episode_id').set_index('episode_id')
        return t.loc[episode_ids]

    def __call__(self, comparison):
        """Standardized log-BMI coordinate of the labelled rows and of the pool rows of population_inputs (source 1,
        then CDR v9), with BMI itself and a summary of its distribution."""
        L, pair = np.load(POPULATION_WORK / ('labelled_%s.npz' % comparison)), pair_of(comparison)
        S1 = np.load(POPULATION_WORK / ('cohort_unlabelled_%s.npz' % pair))
        U = np.load(POPULATION_WORK / ('unlabelled_%s.npz' % pair))
        lab = self.rows(self.labelled, pair, L['episode_id'])
        pool = pd.concat([self.rows(self.labelled, pair, S1['episode_id']),
                          self.rows(self.unlabelled, pair, U['episode_id'][np.isin(U['source'], POOL_SOURCES)])])
        bmi, bmi_pool = (pd.to_numeric(x.bmi0, errors='coerce').to_numpy(float) for x in (lab, pool))
        assert np.isfinite(bmi).all() and np.isfinite(bmi_pool).all(), ('BMI missing', comparison)
        assert min(bmi.min(), bmi_pool.min()) >= 30, ('BMI below the eligibility limit', comparison)
        eta, eta_pool = np.log(bmi), np.log(bmi_pool)
        mu, sd = float(eta.mean()), float(eta.std())
        summary = dict(labelled_rows=len(lab), pool_rows=len(pool), log_bmi_mean=mu, log_bmi_sd=sd)
        for name, x in (('labelled', bmi), ('pool', bmi_pool)):
            for q in QUANTILES:
                summary['bmi_%s_q%02d' % (name, round(100 * q))] = float(np.quantile(x, q))
        for name, (lo, hi) in WHO_CLASSES.items():
            summary['labelled_share_' + name] = float(((bmi >= lo) & (bmi < hi)).mean())
        return dict(z=(eta - mu) / sd, z_pool=(eta_pool - mu) / sd, bmi=bmi, bmi_pool=bmi_pool,
                    episode=lab.index.to_numpy(), episode_pool=pool.index.to_numpy(), inputs=summary)
