"""TARGET reporting items 10-12 for the paper (aggregate outputs only).

Reads, without changing them, the labelled analysis files and cohort tables of the final analysis folders (helpers of
supplement_tables.py) and writes to paper_tables/results/:
  target_followup_end.csv   per comparison and arm: initiators, median follow-up, and how follow-up ended (outcome,
                            death, switch to the target drug, end of the observation period, administrative end,
                            horizon reached, other), counts and shares
  target_missing_by_drug.csv  share of missing values of the continuous baseline covariates by drug, for every
                            comparison the drug is part of
Follow-up is read up to the horizon of the effect (weight loss: day 365, although follow-up runs to 1,095 days). The
end of follow-up is attributed by comparing the follow-up time with the days from the index date to each candidate
end date (tolerance 1 day, because follow-up starts on the day after the index date); ties are resolved in the order
death, switch, end of observation, administrative end.
Disclosure (All of Us policy): a count of 1..20 is written as <=20 and a share that rests on 1..20 initiators is withheld;
the reasons for the end of follow-up of an arm add up to 100%, so when one of them is withheld the others are coarsened
to a count rounded to the nearest 10 (at least 30) and marked ~, as in supplement_tables.py.
Run from AoU_GLP1_analysis/: python3 paper_tables/target_reporting.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import db_dtypes  # noqa: F401  (the dbdate columns of the cohort tables)
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from supplement_tables import CONTINUOUS, OUTCOMES, SMALL, coarse, comparisons, labelled, share, small, work  # noqa: E402

RESULTS = Path(__file__).resolve().parent / 'results'
HORIZON = dict(kidney=1095, cvd=1095, weight=365)
ADMIN_END = np.datetime64('2024-09-30')
DRUGS = dict(GLP1='GLP-1 RA', SGLT2='SGLT2i', DPP4_SU='DPP-4i/SU', SEMAGLUTIDE='semaglutide',
             LIRAGLUTIDE='liraglutide', DULAGLUTIDE='dulaglutide', PHENTERMINE='phentermine')
REASONS = ('outcome', 'death', 'switch', 'end_of_observation', 'administrative_end', 'horizon', 'other')


def arms(comparison):
    target, comparator = comparison.split('_vs_')
    return DRUGS[target], DRUGS[comparator]


def count(k):
    return k if k == 0 or k > SMALL else '<=20'


def rows_of(outcome, comparison, cohort):
    f = labelled(outcome, comparison)
    ids = f['episode_id'].astype(str)
    x = cohort[cohort['pair_id'] == comparison].drop_duplicates('episode_id').set_index('episode_id')
    assert pd.Index(ids).isin(x.index).all(), comparison
    return f, x.loc[ids]


def end_reasons(outcome, comparison, cohort):
    f, x = rows_of(outcome, comparison, cohort)
    t, e, A = f['time_days'].astype(float), f['event'].astype(int), f['A'].astype(int)
    index = pd.to_datetime(x['index_date']).to_numpy().astype('datetime64[D]')

    def days(values):
        diff = pd.to_datetime(values, errors='coerce').to_numpy().astype('datetime64[D]') - index
        return np.where(np.isnat(diff), np.nan, diff.astype('timedelta64[D]').astype(float))
    candidates = [('death', days(x['death_date'])), ('switch', days(x['switch_date'])),
                  ('end_of_observation', days(x['obs_end'])), ('administrative_end', (ADMIN_END - index).astype(float))]
    reason = np.full(len(t), 'other', dtype=object)
    reason[(e == 1) & (t <= HORIZON[outcome])] = 'outcome'          # events after the horizon do not count
    open_ = (reason != 'outcome') & (t < HORIZON[outcome] - 1)
    reason[(reason != 'outcome') & ~open_] = 'horizon'
    for name, d in candidates:
        hit = open_ & np.isfinite(d) & (np.abs(d - t) <= 1)
        reason[hit] = name
        open_ &= ~hit
    out = []
    for a, drug in zip((1, 0), arms(comparison)):
        g = A == a
        row = dict(outcome=outcome, comparison=comparison, arm='target' if a == 1 else 'comparator', drug=drug,
                   initiators=count(int(g.sum())),
                   median_followup_days=float(np.median(np.minimum(t[g], HORIZON[outcome]))))
        assert sum(int((reason[g] == r).sum()) for r in REASONS) == int(g.sum())
        n, k = int(g.sum()), {r: int((reason[g] == r).sum()) for r in REASONS}
        block = any(small(v) for v in k.values())           # complementary coarsening of the block
        for r in REASONS:
            withheld = small(k[r]) or small(n - k[r])
            row[r + '_n'] = '<=20' if withheld else (k[r] if k[r] == 0 or not block else '~%d' % coarse(k[r]))
            row[r + '_pct'] = '<=20' if withheld else ('0.0' if k[r] == 0 else (
                '~%.0f' % (100.0 * coarse(k[r]) / n) if block else '%.1f' % (100.0 * k[r] / n)))
        out.append(row)
    return out


def missing_by_drug(outcome, cohort):
    out = []
    for comparison in comparisons(outcome):
        f, x = rows_of(outcome, comparison, cohort)
        A = f['A'].astype(int)
        for a, drug in zip((1, 0), arms(comparison)):
            g = A == a
            for col in [c for c in CONTINUOUS if c in x.columns]:
                out.append(dict(outcome=outcome, drug=drug, comparison=comparison, covariate=col,
                                missing_pct=share(x[col].isna().to_numpy()[g])))
    return out


def span(values):
    v = [float(s) for s in values if s != '<=20']
    text = '' if not v else ('%.1f' % v[0] if min(v) == max(v) else '%.1f-%.1f' % (min(v), max(v)))
    return text + ('*' if len(v) < len(values) else '')


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    ends, miss = [], []
    for o in OUTCOMES:
        cohort = pd.read_parquet(work(o) / 'cohort_labelled' / 'baseline_X.parquet')
        cohort['episode_id'] = cohort['episode_id'].astype(str)
        for c in comparisons(o):
            ends += end_reasons(o, c, cohort)
        miss += missing_by_drug(o, cohort)
    ends, miss = pd.DataFrame(ends), pd.DataFrame(miss)
    ends.to_csv(RESULTS / 'target_followup_end.csv', index=False)
    miss.to_csv(RESULTS / 'target_missing_by_drug.csv', index=False)
    # aggregate display (shares in %, <=20 withheld)
    pd.set_option('display.width', 250)
    show = ends[['outcome', 'comparison', 'arm', 'initiators', 'median_followup_days'] + [r + '_pct' for r in REASONS]]
    print(show.rename(columns=lambda c: c.replace('_pct', '').replace('end_of_observation', 'obs_end')
                      .replace('administrative_end', 'admin').replace('median_followup_days', 'med_days')).to_string())
    for o in OUTCOMES:
        m = miss[miss.outcome == o].groupby(['covariate', 'drug'])['missing_pct'].apply(list).apply(span).unstack()
        print('\n' + o)
        print(m.to_string())
