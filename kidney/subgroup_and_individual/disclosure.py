"""All of Us Data and Statistics Dissemination Policy (updated 5/12/2020): the display layer of every table written.

A participant count of 1..20 is shown as <=20. Cells whose total is published elsewhere form one group (the levels of
one modifier plus its excluded row, per comparison and count column; the binary and five-level race modifiers share
cells and form one group): if a group has a cell of 1..20, every other non-zero cell is rounded to the nearest 10 (at
least 30) and marked ~, so the small cell cannot be recovered by subtraction. Arm risks of a level are withheld when an
arm has 1..20 events. Row totals of levels and person overlaps of contrasts are never written.
"""
import math

import pandas as pd

from protocol import AOU_SMALL_MAX, RACE5

AOU_COUNT_COLUMNS = ['persons', 'n_A1', 'n_A0', 'events_A1', 'events_A0', 'rs_n_A0', 'rs_n_A1',
                     'pool_cohort_without_wgs_A1', 'pool_cohort_without_wgs_A0', 'pool_cdr_v9_A1', 'pool_cdr_v9_A0',
                     'n_evaluation_rows']
AOU_NEVER_WRITTEN = ('rows_in_level', 'persons_in_level', 'persons_union', 'persons_in_both', 'observed_unweighted')
AOU_SMALL = '<=%d' % AOU_SMALL_MAX


def is_small(v):
    return bool(pd.notna(v) and 1 <= int(v) <= AOU_SMALL_MAX)


def _coarse(v):
    return '~%d' % max(30, 10 * int(math.floor(int(v) / 10.0 + 0.5)))


def aou_counts(df, group_cols, count_cols=AOU_COUNT_COLUMNS):
    """Disclosure-controlled copy of a table: small cells shown as <=20, the other non-zero cells of a group that has a
    small cell coarsened to ~10; zeros and groups without a small cell stay exact."""
    out = df.copy()
    for c in [c for c in count_cols if c in df.columns]:
        small = df[c].apply(is_small)
        coarse = small.groupby([df[g] for g in group_cols]).transform('any') if group_cols else \
            pd.Series(bool(small.any()), index=df.index)
        out[c] = [None if pd.isna(v) else AOU_SMALL if s else (_coarse(v) if (k and int(v) > 0) else str(int(v)))
                  for v, s, k in zip(df[c], small, coarse)]
    return out


def assert_aou_safe(df, name):
    """Stops the run if a table about to be written could disclose a count of 1..20."""
    bad = [c for c in df.columns if c.endswith(AOU_NEVER_WRITTEN)]
    assert not bad, ('%s carries columns that are never written' % name, bad)
    for c in [c for c in df.columns if c in AOU_COUNT_COLUMNS]:
        for v in df[c].dropna():
            s = str(v)
            ok = (s == '0' or s == AOU_SMALL or (s[:1] == '~' and s[1:].isdigit() and int(s[1:]) >= 30)
                  or (s.isdigit() and int(s) > AOU_SMALL_MAX))
            assert ok, '%s.%s would show %r' % (name, c, s)
    return df


def disclosure_group(modifier):
    """The binary and five-level race modifiers share cells: one disclosure group."""
    return 'race' if modifier in ('raceeth_not_white_nh', RACE5['name']) else modifier
