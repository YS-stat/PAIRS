"""Subgroup modifiers: one level label per row from the raw pre-index columns (NaN = excluded from that modifier)."""
import numpy as np
import pandas as pd

from protocol import NAMED_RACE, OTHER_RACE, RACE5, UNKNOWN_RACEETH


def raceeth5(d, strict=True):
    """All of Us combined race/ethnicity in five levels. Hispanic ethnicity is read first, of any race; every race value
    is mapped explicitly. strict: an unexpected race value stops the run (labelled rows); otherwise the row is excluded
    from the race modifiers (unlabelled rows)."""
    hisp = d.ethnicity.eq('Hispanic or Latino')
    s = pd.Series(np.nan, index=d.index, dtype=object)
    s[hisp] = 'Hispanic_any_race'
    for race, level in NAMED_RACE.items():
        s[~hisp & d.race.eq(race)] = level
    s[~hisp & d.race.isin(OTHER_RACE)] = 'Other_nonHispanic'
    unmapped = ~hisp & ~d.race.isin(set(NAMED_RACE) | OTHER_RACE | UNKNOWN_RACEETH)
    if strict:
        assert not unmapped.any(), ('race values with no mapping', sorted(d.race[unmapped].astype(str).unique()))
    return s


def modifier_levels(d, name, strict=True):
    """Level label of every row for one modifier; NaN means excluded from this modifier only."""
    s = pd.Series(np.nan, index=d.index, dtype=object)
    if name == 't2d_pre':
        v = pd.to_numeric(d.t2d_pre, errors='coerce').astype(float)
        s[v.eq(1)] = 'T2D_present'
        s[v.eq(0)] = 'T2D_absent'
    elif name == 'bmi_ge35':
        v = pd.to_numeric(d.bmi0, errors='coerce').astype(float)
        s[v.notna() & (v >= 35)] = 'bmi_ge35'
        s[v.notna() & (v >= 30) & (v < 35)] = 'bmi_30to35'
    elif name == 'sex_at_birth':
        s[d.sex_at_birth.eq('Female')] = 'Female'
        s[d.sex_at_birth.eq('Male')] = 'Male'
    elif name == 'raceeth_not_white_nh':
        five = raceeth5(d, strict)
        s[five.eq('White_nonHispanic')] = 'White_nonHispanic'
        s[five.notna() & ~five.eq('White_nonHispanic')] = 'other_recorded'
    elif name == 'age_ge65':
        v = pd.to_numeric(d.age_at_index, errors='coerce').astype(float)
        s[v.notna() & (v >= 65)] = 'age_ge65'
        s[v.notna() & (v < 65)] = 'age_lt65'
    elif name == RACE5['name']:
        s = raceeth5(d, strict)
    else:
        raise KeyError(name)
    return s
