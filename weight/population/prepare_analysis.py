"""Step 3: analysis data of each comparison - the labelled cohort and the unlabelled pool.

Labelled cohort: eligible episodes of persons with whole-genome sequencing data and a baseline weight measured
within config.LABELLED_W0_DAYS days before the index date, with the influence contributions of the
noPP estimate (build_cohort.py labelled). Unlabelled pool, same drug class as the arm, outcomes never used:
  source 1 - the other eligible CDR v8 episodes (no whole-genome data, or an older baseline weight);
  source 2 - CDR v9 episodes indexed inside the study window: new participants (U1) and participants who were not
             eligible in v8 (U3); persons with an eligible episode in the same arm are excluded.
Every pool row carries the predictor features and the overlap-weight feature computed through the labelled fit.
Outputs: WORK_DIR/analysis_<comparison>.npz (row level), results/cohort_sizes.csv.
"""
import time

import numpy as np
import pandas as pd

from config import ANALYSES, POOL_SOURCES, RESULTS_DIR, WORK_DIR
from features import display_count


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def finite(Z):
    Z = np.asarray(Z, np.float32)
    assert np.isfinite(Z).all(), 'non-finite predictor features'
    return Z


def prepare(comparison):
    L = np.load(WORK_DIR / ('labelled_%s.npz' % comparison))
    S1 = np.load(WORK_DIR / ('cohort_unlabelled_%s.npz' % ANALYSES[comparison][0]))
    U = np.load(WORK_DIR / ('unlabelled_%s.npz' % ANALYSES[comparison][0]))
    v9 = np.isin(U['source'], POOL_SOURCES)
    eligible = pd.MultiIndex.from_arrays([np.r_[L['person_id'], S1['person_id']], np.r_[L['A'], S1['A']]])
    assert not pd.MultiIndex.from_arrays([U['person_id'][v9], U['A'][v9]]).isin(eligible).any(), \
        'a CDR v9 pool row belongs to a person with an eligible episode in the same arm'
    assert not np.isin(S1['person_id'], L['person_id']).any(), 'a person is both labelled and in source 1'
    A_pool = np.r_[S1['A'], U['A'][v9]]
    source_pool = np.r_[np.ones(len(S1['A']), int), np.full(int(v9.sum()), 2)]
    np.savez_compressed(WORK_DIR / ('analysis_%s.npz' % comparison),
                        Z=finite(L['Z']), influence=L['influence'], A=L['A'], fold=L['fold'], person_id=L['person_id'],
                        ow_feature=L['ow_feature'], Z_pool=finite(np.vstack([S1['Z'], U['Z'][v9]])), A_pool=A_pool,
                        source_pool=source_pool, person_pool=np.r_[S1['person_id'], U['person_id'][v9]],
                        ow_feature_pool=np.r_[S1['ow_feature'], U['ow_feature'][v9]], z_names=L['z_names'],
                        theta=L['theta'], se=L['se'])
    sizes = dict(comparison=comparison)
    for name, A, keep in (('labelled', L['A'], True), ('cohort_unlabelled', A_pool, source_pool == 1),
                          ('cdr_v9', A_pool, source_pool == 2)):
        for a in (1, 0):
            sizes['%s_A%d' % (name, a)] = display_count(((A == a) & keep).sum())
    log(comparison, sizes)
    return sizes


if __name__ == '__main__':
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([prepare(c) for c in ANALYSES]).to_csv(RESULTS_DIR / 'cohort_sizes.csv', index=False)
    log('prepare_analysis done')
