"""Ancestry adjustment of the polygenic scores (step 2 of prs_sensitivity).

Each raw score of prs_compute.py is regressed on an intercept and the 16 genetic principal components of the CDR v9
ancestry file (aux/ancestry/ancestry_preds.tsv, column pca_features) over all sequenced participants; the residual is
standardized to mean 0 and SD 1. Persons without principal components keep no adjusted score.
Output (row level, stays on the workbench): ~/prs_work/prs_v9_adj.parquet; aggregate summary prs_v9_adj.json.
"""
import io
import json
import os

import numpy as np
import pandas as pd

WORK = os.environ.get('PRS_WORK', os.path.expanduser('~/prs_work'))
ANCESTRY = 'v9/wgs/short_read/snpindel/aux/ancestry/ancestry_preds.tsv'
NAMES = ('ckd', 'cad', 'bmi')


def main():
    from google.cloud import storage
    project = os.environ['GOOGLE_CLOUD_PROJECT']
    text = storage.Client(project=project).bucket('vwb-aou-datasets-controlled', user_project=project) \
        .blob(ANCESTRY).download_as_text()
    anc = pd.read_csv(io.StringIO(text), sep='\t', usecols=['research_id', 'ancestry_pred', 'pca_features'])
    pcs = np.array([json.loads(x) for x in anc.pca_features], float)
    assert pcs.shape[1] == 16, pcs.shape
    anc = pd.concat([anc[['research_id', 'ancestry_pred']].rename(columns={'research_id': 'person_id'}),
                     pd.DataFrame(pcs, columns=['pc%d' % (i + 1) for i in range(16)])], axis=1)
    raw = pd.read_parquet(os.path.join(WORK, 'prs_v9_raw.parquet'))
    d = raw.merge(anc, on='person_id', how='inner')
    X = np.column_stack([np.ones(len(d)), d[['pc%d' % (i + 1) for i in range(16)]].to_numpy()])
    summary = dict(persons_raw=int(len(raw)), persons_with_pcs=int(len(d)))
    out = d[['person_id']].copy()
    for n in NAMES:
        y = d['prs_%s_raw' % n].to_numpy(float)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ beta
        out['prs_' + n] = (r - r.mean()) / r.std()
        summary['r2_pcs_' + n] = float(1 - r.var() / y.var())
        g = d.assign(z=out['prs_' + n]).groupby('ancestry_pred')
        summary['adjusted_mean_by_ancestry_' + n] = {k: round(float(v), 3) for k, v in g.z.mean().items()
                                                     if g.size()[k] > 20}
    summary['ancestry_groups_over_20'] = {k: int(v) for k, v in d.groupby('ancestry_pred').size().items() if v > 20}
    out.to_parquet(os.path.join(WORK, 'prs_v9_adj.parquet'), index=False)
    with open(os.path.join(WORK, 'prs_v9_adj.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
