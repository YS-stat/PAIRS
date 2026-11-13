"""Step 3: distribution-shift correction (transport) of the unlabelled sources for the localized PP estimates.

Each unlabelled source is reweighted to the labelled rows of the same arm with the population's G3 transport
(transport.guarded_transport, called through prediction_powered.source_controls):
  population      - all rows, population overlap-weight feature. It reproduces the population analysis, and it is the
                    transport of every subgroup level (restricted to the level through the controls, as in the August
                    2026 subgroup PP analysis);
  risk_localized  - all rows, with the localization coordinate and its quintile indicators added to the balance set, so
                    the unlabelled rows are balanced on the localization variable as well; one per coordinate.
A source enters only with at least POOL_MIN_ROWS rows in each arm. Validity of a source (both arms): weighted classifier
AUC <= 0.60 and max |SMD| <= 0.10 on all predictor features; an invalid source is not borrowed from.
Outputs: WORK_DIR/transports_<comparison>.pkl (weights), results/transport_diagnostics.csv.
"""
import time

import numpy as np
import pandas as pd

from local_estimation import load, population_inputs, save, transport_record
from protocol import POOL_MIN_ROWS, PROGNOSIS_BINS, RESULTS_DIR

from config import ANALYSES as COMPARISONS, WORK_DIR as POPULATION_WORK  # noqa: E402  (weight/population)
from prediction_powered import MODELS, SOURCES, person_codes, source_controls  # noqa: E402


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def with_coordinate(D, names, z, z_pool):
    """Population analysis data with a localization coordinate and its quintile indicators (labelled quantiles) appended
    to the predictor features, so that they join the transport balance set."""
    qs = np.unique(np.quantile(z, np.linspace(0, 1, PROGNOSIS_BINS + 1)[1:-1]))

    def bins(v):
        return np.column_stack([np.digitize(v, qs) == j for j in range(1, len(qs) + 1)]).astype(np.float32)
    out = dict(D)
    out['Z'] = np.hstack([D['Z'], z[:, None].astype(np.float32), bins(z)])
    out['Z_pool'] = np.hstack([D['Z_pool'], z_pool[:, None].astype(np.float32), bins(z_pool)])
    return out, names + ['coordinate_z'] + ['coordinate_z_q%d' % (j + 1) for j in range(1, len(qs) + 1)]


def transport_all(analysis, key, d, names, F, G, records, diagnostics):
    """Transport of both sources for one analysis (population, risk_localized) and key ('all' or the coordinate)."""
    for source in SOURCES:
        counts = [int(((d['source_pool'] == source) & (d['A_pool'] == a)).sum()) for a in (1, 0)]
        base = dict(analysis=analysis, key=key, source=SOURCES[source])
        if min(counts) < POOL_MIN_ROWS:
            records[(analysis, key, source)] = dict(status='TOO_FEW_UNLABELLED_ROWS')
            diagnostics.append(dict(base, status='TOO_FEW_UNLABELLED_ROWS', valid=False))
            continue
        _, diag, used = source_controls(d, F, G, source, names)
        valid = bool(diag[0]['valid'])
        records[(analysis, key, source)] = dict(status='OK', valid=valid,
                                                arms={a: transport_record(used[a]) for a in (1, 0)})
        diagnostics += [dict(base, status='OK', **{k: v for k, v in x.items() if k != 'source'}) for x in diag]


def build(comparison):
    t0 = time.time()
    L, D = population_inputs(comparison)
    D['person_id'], D['person_pool'] = person_codes(D['person_id']), person_codes(D['person_pool'])
    names = [str(x) for x in D['z_names']]
    P = {m: np.load(POPULATION_WORK / ('predictions_%s_%s.npz' % (m, comparison))) for m in MODELS}
    F = np.column_stack([P[m]['oof'].astype(float) for m in MODELS])
    G = np.column_stack([P[m]['pool'].astype(float) for m in MODELS])
    records, diagnostics, names_local = {}, [], {}
    transport_all('population', 'all', D, names, F, G, records, diagnostics)
    for name, coordinate in load('local_%s.pkl' % comparison)['coordinates'].items():
        DL, names_local[name] = with_coordinate(D, names, coordinate['z'], coordinate['z_pool'])
        transport_all('risk_localized', name, DL, names_local[name], F, G, records, diagnostics)
    save(dict(records=records, names_local=names_local), 'transports_%s.pkl' % comparison)
    diagnostics = [dict(comparison=comparison, **x) for x in diagnostics]
    n_ok = sum(1 for r in records.values() if r['status'] == 'OK')
    n_valid = sum(1 for r in records.values() if r['status'] == 'OK' and r['valid'])
    log(comparison, 'transports', len(records), 'computed', n_ok, 'valid', n_valid, round(time.time() - t0), 's')
    return diagnostics


if __name__ == '__main__':
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [x for c in COMPARISONS for x in build(c)]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / 'transport_diagnostics.csv', index=False)
    log('transports done')
