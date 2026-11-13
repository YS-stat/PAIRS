"""Step 4: noPP and PP estimates of the subgroup levels, primary interactions, race sensitivity differences and
risk-localized effects; final tables.

PP estimate of a localized target:
    theta_PP = theta - lambda' C     (prediction_powered.source_controls / pp_estimate of kidney/population)
with the population-trained TabICL and LightGBM predictions of the influence contributions as controls and the two
variance conventions of kidney/population (prediction_powered.VARIANCES): fixed transport weights (main analysis) and
honest transport weights (sensitivity analysis). 95% CI = estimate +/- 1.96 SE.
  subgroup level (the August 2026 subgroup design): the level is embedded in the whole cohort, i.e. its gold influence
      contributions and the controls are zero outside the level; the controls are the population predictions of the
      level's rows, unscaled; the population transports of step 3 are used; a source enters only with >= POOL_MIN_ROWS
      unlabelled rows of the level in each arm.
  local effect: controls = population predictions x kernel x arm-mass ratio (local_estimation.localized_controls); the
      step-3 transports of the coordinate.
A source whose transport is invalid or too small is not borrowed from; with no usable source the PP estimate is the noPP
estimate. Contrasts between levels stack the two levels' (corrected) influence contributions with opposite signs,
clustered by person.
Checks: the population PP estimates of kidney/population (both variance conventions) are reproduced from the step-3
transports, directly and through the localized controls with v = w.
Outputs: results/subgroup_levels.csv, results/interactions.csv, results/race_sensitivity.csv,
results/risk_localized_effects.csv, results/qa.json.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from disclosure import AOU_SMALL, assert_aou_safe, is_small
from local_estimation import NC, contrast, level_key, load, localized_controls, population_inputs, rebuild_transport
from protocol import MODIFIERS, POOL_MIN_ROWS, POPULATION_DIR, RACE5, RESULTS_DIR
from transports import with_coordinate

from config import COMPARISONS, WORK_DIR as POPULATION_WORK  # noqa: E402  (kidney/population)
from prediction_powered import (MODELS, SOURCES, VARIANCES, Z95, person_codes, pp_estimate,  # noqa: E402
                                source_controls)

PP_LABELS = {'fixed_transport_weights': 'PP_fixed', 'honest_transport_weights': 'PP_honest'}
ESTIMATES = ('noPP',) + tuple(PP_LABELS[v] for v in VARIANCES)
LEVEL_ARRAYS = ('lab_index', 'v', 'infl', 'person', 'theta', 'se', 'pool_index')
RAW_COUNTS = ('n_A1', 'n_A0', 'events_A1', 'events_A0', 'rs_n_A0', 'rs_n_A1', 'rows', 'persons')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rebuilt(d, names, source, record):
    out = {}
    for a in (1, 0):
        ia = d['A'] == a
        sel = (d['source_pool'] == source) & (d['A_pool'] == a)
        out[a] = rebuild_transport(names, d['Z'][ia].astype(float), d['Z_pool'][sel].astype(float),
                                   d['ow_feature'][ia], d['ow_feature_pool'][sel], record['arms'][a])
    return out


def localized_pp(d, names, F, G, y, theta, se, records, analysis, key, honest, require_valid=True, pool_mask=None):
    """PP estimate of one localized target from its usable sources. require_valid=False also borrows from a source whose
    transport failed validity, as the population analysis does (used only to reproduce it); pool_mask: the unlabelled
    rows of the target, of which a source must have >= POOL_MIN_ROWS per arm."""
    comps, used = [], []
    for source in SOURCES:
        rec = records.get((analysis, key, source))
        if rec is None or rec['status'] != 'OK' or (require_valid and not rec['valid']):
            continue
        if pool_mask is not None and min(int(((d['source_pool'] == source) & (d['A_pool'] == a) & pool_mask).sum())
                                         for a in (1, 0)) < POOL_MIN_ROWS:
            continue
        c, _, _ = source_controls(d, F, G, source, names, transports=rebuilt(d, names, source, rec), diagnose=False,
                                  honest=honest)
        comps.append(c)
        used.append(SOURCES[source])
    if not comps:
        return dict(theta=float(theta), se=float(se), corrected=np.asarray(y, float), person=d['person_id'],
                    sources='none')
    th, s, corr, person = pp_estimate(d, comps, np.asarray(y, float), float(theta), return_influence=True)
    return dict(theta=float(th), se=float(s), corrected=corr, person=person, sources='+'.join(used))


def pp_columns(r, theta0, se0, label):
    return {label + '_effect_pp': 100 * r['theta'], label + '_se_pp': 100 * r['se'],
            label + '_lo_pp': 100 * (r['theta'] - Z95 * r['se']), label + '_hi_pp': 100 * (r['theta'] + Z95 * r['se']),
            label + '_p': float(2 * norm.sf(abs(r['theta'] / r['se']))),
            label + '_ci_narrowing_pct': 100 * (1 - r['se'] / se0), label + '_shift_se': (r['theta'] - theta0) / se0,
            label + '_sources': r['sources']}


def add_bh(df, pcol, outcol, groupby=None):
    """Benjamini-Hochberg over the planned family (estimation_core.bh); a planned test that is not inference-eligible
    keeps its slot at p = 1 and gets no q value."""
    def _q(g):
        return pd.Series(NC.bh(g[pcol].fillna(1.0).to_numpy(float)), index=g.index)
    df[outcol] = _q(df) if groupby is None else df.groupby(groupby, group_keys=False).apply(_q)
    df.loc[df[pcol].isna(), outcol] = np.nan
    return df


def estimate(comparison, pop_pp):
    t0 = time.time()
    L, D = population_inputs(comparison)
    D['person_id'], D['person_pool'] = person_codes(D['person_id']), person_codes(D['person_pool'])
    names = [str(x) for x in D['z_names']]
    P = {m: np.load(POPULATION_WORK / ('predictions_%s_%s.npz' % (m, comparison))) for m in MODELS}
    F = np.column_stack([P[m]['oof'].astype(float) for m in MODELS])
    G = np.column_stack([P[m]['pool'].astype(float) for m in MODELS])
    A, A_pool = D['A'].astype(int), D['A_pool'].astype(int)
    w, w_pool = L['overlap_weight'].astype(float), D['ow_feature_pool'].astype(float)
    W = {a: float(w[A == a].sum()) for a in (1, 0)}
    T = load('transports_%s.pkl' % comparison)
    records = T['records']
    y0, theta0, se0 = D['influence'].astype(float), float(D['theta'][0]), float(D['se'][0])
    # checks: the population PP estimates, directly and through the localized controls with v = w
    qa = dict(comparison=comparison)
    for variance, honest in VARIANCES.items():
        r = localized_pp(D, names, F, G, y0, theta0, se0, records, 'population', 'all', honest, require_valid=False)
        r1 = localized_pp(D, names, localized_controls(F, w, w, A, W, W),
                          localized_controls(G, w_pool, w_pool, A_pool, W, W), y0, theta0, se0, records, 'population',
                          'all', honest, require_valid=False)
        p = pop_pp.loc[(comparison, variance)]
        qa[variance] = dict(population_pp_diff=abs(100 * r['theta'] - p.ARR_pct),
                            population_se_diff=abs(100 * r['se'] - p.se_pct),
                            rescaled_controls_diff=abs(r1['theta'] - r['theta']))
        assert max(qa[variance]['population_pp_diff'], qa[variance]['population_se_diff']) < 1e-8 \
            and qa[variance]['rescaled_controls_diff'] < 1e-12, qa
    # subgroup levels, embedded in the whole cohort
    levels, fits, level_rows = load('levels_%s.pkl' % comparison)['levels'], {}, []
    for lv in levels:
        row = {k: v for k, v in lv.items() if k not in LEVEL_ARRAYS}
        if 'lab_index' in lv:
            lab, pool = lv['lab_index'], lv['pool_index']
            y = np.zeros(len(A))
            y[lab] = lv['infl']
            Fe, Ge = np.zeros_like(F), np.zeros_like(G)
            Fe[lab], Ge[pool] = F[lab], G[pool]
            mask = np.zeros(len(A_pool), bool)
            mask[pool] = True
            fits[lv['key']] = dict(status=lv['status'], noPP=(lv['infl'], lv['person'], lv['theta']))
            for variance, honest in VARIANCES.items():
                rr = localized_pp(D, names, Fe, Ge, y, lv['theta'], lv['se'], records, 'population', 'all', honest,
                                  pool_mask=mask)
                row.update(pp_columns(rr, lv['theta'], lv['se'], PP_LABELS[variance]))
                fits[lv['key']][PP_LABELS[variance]] = (rr['corrected'], rr['person'], rr['theta'])
        level_rows.append(row)
    # primary interactions
    inter = []
    for m in MODIFIERS:
        des, ref = fits.get(level_key(m['name'], m['designated'])), fits.get(level_key(m['name'], m['reference']))
        statuses = [x['status'] for x in (des, ref) if x is not None]
        eligible = bool(len(statuses) == 2 and all(s == 'OK' for s in statuses))
        row = dict(comparison=comparison, modifier=m['name'],
                   contrast='%s minus %s' % (m['designated'], m['reference']), inference_eligible=eligible)
        if des is None or ref is None:
            row['status'] = 'NOT_ESTIMABLE'
        else:
            prefix = '' if eligible else 'diagnostic_'
            for est in ESTIMATES:
                for k, v in contrast(*des[est], *ref[est]).items():
                    row['%s%s_%s' % (prefix, est, k)] = v
            row['status'] = 'OK' if eligible else 'NOT_INTERPRETABLE_DESIGN_GATE'
        inter.append(row)
    # race sensitivity: each level minus White non-Hispanic, descriptive
    race = []
    ref = fits.get(level_key(RACE5['name'], RACE5['reference']))
    for level in [x for x in RACE5['levels'] if x != RACE5['reference']]:
        des = fits.get(level_key(RACE5['name'], level))
        row = dict(comparison=comparison, level=level, contrast='%s minus %s' % (level, RACE5['reference']))
        if des is None or ref is None:
            row['status'] = 'NOT_ESTIMABLE'
        else:
            passed = des['status'] == 'OK' and ref['status'] == 'OK'
            prefix = '' if passed else 'diagnostic_'
            for est in ESTIMATES:
                c = contrast(*des[est], *ref[est])
                row.update({prefix + est + '_difference_pp': c['interaction_pp'], prefix + est + '_se_pp': c['se_pp'],
                            prefix + est + '_lo_pp': c['lo_pp'], prefix + est + '_hi_pp': c['hi_pp']})
            row['status'] = 'OK' if passed else 'LEVEL_FAILED_DESIGN_GATE'
        race.append(row)
    # risk-localized effects, every coordinate
    local = load('local_%s.pkl' % comparison)
    local_rows = []
    for name, coordinate in local['coordinates'].items():
        DL, names_local = with_coordinate(D, names, coordinate['z'], coordinate['z_pool'])
        assert names_local == T['names_local'][name]
        for rl in [r for r in local['local'] if r['coordinate'] == name]:
            row = {k: v for k, v in rl.items() if k != 'fit'}
            if rl['status'] == 'OK':
                k_lab = np.exp(-0.5 * ((coordinate['z'] - rl['anchor_z']) / rl['h']) ** 2)
                k_pool = np.exp(-0.5 * ((coordinate['z_pool'] - rl['anchor_z']) / rl['h']) ** 2)
                v = w * k_lab
                V = {a: float(v[A == a].sum()) for a in (1, 0)}
                fit = rl['fit']
                Fl = localized_controls(F, w, v, A, W, V)
                Gl = localized_controls(G, w_pool, w_pool * k_pool, A_pool, W, V)
                for variance, honest in VARIANCES.items():
                    rr = localized_pp(DL, names_local, Fl, Gl, fit['infl'], fit['theta'], fit['se'], records,
                                      'risk_localized', name, honest)
                    row.update(pp_columns(rr, fit['theta'], fit['se'], PP_LABELS[variance]))
                row['unlabelled_local_rows_equivalent'] = float(k_pool.sum())
            local_rows.append(row)
    log(comparison, 'levels', len(level_rows), 'interactions', len(inter), 'race differences', len(race),
        'local', len(local_rows), round(time.time() - t0), 's')
    return level_rows, inter, race, local_rows, qa


def safe_levels(levels, flow):
    """Level table under the disclosure rules: counts from the disclosure-controlled flow table; arm risks withheld when
    an arm has 1..20 events."""
    hide = levels.events_A1.apply(is_small) | levels.events_A0.apply(is_small)
    out = levels.drop(columns=[c for c in RAW_COUNTS if c in levels.columns]).merge(
        flow[['comparison', 'modifier', 'level', 'persons', 'n_A1', 'n_A0', 'events_A1', 'events_A0']],
        on=['comparison', 'modifier', 'level'], how='left', validate='one_to_one')
    for c in ('control_risk', 'treatment_risk'):
        out.loc[hide.to_numpy(), c] = np.nan
    out['arm_risks'] = np.where(hide, 'withheld: an arm has 1-%s events' % AOU_SMALL[2:], 'shown')
    return assert_aou_safe(out, 'subgroup_levels')


if __name__ == '__main__':
    pop_pp = pd.read_csv(POPULATION_DIR / 'results' / 'pp.csv').set_index(['comparison', 'variance'])
    out = [estimate(c, pop_pp) for c in COMPARISONS]
    levels = pd.DataFrame([r for o in out for r in o[0]])
    inter = pd.DataFrame([r for o in out for r in o[1]])
    race = pd.DataFrame([r for o in out for r in o[2]])
    local = pd.DataFrame([r for o in out for r in o[3]])
    for est in ESTIMATES:
        if '%s_p' % est in inter.columns:
            inter = add_bh(inter, '%s_p' % est, '%s_q_within_comparison' % est, groupby='comparison')
            inter = add_bh(inter, '%s_p' % est, '%s_q_branch' % est)
    flow = pd.read_csv(RESULTS_DIR / 'flow.csv', dtype=str)
    safe_levels(levels, flow).to_csv(RESULTS_DIR / 'subgroup_levels.csv', index=False)
    assert_aou_safe(inter, 'interactions').to_csv(RESULTS_DIR / 'interactions.csv', index=False)
    assert_aou_safe(race, 'race_sensitivity').to_csv(RESULTS_DIR / 'race_sensitivity.csv', index=False)
    local = local.drop(columns=[c for c in RAW_COUNTS if c in local.columns])
    assert_aou_safe(local, 'risk_localized_effects').to_csv(RESULTS_DIR / 'risk_localized_effects.csv', index=False)
    (RESULTS_DIR / 'qa.json').write_text(json.dumps([o[4] for o in out], indent=1))
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        cols = [c for c in ('comparison', 'modifier', 'noPP_interaction_pp', 'noPP_lo_pp', 'noPP_hi_pp',
                            'PP_fixed_interaction_pp', 'PP_fixed_lo_pp', 'PP_fixed_hi_pp', 'PP_fixed_q_branch',
                            'status') if c in inter.columns]
        print(inter[cols].to_string(index=False, float_format=lambda v: '%.3f' % v))
    log('prediction_powered_local done')
