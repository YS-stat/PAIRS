"""Steps 1-2: cohort data and noPP estimates (three weight-loss targets) of the comparisons.

  python build_cohort.py labelled     CDR v8 cohort with outcomes. Labelled cohort = eligible episodes of persons with
                                      whole-genome sequencing data (cb_search_person.has_whole_genome_variant = 1) and a
                                      baseline weight within config.LABELLED_W0_DAYS days before the index date.
                                      Per comparison, the cohort code's own analysis runs on the labelled cohort: design
                                      matrix, propensity score (penalty chosen by cross-validation), overlap weights,
                                      weighted Kaplan-Meier risks with influence contributions, and the noPP summary
                                      (results/nopp.csv). The other eligible episodes
                                      (unlabelled source 1) get the same features through the labelled fit; their
                                      outcomes are not used.
  python build_cohort.py unlabelled   CDR v9 cohort without outcomes (run after labelled). Candidate unlabelled
                                      episodes (source 2) with features through the labelled fit and their data source.

Row-level outputs go to config.WORK_DIR; nothing is printed at the person level.
"""
import json
import runpy
import sys
import time

import numpy as np
import pandas as pd
from google.cloud import bigquery

from config import (CDR_LABELLED, CDR_UNLABELLED, COMPARISONS, DATA_END_LABELLED, DATA_END_UNLABELLED, HERE,
                    LABELLED_W0_DAYS, OUTCOMES, OW_NAMES, POST_NAMES,
                    INDEX_WINDOW, RESULTS_DIR, TOLERATED_ABSENT, UNLABELLED_SOURCES, WORK_DIR)
from features import (assemble_rows, assembly_state, comparison_assembly_source, design_censor_date, display_count,
                      harmonized_features, holm, overlap_weight_feature, person_folds, post_index_weight_features,
                      replay_assembly)

OUTCOME_COLUMNS = {'%s_%s' % (c, o) for o in OUTCOMES for c in ('event', 'time_days', 'event_date')}
COUNT_COLUMNS = ('rows', 'persons', 'rows_A1', 'rows_A0', 'events_A1', 'events_A0')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def run_cohort(source):
    """Execute cohort.py for one parameter set and return its namespace."""
    return runpy.run_path(str(HERE / 'cohort.py'), init_globals={'COHORT_SOURCE': source}, run_name='weight_cohort')


def query(sql):
    return bigquery.Client().query(sql).result().to_dataframe(create_bqstorage_client=False)


def genome_flags():
    """Persons with whole-genome sequencing data in CDR v8."""
    g = query('SELECT person_id, has_whole_genome_variant AS wgs FROM `%s.cb_search_person`' % CDR_LABELLED)
    return set(g.person_id[g.wgs.fillna(0).astype(int).eq(1)].astype('int64'))


def check_data_ends():
    """The unlabelled windows in config.py are shifted by the v9 - v8 data gap; both data ends must be as recorded."""
    for cdr, end in ((CDR_LABELLED, DATA_END_LABELLED), (CDR_UNLABELLED, DATA_END_UNLABELLED)):
        r = query('SELECT MAX(observation_period_end_date) AS mx FROM `%s.observation_period`' % cdr)
        assert pd.Timestamp(r.mx[0]) == end, (cdr, r.mx[0], end)


def replayed_features(rows, state, model, post):
    """Design matrix replayed with the labelled fit (imputation, dummies, scaler), predictor features and overlap-weight
    feature (labelled propensity model) of rows outside the labelled cohort; post = their post-index weight and biomarker summaries."""
    X, absent = replay_assembly(rows, state)
    missing = [c for c in absent if not c.startswith(TOLERATED_ABSENT)]
    assert not missing, ('features not computable', missing)
    Z, names = harmonized_features(X, state['feature_names'], rows)
    ow = overlap_weight_feature(X, rows.A.to_numpy(int), model)
    return X, np.hstack([Z, post.to_numpy(np.float32), ow[:, None]]), names + POST_NAMES + OW_NAMES, ow, absent


def build_labelled():
    wgs_persons = genome_flags()
    G = run_cohort('labelled')
    cohort = pd.read_parquet(G['RUN_DIR'] / 'baseline_X.parquet')
    nopp = []
    for comparison in COMPARISONS:
        d_all = G['baseline_X'].loc[G['baseline_X'].pair_id.eq(comparison)]
        in_labelled = (d_all.person_id.astype('int64').isin(wgs_persons)
                       & d_all.w0_days_before.le(LABELLED_W0_DAYS)).to_numpy()
        d = d_all.loc[in_labelled].copy()
        # the cohort code's analysis (X assembly, propensity score, overlap weights) on the labelled cohort
        ns = dict(G)
        ns['primary_outcome_df'] = d
        for name in G['FRAMES']:
            ns[name] = d[['episode_id']].copy()
        ns['display'] = lambda *a, **k: None
        source_code = comparison_assembly_source(G['X_ASSEMBLY_SOURCE'], comparison)
        exec(source_code, ns)
        order = ns['analysis_df'].episode_id.to_numpy().copy()
        X = np.asarray(ns['X_ps'], dtype=np.float32).copy()
        state = assembly_state(ns)
        exec(G['PS_FIT_SOURCE'], ns)
        a = ns['analysis_df'].reset_index(drop=True)
        assert (a.episode_id.to_numpy() == order).all() and len(a) == X.shape[0]
        A, persons = a.A.to_numpy(int), a.person_id.astype('int64').to_numpy()
        fits = {}
        for outcome in OUTCOMES:          # reaching a weight-loss target: effect = target arm minus comparator arm
            theta, infl, risk0, risk1 = G['km'](a['time_days_' + outcome].to_numpy(float),
                                                a['event_' + outcome].to_numpy(int), A,
                                                a.overlap_weight.to_numpy(float), G['HORIZON_DAYS'])
            theta, infl = -theta, -np.asarray(infl, float)
            fits[outcome] = (theta, infl, risk0, risk1, G['summary'](theta, infl, persons))
        model = dict(coef=[float(x) for x in ns['ps_model'].coef_[0]], intercept=float(ns['ps_model'].intercept_[0]),
                     clip=[float(x) for x in G['PS_CLIP']], selected_C=float(ns['ps_model'].C_[0]))
        ow_feature = overlap_weight_feature(X, A, model)
        assert float(np.abs(ow_feature - a.overlap_weight.to_numpy(float)).max()) < 1e-5, 'propensity model replay'
        # predictor features, from the saved cohort table as for every unlabelled row
        c_rows = cohort.loc[cohort.pair_id.eq(comparison)]
        c_labelled = (c_rows.person_id.astype('int64').isin(wgs_persons)
                      & c_rows.w0_days_before.le(LABELLED_W0_DAYS)).to_numpy()
        rows = assemble_rows(source_code, c_rows.loc[c_labelled].copy())
        assert (rows.episode_id.to_numpy() == order).all()
        for replay_rows in (assemble_rows(source_code, d), rows):        # in-memory and saved cohort table
            X_replayed, absent = replay_assembly(replay_rows, state)
            assert float(np.abs(X_replayed - X).max()) < 1e-5 and not absent, 'design matrix replay'
        post = post_index_weight_features(G['followup_weight_df'], a[['episode_id', 'person_id', 'index_date', 'censor_date',
                                                                  'w0_kg']])
        Z, names = harmonized_features(X, state['feature_names'], rows)
        Z = np.hstack([Z, post.to_numpy(np.float32), ow_feature[:, None]])
        for outcome, (theta, infl, risk0, risk1, out) in fits.items():
            np.savez_compressed(WORK_DIR / ('labelled_%s_%s.npz' % (comparison, outcome)),
                                episode_id=a.episode_id.to_numpy().astype(str), person_id=persons, A=A,
                                time_days=a['time_days_' + outcome].to_numpy(float),
                                event=a['event_' + outcome].to_numpy(int), overlap_weight=a.overlap_weight.to_numpy(float),
                                propensity_score=a.propensity_score.to_numpy(float), ow_feature=ow_feature,
                                influence=np.asarray(infl, float), theta=np.array([float(theta)]),
                                se=np.array([float(out['se'])]), fold=person_folds(persons), X_ps=X,
                                Z=Z.astype(np.float32), z_names=np.array(names + POST_NAMES + OW_NAMES),
                                index_date=pd.to_datetime(a.index_date).values.astype('datetime64[D]'))
        (WORK_DIR / ('assembly_state_%s.json' % comparison)).write_text(json.dumps(state))
        (WORK_DIR / ('propensity_model_%s.json' % comparison)).write_text(json.dumps(model))
        # unlabelled source 1: the other eligible episodes, features computed as above
        r1 = assemble_rows(source_code, c_rows.loc[~c_labelled].copy())
        post1 = post_index_weight_features(G['followup_weight_df'], r1[['episode_id', 'person_id', 'index_date',
                                                                    'censor_date', 'w0_kg']])
        X1, Z1, names1, ow1, absent1 = replayed_features(r1, state, model, post1)
        assert names1 == names + POST_NAMES + OW_NAMES and not absent1
        np.savez_compressed(WORK_DIR / ('cohort_unlabelled_%s.npz' % comparison),
                            episode_id=r1.episode_id.to_numpy().astype(str), person_id=r1.person_id.to_numpy(np.int64),
                            A=r1.A.to_numpy(int), X_ps=X1, Z=Z1.astype(np.float32), ow_feature=ow1)
        for outcome, (theta, infl, risk0, risk1, out) in fits.items():
            ev = a['event_' + outcome].to_numpy(int)
            nopp.append(dict(comparison='%s_%s' % (comparison, outcome), rows=len(a), persons=len(np.unique(persons)),
                             rows_A1=int((A == 1).sum()), rows_A0=int((A == 0).sum()),
                             events_A1=int(ev[A == 1].sum()), events_A0=int(ev[A == 0].sum()),
                             risk_A1_pct=100 * float(risk1), risk_A0_pct=100 * float(risk0),
                             ARR_pct=100 * out['effect'], se_pct=100 * out['se'], lo_pct=100 * out['lo'],
                             hi_pct=100 * out['hi'], p=out['p'], selected_C=model['selected_C'],
                             max_abs_smd=float(ns['ow_smd_df'].smd.abs().max()),
                             ess_fraction_min=float(ns['ess_df'].ESS_fraction.min()), n_features=int(X.shape[1]),
                             labelled_share=round(float(in_labelled.mean()), 3)))
            log(comparison, outcome, 'labelled', display_count(len(a)), 'events A1', display_count(ev[A == 1].sum()),
                'A0', display_count(ev[A == 0].sum()), 'C', model['selected_C'], 'features', X.shape[1],
                'difference %.4f (%.4f, %.4f)' % (100 * out['effect'], 100 * out['lo'], 100 * out['hi']),
                'other eligible', display_count(len(r1)))
    nopp = pd.DataFrame(nopp)
    nopp.insert(nopp.columns.get_loc('p') + 1, 'p_holm', holm(nopp.p))
    for c in COUNT_COLUMNS:
        nopp[c] = nopp[c].map(display_count)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    nopp.to_csv(RESULTS_DIR / 'nopp.csv', index=False)


def build_unlabelled():
    check_data_ends()
    G = run_cohort('unlabelled')
    assert G['CDR'] == CDR_UNLABELLED
    bad = sorted(OUTCOME_COLUMNS & set(G['baseline_X'].columns))
    assert not bad, ('outcome-like columns in the unlabelled cohort', bad)
    followup_file = G['RUN_DIR'] / 'followup_weight.parquet'        # written by the cohort code
    cohort = pd.read_parquet(G['RUN_DIR'] / 'baseline_X.parquet')
    followup = pd.read_parquet(followup_file)
    v8_persons = query('SELECT DISTINCT person_id FROM `%s.person`' % CDR_LABELLED).person_id.to_numpy(np.int64)
    for comparison in COMPARISONS:
        L = np.load(WORK_DIR / ('labelled_%s_%s.npz' % (comparison, next(iter(OUTCOMES)))))
        S1 = np.load(WORK_DIR / ('cohort_unlabelled_%s.npz' % comparison))
        state = json.loads((WORK_DIR / ('assembly_state_%s.json' % comparison)).read_text())
        model = json.loads((WORK_DIR / ('propensity_model_%s.json' % comparison)).read_text())
        source_code = comparison_assembly_source(G['X_ASSEMBLY_SOURCE'], comparison)
        d = cohort.loc[cohort.pair_id.eq(comparison)].copy()
        eligible = pd.MultiIndex.from_arrays([np.r_[L['person_id'], S1['person_id']].astype(np.int64),
                                              np.r_[L['A'], S1['A']].astype(np.int64)])
        key = pd.MultiIndex.from_arrays([d.person_id.astype(np.int64), d.A.astype(np.int64)])
        d = d.loc[~key.isin(eligible)].copy()        # the person already has an eligible episode in the same arm
        rows = assemble_rows(source_code, d)
        spine = rows[['episode_id', 'person_id', 'index_date', 'censor_date', 'w0_kg']].copy()
        spine['censor_date'] = design_censor_date(spine)
        post = post_index_weight_features(followup, spine)
        X, Z, names, ow, absent = replayed_features(rows, state, model, post)
        assert names == list(L['z_names'])
        index_date = pd.to_datetime(rows.index_date)
        source = np.select([(index_date < INDEX_WINDOW[0]).to_numpy(), (index_date > INDEX_WINDOW[1]).to_numpy(),
                            ~rows.person_id.astype(np.int64).isin(v8_persons).to_numpy()], [2, 3, 1], default=4)
        np.savez_compressed(WORK_DIR / ('unlabelled_%s.npz' % comparison),
                            episode_id=rows.episode_id.to_numpy().astype(str),
                            person_id=rows.person_id.to_numpy(np.int64), A=rows.A.to_numpy(int), source=source,
                            index_date=index_date.values.astype('datetime64[D]'), X_ps=X, Z=Z.astype(np.float32),
                            ow_feature=ow)
        sizes = {UNLABELLED_SOURCES[s] + '_A%d' % a: display_count(((source == s) & (rows.A.to_numpy() == a)).sum())
                 for s in sorted(UNLABELLED_SOURCES) for a in (1, 0)}
        log(comparison, 'unlabelled candidates', json.dumps(sizes), 'tolerated absent', absent)


if __name__ == '__main__':
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    {'labelled': build_labelled, 'unlabelled': build_unlabelled}[sys.argv[1]]()
    log('build_cohort', sys.argv[1], 'done')
