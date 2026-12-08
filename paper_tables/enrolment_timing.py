"""Enrolment after the index date and timing of the first type 2 diabetes record in the analysed study cohorts.

For each main comparison (weight loss: the 15% target) and arm, the share of cohort initiators who had completed no
All of Us survey before their index date (the covariate preindex_survey_rows is zero), that is, who enrolled after
starting the drug and had to survive until enrolment; and, for the kidney outcome and MACE, the share whose first type 2
diabetes record falls after the index date (the eligibility criterion does not require it before). The diabetes records
use the concept set of the cohort query (rank1_ids in <outcome>/population/cohort.py, read from the source text, not
imported) on CDR version 8 (config.CDR_LABELLED).

Inputs: the row-level work files of the population folders (labelled_*.npz and assembly_state_*.json in
config.WORK_DIR; they stay on the Workbench) and BigQuery. Output (shares only): results/enrolment_timing.csv.

    python3 -B paper_tables/enrolment_timing.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTCOMES = ('kidney', 'cvd', 'weight')
SMALL = 20                           # All of Us dissemination rule: no statistic resting on 1-20 initiators


def load_config(outcome):
    path = HERE.parent / outcome / 'population' / 'config.py'
    spec = importlib.util.spec_from_file_location('config_' + outcome, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def t2d_concepts(outcome):
    src = (HERE.parent / outcome / 'population' / 'cohort.py').read_text()
    start = src.index('rank1_ids = (') + len('rank1_ids = (')
    return [int(x) for x in src[start:src.index(')', start)].replace(',', ' ').split()]


def first_t2d(cdr, concepts, persons):
    from google.cloud import bigquery
    ids = ', '.join(str(c) for c in concepts)
    sql = ('SELECT person_id, MIN(entry_date) AS first_t2d FROM `' + cdr + '.cb_search_all_events` '
           'WHERE is_standard = 1 AND person_id IN UNNEST(@persons) AND concept_id IN ('
           'SELECT DISTINCT c.concept_id FROM `' + cdr + '.cb_criteria` AS c JOIN ('
           'SELECT CAST(cr.id AS STRING) AS id FROM `' + cdr + '.cb_criteria` AS cr '
           'WHERE cr.concept_id IN (' + ids + ') AND cr.full_text LIKE "%_rank1]%") AS a '
           'ON c.path LIKE CONCAT("%.", a.id, ".%") OR c.path LIKE CONCAT("%.", a.id) '
           'OR c.path LIKE CONCAT(a.id, ".%") OR c.path = a.id '
           'WHERE c.is_standard = 1 AND c.is_selectable = 1) GROUP BY person_id')
    job = bigquery.Client().query(sql, job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ArrayQueryParameter('persons', 'INT64', sorted(persons))]))
    first = job.to_dataframe().set_index('person_id')['first_t2d']
    return pd.to_datetime(first)


def share(flag):
    k = int(flag.sum())
    return np.nan if 0 < k <= SMALL or 0 < len(flag) - k <= SMALL else 100 * k / len(flag)


def main():
    rows = []
    for outcome in OUTCOMES:
        cfg = load_config(outcome)
        work = Path(cfg.WORK_DIR)
        files = sorted(work.glob('labelled_*_ge15.npz' if outcome == 'weight' else 'labelled_*.npz'))
        data = {f: np.load(f, allow_pickle=True) for f in files}
        first = None
        if outcome != 'weight':
            persons = {int(p) for z in data.values() for p in z['person_id']}
            first = first_t2d(cfg.CDR_LABELLED, t2d_concepts(outcome), persons)
        for f, z in data.items():
            comparison = f.stem[len('labelled_'):]
            state = json.loads(next(work.glob('assembly_state_%s*.json' % comparison.replace('_ge15', ''))).read_text())
            j = list(state['feature_names']).index('preindex_survey_rows')
            no_survey = pd.Series(z['X_ps'][:, j] * state['scale'][j] + state['mean'][j] < 0.5)
            arm = pd.Series(z['A'].astype(int))
            late = None
            if first is not None:
                index_date = pd.Series(pd.to_datetime(z['index_date']))
                late = pd.Series(z['person_id'].astype(int)).map(first) > index_date
            for group, m in (('comparator', arm == 0), ('target', arm == 1), ('both', arm >= 0)):
                rows.append(dict(outcome=outcome, comparison=comparison, arm=group,
                                 no_survey_before_index_pct=share(no_survey[m]),
                                 first_t2d_after_index_pct=np.nan if late is None else share(late[m])))
    out = pd.DataFrame(rows)
    (HERE / 'results').mkdir(exist_ok=True)
    out.round(2).to_csv(HERE / 'results' / 'enrolment_timing.csv', index=False)
    both, arms = out[out.arm == 'both'], out[out.arm != 'both']
    print(out.round(1).to_string(index=False))
    print('no survey before index: by comparison %.1f-%.1f, by arm %.1f-%.1f' % (
        both.no_survey_before_index_pct.min(), both.no_survey_before_index_pct.max(),
        arms.no_survey_before_index_pct.min(), arms.no_survey_before_index_pct.max()))
    print('first T2D record after index: by comparison %.1f-%.1f, by arm %.1f-%.1f' % (
        both.first_t2d_after_index_pct.min(), both.first_t2d_after_index_pct.max(),
        arms.first_t2d_after_index_pct.min(), arms.first_t2d_after_index_pct.max()))


if __name__ == '__main__':
    main()
