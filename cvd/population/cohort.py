"""Cohort code of the cardiovascular (MACE4) population analysis.

Built from the cohort code of the final kidney analysis of this project (new-user episodes of the three comparisons,
follow-up rule, baseline features with corrected uACR units, propensity-score design matrix and fit code) with the
eligibility and the MACE4 outcome of the September 2026 final CVD code: adults with binary sex whose index date lies
inside the observation period, with no qualifying MACE4 event (acute myocardial infarction, stroke, heart failure or
coded sudden cardiac death in an inpatient or emergency visit) on or before the index date and no MACE4-linked acute
encounter spanning it. Baseline covariates add the cardiovascular layer of the final CVD code and further
cardiovascular risk factors. Post-index cardiovascular records (MACE4-component codes in any setting, acute visits,
troponin / natriuretic peptide / CK-MB results, revascularization, death, visit months) are extracted for the
predictors. One run uses one parameter set from config.cohort_settings:
  labelled   - CDR v8, outcomes built;
  unlabelled - CDR v9, outcomes never built (event rows after the index date are dropped before any use).
Every output is written to the run directory of the settings.
"""
from __future__ import annotations

import sys

from config import COMPARISONS, cohort_settings, target_roots_sql

COHORT_SOURCE = globals().get('COHORT_SOURCE') or (sys.argv[1] if len(sys.argv) > 1 else 'labelled')
COHORT_SETTINGS = cohort_settings(COHORT_SOURCE)
BUILD_OUTCOME = COHORT_SETTINGS['build_outcome']
print('cohort run:', COHORT_SOURCE, {k: str(v) for k, v in COHORT_SETTINGS.items()}, flush=True)


# ---- Run directory and progress log ----------------------------------------------------------------------------------
import sys, types, json, hashlib, time
from pathlib import Path
RUN_DIR = Path(COHORT_SETTINGS['run_dir'])
RUN_DIR.mkdir(parents=True, exist_ok=True)
STAGE = {}
def stage(name, **kw):
    STAGE[name] = dict(t=time.strftime("%H:%M:%S"), **kw)
    (RUN_DIR/"stages.json").write_text(json.dumps(STAGE, indent=1, default=str))
    print("[%s] %s %s" % (STAGE[name]["t"], name, kw), flush=True)
print("output ->", RUN_DIR.resolve())


# ---- BigQuery SQL builders: drug classes, cohort criteria and baseline feature queries -------------------------------
"""Build, dry-run, and execute the Cohort_T2D_with_genetics TTE extraction queries.

Default behavior is read-only: print the available query names. Use --dry-run
after the AoU server is running to validate schemas and estimate bytes. Use
--run only with explicit --query selections after dry-run succeeds. Results are
written as partitioned Parquet so a large domain is never loaded into one DataFrame.
"""


import argparse
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable


DEFAULT_CDR = COHORT_SETTINGS['cdr']
DEFAULT_INDEX = COHORT_SETTINGS['index_dataset']

GLP1_PREPACKAGED_SETS = (
    "Demographics",
    "The Basics",
    "Lifestyle",
    "Healthcare Access & Utilization",
    "Social Determinants of Health",
    "Zip Code Socioeconomic Status Data",
)

GLP1_WORKSPACE_SETS = (
    "Drug_TD",
    "Creatinine",
    "BMI_components",
    "HbA1c",
    "SBP or BP",
    "DBP or BP",
    "UACR",
    "Fasting Glucose",
    "Glucose-non-challenge",
    "HDL",
    "LDL",
    "TotChol",
    "triglycerides",
    "DKA",
    "Outcome_Dialysis_RRT_procedures",
    "Outcome_ESKD_conditions",
    "Outcome_Kidney_transplant_procedures",
    "covariate_conditions",
    "covariate_drugs",
    "covariate_procedures",
)

@dataclass(frozen=True)
class Root:
    set_name: str
    component_name: str
    domain: str
    concept_id: int


ROOTS = (
    # Aubrey core: Drug_TD.
    Root("Drug_TD", "GLP1_analogues", "Drug", 1123618),
    Root("Drug_TD", "SGLT2_inhibitors", "Drug", 1123627),
    Root("Drug_TD", "Sulfonylureas", "Drug", 21600749),
    Root("Drug_TD", "Oral_combinations", "Drug", 21600765),
    Root("Drug_TD", "Alpha_glucosidase_inhibitors", "Drug", 21600775),
    Root("Drug_TD", "Thiazolidinediones", "Drug", 21600779),
    Root("Drug_TD", "DPP4_inhibitors", "Drug", 21600783),
    Root("Drug_TD", "Other_noninsulin_glucose_lowering", "Drug", 21600788),
    # Aubrey core: measurements.
    Root("Creatinine", "Serum_creatinine", "Measurement", 37029387),
    Root("Creatinine", "Serum_creatinine", "Measurement", 37074896),
    # BMI source: zzz3.biomarkers.ipynb cell 14 maps BMI/height/weight to these
    # eight roots; AJ_4.extract_biomarkers.ipynb and
    # T2D_kidney_PPCI_data_preprocess.ipynb contain the resulting concept IDs.
    Root("BMI_components", "BMI", "Measurement", 3038553),
    Root("BMI_components", "BMI", "Measurement", 4245997),
    Root("BMI_components", "Height", "Measurement", 3036277),
    Root("BMI_components", "Height", "Measurement", 3023540),
    Root("BMI_components", "Weight", "Measurement", 3025315),
    Root("BMI_components", "Weight", "Measurement", 3013762),
    Root("BMI_components", "Weight", "Measurement", 3027492),
    Root("BMI_components", "Weight", "Measurement", 3010220),
    Root("HbA1c", "HbA1c", "Measurement", 3004410),
    Root("HbA1c", "HbA1c", "Measurement", 3005673),
    Root("HbA1c", "HbA1c", "Measurement", 4184637),
    Root("SBP or BP", "SBP", "Measurement", 3004249),
    Root("SBP or BP", "SBP", "Measurement", 3018586),
    Root("SBP or BP", "SBP", "Measurement", 3035856),
    Root("SBP or BP", "SBP", "Measurement", 4152194),
    Root("SBP or BP", "SBP", "Measurement", 40758413),
    Root("DBP or BP", "DBP", "Measurement", 3012888),
    Root("DBP or BP", "DBP", "Measurement", 3019962),
    Root("DBP or BP", "DBP", "Measurement", 3034703),
    Root("DBP or BP", "DBP", "Measurement", 4154790),
    Root("UACR", "Direct_UACR", "Measurement", 3001802),
    Root("UACR", "Direct_UACR", "Measurement", 3034485),
    Root("UACR", "Direct_UACR", "Measurement", 4108431),
    Root("UACR", "Urine_albumin", "Measurement", 3000034),
    Root("UACR", "Urine_albumin", "Measurement", 3012516),
    Root("UACR", "Urine_albumin", "Measurement", 3039775),
    Root("UACR", "Urine_albumin", "Measurement", 4152996),
    Root("UACR", "Urine_creatinine", "Measurement", 3001349),
    Root("UACR", "Urine_creatinine", "Measurement", 3017250),
    Root("UACR", "Urine_creatinine", "Measurement", 3037052),
    Root("UACR", "Urine_creatinine", "Measurement", 4150621),
    # One raw extraction with exact logical membership; overlapping descendants
    # are collapsed below so records are never duplicated between the two sets.
    Root("Fasting Glucose", "Glucose_raw", "Measurement", 3037110),
    Root("Fasting Glucose", "Glucose_raw", "Measurement", 4182052),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 4144235),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 4249006),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37035201),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37023397),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37030222),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37034437),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37065054),
    Root("Glucose-non-challenge", "Glucose_raw", "Measurement", 37060543),
    Root("HDL", "HDL", "Measurement", 37035033),
    Root("HDL", "HDL", "Measurement", 4101713),
    Root("LDL", "LDL", "Measurement", 3009966),
    Root("LDL", "LDL", "Measurement", 3028288),
    Root("LDL", "LDL", "Measurement", 3028437),
    Root("LDL", "LDL", "Measurement", 3053341),
    Root("LDL", "LDL", "Measurement", 3035009),
    Root("TotChol", "TotChol", "Measurement", 3027114),
    Root("triglycerides", "triglycerides", "Measurement", 3007943),
    Root("triglycerides", "triglycerides", "Measurement", 3022038),
    Root("triglycerides", "triglycerides", "Measurement", 3022192),
    Root("triglycerides", "triglycerides", "Measurement", 3027997),
    Root("DKA", "DKA", "Condition", 443727),
    # New kidney outcomes.
    Root("Outcome_Dialysis_RRT_procedures", "Hemodialysis", "Procedure", 4120120),
    Root("Outcome_Dialysis_RRT_procedures", "Peritoneal_dialysis", "Procedure", 4324124),
    Root("Outcome_Dialysis_RRT_procedures", "Renal_dialysis", "Procedure", 4146536),
    Root("Outcome_Dialysis_RRT_procedures", "Continuous_RRT", "Procedure", 37018292),
    Root("Outcome_Dialysis_RRT_procedures", "CVVHD", "Procedure", 4051329),
    Root("Outcome_Kidney_transplant_procedures", "Kidney_transplant", "Procedure", 4322471),
    Root("Outcome_ESKD_conditions", "End_stage_renal_disease", "Condition", 193782),
    Root("Outcome_ESKD_conditions", "CKD_stage_5", "Condition", 443611),
    Root("Outcome_ESKD_conditions", "Transplanted_kidney_present", "Condition", 42539502),
    # New baseline kidney covariates.
    Root("covariate_conditions", "CKD_stage_3", "Condition", 443597),
    Root("covariate_conditions", "CKD_stage_3A", "Condition", 45763854),
    Root("covariate_conditions", "CKD_stage_3B", "Condition", 45763855),
    Root("covariate_conditions", "CKD_stage_4", "Condition", 443612),
    Root("covariate_conditions", "Diabetic_kidney_disorder", "Condition", 192279),
    Root("covariate_conditions", "Proteinuria", "Condition", 75650),
    Root("covariate_conditions", "Albuminuria", "Condition", 4168705),
    Root("covariate_conditions", "Microalbuminuria", "Condition", 4195061),
    Root("covariate_conditions", "Grade_A2_albuminuria", "Condition", 42539552),
    Root("covariate_conditions", "Grade_A3_albuminuria", "Condition", 42536676),
    Root("covariate_conditions", "Acute_renal_failure", "Condition", 197320),
    Root("covariate_conditions", "Acute_kidney_injury", "Condition", 761083),
    Root("covariate_procedures", "Kidney_biopsy", "Procedure", 4217034),
    Root("covariate_drugs", "ACE_inhibitors_plain", "Drug", 21601783),
    Root("covariate_drugs", "ACE_inhibitors_combinations", "Drug", 21601801),
    Root("covariate_drugs", "ARB_plain", "Drug", 21601822),
    Root("covariate_drugs", "ARB_combinations", "Drug", 21601832),
    Root("covariate_drugs", "finerenone", "Drug", 1537451),
    Root("covariate_drugs", "spironolactone", "Drug", 970250),
    Root("covariate_drugs", "eplerenone", "Drug", 1309799),
    # Cardiovascular history and blood-pressure drugs (added 2026-10-19; not in the September code): without them the
    # overlap-weighted arms differed in heart-failure history (SGLT2 inhibitor users have more heart failure).
    Root("covariate_conditions", "Heart_failure", "Condition", 316139),
    Root("covariate_conditions", "Ischemic_heart_disease", "Condition", 4185932),
    Root("covariate_conditions", "Ischemic_heart_disease", "Condition", 317576),
    Root("covariate_conditions", "Atrial_fibrillation", "Condition", 313217),
    Root("covariate_conditions", "Stroke", "Condition", 381316),
    Root("covariate_conditions", "Stroke", "Condition", 443454),
    Root("covariate_conditions", "Peripheral_arterial_disease", "Condition", 321052),
    Root("covariate_conditions", "Peripheral_arterial_disease", "Condition", 3654996),
    Root("covariate_drugs", "Beta_blockers", "Drug", 21601664),
    Root("covariate_drugs", "Calcium_channel_blockers", "Drug", 21601744),
    Root("covariate_drugs", "Thiazide_diuretics", "Drug", 21601462),
    Root("covariate_drugs", "Thiazide_diuretics", "Drug", 21601489),
    Root("covariate_drugs", "Thiazide_diuretics", "Drug", 21601542),
    Root("covariate_drugs", "Loop_diuretics", "Drug", 21601516),
    Root("covariate_drugs", "Loop_diuretics", "Drug", 21601553),
    # Cardiovascular layer of the September 2026 final CVD code not already above (heart failure, ischaemic heart
    # disease, atrial fibrillation, stroke, beta-blockers and calcium-channel blockers are).
    Root("covariate_conditions", "Hyperlipidemia", "Condition", 432867),
    Root("covariate_conditions", "Hypertension", "Condition", 320128),
    Root("covariate_conditions", "Obesity", "Condition", 433736),
    Root("covariate_conditions", "Prior_MI", "Condition", 4329847),
    Root("covariate_drugs", "Antiplatelet", "Drug", 21600985),
    Root("covariate_drugs", "Lipid_modifying", "Drug", 21601853),
    Root("covariate_drugs", "VKA", "Drug", 21600962),
    Root("covariate_drugs", "Factor_Xa_inhibitor", "Drug", 43534760),
    Root("covariate_drugs", "Direct_thrombin_inhibitor", "Drug", 21601019),
    # Further cardiovascular risk factors and markers of diabetes severity: diabetic neuropathy and retinopathy, chronic
    # obstructive pulmonary disease, sleep apnoea, tobacco or nicotine dependence, hypoglycaemia, cardiomyopathy, heart
    # valve disorder and systemic glucocorticoids (ATC H02AB).
    Root("covariate_conditions", "Diabetic_neuropathy", "Condition", 376112),
    Root("covariate_conditions", "Diabetic_retinopathy", "Condition", 4174977),
    Root("covariate_conditions", "COPD", "Condition", 255573),
    Root("covariate_conditions", "Sleep_apnea", "Condition", 313459),
    Root("covariate_conditions", "Tobacco_dependence", "Condition", 437264),
    Root("covariate_conditions", "Tobacco_dependence", "Condition", 4209423),
    Root("covariate_conditions", "Hypoglycemia", "Condition", 24609),
    Root("covariate_conditions", "Cardiomyopathy", "Condition", 321319),
    Root("covariate_conditions", "Heart_valve_disorder", "Condition", 4281749),
    Root("covariate_drugs", "Glucocorticoids", "Drug", 21602728),
)

assert len(ROOTS) == 127
assert len({(root.set_name, root.concept_id) for root in ROOTS}) == len(ROOTS)
assert {root.set_name for root in ROOTS} == set(GLP1_WORKSPACE_SETS)
assert {root.domain for root in ROOTS} == {"Condition", "Procedure", "Drug", "Measurement"}


def quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def roots_sql(roots: Iterable[Root] = ROOTS) -> str:
    structs = ",\n    ".join(
        f"STRUCT({quote(r.set_name)} AS set_name, {quote(r.component_name)} AS component_name, "
        f"{quote(r.domain)} AS domain, {r.concept_id} AS root_concept_id)"
        for r in roots
    )
    return f"SELECT * FROM UNNEST([\n    {structs}\n  ])"


def cohort_sql(cdr_dataset: str) -> str:
    """Historical Aubrey T2D-with-genetics cohort from T2D_genetics_PPCI.

    Source: T2D_kidney_PPCI_data_preprocess.ipynb cell 0, generated for the
    All of Us Controlled Tier Dataset v8. Membership is recomputed on the
    current CDR, but the saved Data Builder criteria are preserved exactly.
    """
    rank1_ids = (
        45771064, 43531578, 443729, 4228443, 35626070, 36714116,
        45770928, 43530689, 609105, 43530690, 45770880, 609114,
        609119, 45773064, 40485020, 609117, 4193704, 609116,
        43531010, 609095, 201530, 443732, 43531651, 4222415,
        43531564, 4200875, 40482801, 201826, 609099, 4129519,
        43530685, 609101, 37018728, 45769905, 609096, 4140466,
    )
    ids = ", ".join(map(str, rank1_ids))
    return f"""
SELECT DISTINCT cb_search_person.person_id
FROM `{cdr_dataset}.cb_search_person` AS cb_search_person
WHERE cb_search_person.person_id IN (
  SELECT criteria.person_id
  FROM (
    SELECT DISTINCT person_id, entry_date, concept_id
    FROM `{cdr_dataset}.cb_search_all_events`
    WHERE concept_id IN (
      SELECT DISTINCT c.concept_id
      FROM `{cdr_dataset}.cb_criteria` AS c
      JOIN (
        SELECT CAST(cr.id AS STRING) AS id
        FROM `{cdr_dataset}.cb_criteria` AS cr
        WHERE cr.concept_id IN ({ids})
          AND cr.full_text LIKE '%_rank1]%'
      ) AS a
        ON c.path LIKE CONCAT('%.', a.id, '.%')
        OR c.path LIKE CONCAT('%.', a.id)
        OR c.path LIKE CONCAT(a.id, '.%')
        OR c.path = a.id
      WHERE c.is_standard = 1
        AND c.is_selectable = 1
    )
      AND is_standard = 1
  ) AS criteria
)
AND cb_search_person.person_id IN (
  SELECT p.person_id
  FROM `{cdr_dataset}.cb_search_person` AS p
  WHERE p.has_whole_genome_variant = 1
)
""".strip()

def shared_ctes(cdr_dataset: str, index_dataset: str) -> str:
    return f"""
WITH cohort AS (
{cohort_sql(cdr_dataset)}
),
roots AS (
  {roots_sql()}
),
expanded AS (
  SELECT DISTINCT
    r.set_name,
    r.component_name,
    r.domain,
    ca.descendant_concept_id AS concept_id
  FROM roots AS r
  JOIN `{cdr_dataset}.concept_ancestor` AS ca
    ON ca.ancestor_concept_id = r.root_concept_id
  UNION DISTINCT
  SELECT set_name, component_name, domain, root_concept_id AS concept_id
  FROM roots
),
expanded_collapsed AS (
  SELECT
    domain,
    concept_id,
    STRING_AGG(DISTINCT set_name, ' | ' ORDER BY set_name) AS set_name,
    STRING_AGG(DISTINCT component_name, ' | ' ORDER BY component_name) AS component_name
  FROM expanded
  GROUP BY domain, concept_id
)
""".strip()


def build_queries(cdr_dataset: str, index_dataset: str) -> Dict[str, str]:
    ctes = shared_ctes(cdr_dataset, index_dataset)
    cohort = cohort_sql(cdr_dataset)
    return {
        "cohort_count": f"""
WITH cohort AS ({cohort})
SELECT COUNT(DISTINCT person_id) AS person_count
FROM cohort
""",
        "concept_audit": f"""
WITH roots AS ({roots_sql()})
SELECT
  roots.set_name,
  roots.component_name,
  roots.domain AS expected_domain,
  roots.root_concept_id,
  concept.concept_name,
  concept.domain_id AS actual_domain,
  concept.standard_concept,
  concept.invalid_reason
FROM roots
LEFT JOIN `{cdr_dataset}.concept` AS concept
  ON concept.concept_id = roots.root_concept_id
ORDER BY roots.set_name, roots.component_name, roots.root_concept_id
""",
        "conditions": f"""{ctes}
SELECT
  e.set_name,
  e.component_name,
  c.person_id,
  c.condition_concept_id,
  concept.concept_name AS standard_concept_name,
  c.condition_start_datetime,
  c.condition_end_datetime
FROM `{cdr_dataset}.condition_occurrence` AS c
JOIN cohort USING (person_id)
JOIN expanded_collapsed AS e
  ON e.domain = 'Condition' AND e.concept_id = c.condition_concept_id
LEFT JOIN `{cdr_dataset}.concept` AS concept
  ON concept.concept_id = c.condition_concept_id
""",
        "procedures": f"""{ctes}
SELECT
  e.set_name,
  e.component_name,
  p.person_id,
  p.procedure_concept_id,
  concept.concept_name AS standard_concept_name,
  p.procedure_datetime,
  DATE(p.procedure_datetime) AS procedure_date
FROM `{cdr_dataset}.procedure_occurrence` AS p
JOIN cohort USING (person_id)
JOIN expanded_collapsed AS e
  ON e.domain = 'Procedure' AND e.concept_id = p.procedure_concept_id
LEFT JOIN `{cdr_dataset}.concept` AS concept
  ON concept.concept_id = p.procedure_concept_id
""",
        "drugs": f"""{ctes}
SELECT
  e.set_name,
  e.component_name,
  d.person_id,
  d.drug_concept_id,
  concept.concept_name AS standard_concept_name,
  d.drug_exposure_start_datetime,
  d.drug_exposure_end_datetime,
  d.days_supply
FROM `{cdr_dataset}.drug_exposure` AS d
JOIN cohort USING (person_id)
JOIN expanded_collapsed AS e
  ON e.domain = 'Drug' AND e.concept_id = d.drug_concept_id
LEFT JOIN `{cdr_dataset}.concept` AS concept
  ON concept.concept_id = d.drug_concept_id
""",
        "measurements": f"""{ctes}
SELECT
  e.set_name,
  e.component_name,
  m.person_id,
  m.measurement_concept_id,
  concept.concept_name AS standard_concept_name,
  m.measurement_datetime,
  m.value_as_number,
  m.unit_concept_id,
  unit.concept_name AS unit_concept_name
FROM `{cdr_dataset}.measurement` AS m
JOIN cohort USING (person_id)
JOIN expanded_collapsed AS e
  ON e.domain = 'Measurement' AND e.concept_id = m.measurement_concept_id
LEFT JOIN `{cdr_dataset}.concept` AS concept
  ON concept.concept_id = m.measurement_concept_id
LEFT JOIN `{cdr_dataset}.concept` AS unit
  ON unit.concept_id = m.unit_concept_id
""",
        # These three use current Data Explorer index names/column labels. Dry-run
        # them first; if Verily changed an index schema, adjust only these queries.
        "demographics": f"""
WITH cohort AS ({cohort})
SELECT
  p.id AS person_id,
  p.gender,
  p.date_of_birth,
  p.race,
  p.ethnicity,
  p.sex_at_birth,
  p.self_reported_category
FROM `{index_dataset}.T_ENT_person` AS p
JOIN cohort ON cohort.person_id = p.id
""",
        "surveys": f"""
WITH cohort AS ({cohort})
SELECT
  s.person_id,
  s.survey_datetime,
  s.T_DISP_survey AS survey,
  s.question_concept_id,
  s.T_DISP_question AS question,
  s.answer_concept_id,
  s.T_DISP_answer AS answer
FROM `{index_dataset}.T_ENT_surveyOccurrence` AS s
JOIN cohort USING (person_id)
WHERE LOWER(s.T_DISP_survey) IN (
  'the basics',
  'lifestyle',
  'healthcare access & utilization',
  'social determinants of health'
)
""",
        "zip_ses": f"""
WITH cohort AS ({cohort})
SELECT
  z.person_id,
  z.observation_datetime_utc AS observation_datetime,
  z.assisted_income AS fraction_assisted_income,
  z.high_school_education AS fraction_high_school_edu,
  z.median_income,
  z.no_health_insurance AS fraction_no_health_ins,
  z.poverty AS fraction_poverty,
  z.deprivation_index
FROM `{index_dataset}.T_ENT_zipcodeSocioeconomic` AS z
JOIN cohort USING (person_id)
""",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdr", default=os.getenv("AOU_CDR_DATASET", DEFAULT_CDR))
    parser.add_argument("--index", default=os.getenv("AOU_INDEX_DATASET", DEFAULT_INDEX))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--query", action="append", help="Run/dry-run only this named query; repeatable")
    parser.add_argument("--print-sql", metavar="NAME", help="Print one generated SQL query and exit")
    parser.add_argument("--output-dir", default="tte_extract")
    parser.add_argument("--page-size", type=int, default=100_000)
    return parser.parse_args()


def select_queries(queries: Dict[str, str], names: list[str] | None) -> Dict[str, str]:
    if not names:
        return queries
    unknown = sorted(set(names) - set(queries))
    if unknown:
        raise SystemExit(f"Unknown query name(s): {', '.join(unknown)}")
    return {name: queries[name] for name in names}


def stream_query_to_parquet(client, sql: str, output_dir: Path, name: str, page_size: int) -> tuple[int, Path]:
    """Atomically write DataFrame-sized Parquet parts, never one huge frame."""
    target_dir = output_dir / name
    if target_dir.exists():
        raise FileExistsError(
            f"Refusing to mix results with existing directory: {target_dir}. "
            "Move/delete it or choose another --output-dir."
        )
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = target_dir.parent / f".{name}.partial-{uuid.uuid4().hex}"
    partial_dir.mkdir()
    try:
        rows = client.query(sql).result(page_size=page_size)
        total_rows = 0
        part_count = 0
        for part_count, frame in enumerate(rows.to_dataframe_iterable(), start=1):
            frame.to_parquet(
                partial_dir / f"part-{part_count - 1:05d}.parquet", index=False
            )
            total_rows += len(frame)
        if part_count == 0:
            # Empty results still get a valid Parquet file with the BigQuery schema.
            rows.to_dataframe(create_bqstorage_client=False).to_parquet(
                partial_dir / "part-00000.parquet", index=False
            )
        partial_dir.replace(target_dir)
    except BaseException:
        # A failed export must never leave a final-looking, incomplete directory.
        shutil.rmtree(partial_dir, ignore_errors=True)
        raise
    return total_rows, target_dir


def assert_output_targets_available(output_dir: Path, names: Iterable[str]) -> None:
    """Fail before submitting any query if one selected output already exists."""
    existing = [output_dir / name for name in names if (output_dir / name).exists()]
    if existing:
        formatted = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to mix results with existing output director{'y' if len(existing) == 1 else 'ies'}: "
            f"{formatted}. Move/delete them or choose another --output-dir."
        )


def main() -> None:
    args = parse_args()
    if args.dry_run and args.run:
        raise SystemExit("Choose either --dry-run or --run")
    if args.run and not args.query:
        raise SystemExit("--run requires at least one explicit --query selection")
    if args.page_size <= 0:
        raise SystemExit("--page-size must be positive")
    queries = select_queries(build_queries(args.cdr, args.index), args.query)
    if args.print_sql:
        all_queries = build_queries(args.cdr, args.index)
        if args.print_sql not in all_queries:
            raise SystemExit(f"Unknown query name: {args.print_sql}")
        print(all_queries[args.print_sql])
        return
    print(f"CDR dataset:   {args.cdr}")
    print(f"Index dataset: {args.index}")
    print(f"Root rows:     {len(ROOTS)}")
    print("Queries:       " + ", ".join(queries))
    if not args.dry_run and not args.run:
        print("No query submitted. Re-run with --dry-run after the AoU server starts.")
        return

    from google.cloud import bigquery

    client = bigquery.Client()
    if args.dry_run:
        for name, sql in queries.items():
            config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
            job = client.query(sql, job_config=config)
            gib = job.total_bytes_processed / (1024**3)
            print(f"{name:14s} OK; estimated {gib:,.3f} GiB")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assert_output_targets_available(output_dir, queries)
    for name, sql in queries.items():
        print(f"Running {name} ...")
        row_count, target = stream_query_to_parquet(
            client, sql, output_dir, name, args.page_size
        )
        print(f"{name:14s} {row_count:,} rows -> {target}/part-*.parquet")



# ---- Environment, design constants and query helpers -----------------------------------------------------------------

import gc
import math
import platform
import random
import re
import time
import warnings
from dataclasses import asdict

import numpy as np
import pandas as pd
from IPython.display import display, Markdown
from google.cloud import bigquery
from scipy.stats import norm
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 180)

RANDOM_STATE = 2026
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
INDEX_START = COHORT_SETTINGS['index_start']
INDEX_END = COHORT_SETTINGS['index_end']
ADMIN_END = COHORT_SETTINGS['admin_end']
MAX_FOLLOWUP_DAYS = 1095
PRIMARY_CONFIRM_DAYS = 28
SENSITIVITY_CONFIRM_DAYS = (14, 28, 60, 90)
PS_CLIP = (0.01, 0.99)
COX_RIDGE = 1e-3

CDR = DEFAULT_CDR
INDEX_DATASET = DEFAULT_INDEX
client = bigquery.Client()

def query_df(sql: str, label: str) -> pd.DataFrame:
    start = time.time()
    frame = client.query(sql).to_dataframe(create_bqstorage_client=False)
    elapsed = time.time() - start
    print(f"{label}: {len(frame):,} rows in {elapsed:,.1f}s")
    return frame

def dry_run(sql: str) -> float:
    cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(sql, job_config=cfg)
    return job.total_bytes_processed / (1024 ** 3)

print("Python:", platform.python_version())
print("pandas:", pd.__version__, "numpy:", np.__version__, "sklearn:", sklearn_version)
print("CDR:", CDR)
print("Index dataset:", INDEX_DATASET)
print("Primary confirmation gap:", PRIMARY_CONFIRM_DAYS, "days")


# ---- Cohort SQL: T2D criteria, drug-class roots of the comparisons, first exposures and new-user episodes ------------
PAIR_CTES = r'''
WITH cohort AS (SELECT DISTINCT cb_search_person.person_id
FROM `{cdr}.cb_search_person` AS cb_search_person
WHERE cb_search_person.person_id IN (
  SELECT criteria.person_id
  FROM (
    SELECT DISTINCT person_id, entry_date, concept_id
    FROM `{cdr}.cb_search_all_events`
    WHERE concept_id IN (
      SELECT DISTINCT c.concept_id
      FROM `{cdr}.cb_criteria` AS c
      JOIN (
        SELECT CAST(cr.id AS STRING) AS id
        FROM `{cdr}.cb_criteria` AS cr
        WHERE cr.concept_id IN (45771064, 43531578, 443729, 4228443, 35626070, 36714116, 45770928, 43530689, 609105, 43530690, 45770880, 609114, 609119, 45773064, 40485020, 609117, 4193704, 609116, 43531010, 609095, 201530, 443732, 43531651, 4222415, 43531564, 4200875, 40482801, 201826, 609099, 4129519, 43530685, 609101, 37018728, 45769905, 609096, 4140466)
          AND cr.full_text LIKE '%_rank1]%'
      ) AS a
        ON c.path LIKE CONCAT('%.', a.id, '.%')
        OR c.path LIKE CONCAT('%.', a.id)
        OR c.path LIKE CONCAT(a.id, '.%')
        OR c.path = a.id
      WHERE c.is_standard = 1
        AND c.is_selectable = 1
    )
      AND is_standard = 1
  ) AS criteria
)),target_roots AS ({target_roots}),
 target_concepts AS (SELECT DISTINCT r.pair_id,r.arm,ca.descendant_concept_id concept_id FROM target_roots r JOIN `{cdr}`.concept_ancestor ca ON ca.ancestor_concept_id=r.root_concept_id UNION DISTINCT SELECT pair_id,arm,root_concept_id FROM target_roots),
 target_concept_map AS (SELECT pair_id,concept_id,ANY_VALUE(arm) mapped_arm FROM target_concepts GROUP BY pair_id,concept_id HAVING COUNT(DISTINCT arm)=1),
 target_exposures AS (SELECT DISTINCT m.pair_id,d.person_id,DATE(d.drug_exposure_start_datetime) start_date,m.mapped_arm arm FROM `{cdr}`.drug_exposure d JOIN cohort USING(person_id) JOIN target_concept_map m ON m.concept_id=d.drug_concept_id LEFT JOIN `{cdr}`.concept c ON c.concept_id=d.drug_concept_id WHERE d.drug_exposure_start_datetime IS NOT NULL AND LOWER(COALESCE(c.concept_name,'')) NOT LIKE '%tirzepatide%'),
 first_dates AS (SELECT pair_id,person_id,MIN(IF(arm='GLP1',start_date,NULL)) first_glp1_date,MIN(IF(arm='DPP4_or_SU',start_date,NULL)) first_comparator_date FROM target_exposures GROUP BY 1,2),
 episode_base AS (SELECT pair_id,person_id,first_glp1_date index_date,'GLP1' treatment_group,1 A,CAST(NULL AS DATE) switch_date FROM first_dates WHERE first_glp1_date BETWEEN DATE '{index_start}' AND DATE '{index_end}' AND (first_comparator_date IS NULL OR first_comparator_date!=first_glp1_date) UNION ALL SELECT pair_id,person_id,first_comparator_date index_date,'DPP4_or_SU' treatment_group,0 A,first_glp1_date switch_date FROM first_dates WHERE first_comparator_date BETWEEN DATE '{index_start}' AND DATE '{index_end}' AND (first_glp1_date IS NULL OR first_comparator_date<first_glp1_date)),
 episodes AS (SELECT CONCAT(pair_id,'|',CAST(person_id AS STRING),'_',FORMAT_DATE('%Y%m%d',index_date),'_',treatment_group) episode_id,pair_id,person_id,index_date,treatment_group,A,switch_date,LEAST(DATE_ADD(index_date,INTERVAL 1095 DAY),DATE '{admin_end}',COALESCE(switch_date,DATE '9999-12-31')) censor_date FROM episode_base)
'''.format(cdr=CDR, index_dataset=INDEX_DATASET, index_start=INDEX_START.strftime('%Y-%m-%d'), index_end=INDEX_END.strftime('%Y-%m-%d'), admin_end=ADMIN_END.strftime('%Y-%m-%d'), target_roots=target_roots_sql())


# ---- Reusable episode CTE --------------------------------------------------------------------------------------------
def episode_ctes():
    return PAIR_CTES

episode_sql = f"""
{episode_ctes()}
SELECT
  e.*,
  p.gender AS gender_concept_id,
  COALESCE(gender_concept.concept_name, CAST(p.gender AS STRING)) AS gender,
  p.date_of_birth,
  p.race AS race_concept_id,
  COALESCE(race_concept.concept_name, CAST(p.race AS STRING)) AS race,
  p.ethnicity AS ethnicity_concept_id,
  COALESCE(ethnicity_concept.concept_name, CAST(p.ethnicity AS STRING)) AS ethnicity,
  p.sex_at_birth AS sex_at_birth_concept_id,
  COALESCE(sex_concept.concept_name, CAST(p.sex_at_birth AS STRING)) AS sex_at_birth,
  p.self_reported_category
FROM episodes e
LEFT JOIN `{INDEX_DATASET}.T_ENT_person` p ON p.id = e.person_id
LEFT JOIN `{CDR}.concept` gender_concept ON gender_concept.concept_id = p.gender
LEFT JOIN `{CDR}.concept` race_concept ON race_concept.concept_id = p.race
LEFT JOIN `{CDR}.concept` ethnicity_concept ON ethnicity_concept.concept_id = p.ethnicity
LEFT JOIN `{CDR}.concept` sex_concept ON sex_concept.concept_id = p.sex_at_birth
WHERE e.censor_date > e.index_date
"""

print("Episode query dry-run GiB:", round(dry_run(episode_sql), 3))
broad_episodes_df = query_df(episode_sql, "broad treatment episodes")
for col in ["index_date", "switch_date", "censor_date", "date_of_birth"]:
    broad_episodes_df[col] = pd.to_datetime(
        broad_episodes_df[col], errors="coerce", utc=True
    ).dt.tz_convert(None)
broad_episodes_df = broad_episodes_df.sort_values(
    ["person_id", "index_date", "treatment_group", "episode_id"],
    kind="mergesort",
).reset_index(drop=True)

episode_qa_df = pd.DataFrame({
    "metric": ["rows", "persons", "duplicate episode_id", "max rows/person", "GLP1 rows", "comparator rows"],
    "value": [
        len(broad_episodes_df), broad_episodes_df.person_id.nunique(),
        broad_episodes_df.episode_id.duplicated().sum(),
        broad_episodes_df.groupby("person_id").size().max(),
        (broad_episodes_df.A == 1).sum(), (broad_episodes_df.A == 0).sum(),
    ],
})
display(episode_qa_df)
assert len(broad_episodes_df) > 0
assert broad_episodes_df.episode_id.is_unique
assert broad_episodes_df.groupby(["pair_id", "person_id"]).size().max() <= 2
assert set(broad_episodes_df.A.unique()) == {0, 1}
print("P2 QA PASSED — initiation rows are unique and treatment arms are valid.")


# ---- Follow-up ends at the earliest of index + 1095 days, the administrative end, treatment switch, death and the end of the observation period ----
STRICT_FOLLOWUP = True
print("follow-up also censored at death and observation-period end")
if STRICT_FOLLOWUP:
    _pids = [int(x) for x in broad_episodes_df.person_id.unique()]
    _fu_sql = ("SELECT p.person_id, DATE(d.death_date) AS death_date, "
               "MAX(DATE(o.observation_period_end_date)) AS obs_end "
               "FROM `" + CDR + ".person` p "
               "LEFT JOIN `" + CDR + ".death` d ON d.person_id = p.person_id "
               "LEFT JOIN `" + CDR + ".observation_period` o ON o.person_id = p.person_id "
               "WHERE p.person_id IN UNNEST(@pids) GROUP BY p.person_id, d.death_date")
    _cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter("pids", "INT64", _pids)])
    _fu = client.query(_fu_sql, job_config=_cfg).result().to_dataframe(create_bqstorage_client=False)
    _fu["death_date"] = pd.to_datetime(_fu.death_date)
    _fu["obs_end"] = pd.to_datetime(_fu.obs_end)
    _n0 = len(broad_episodes_df)
    broad_episodes_df = broad_episodes_df.merge(_fu, on="person_id", how="left")
    _FAR = pd.Timestamp("2262-01-01")
    _old = pd.to_datetime(broad_episodes_df.censor_date)
    _new = (_old.combine(broad_episodes_df.death_date.fillna(_FAR), min)
                .combine(broad_episodes_df.obs_end.fillna(_FAR), min))
    print("follow-up shortened for %d of %d episodes (%.2f%%)"
          % (int((_new < _old).sum()), _n0, 100 * float((_new < _old).mean())))
    broad_episodes_df["censor_date"] = _new
    broad_episodes_df = broad_episodes_df[
        broad_episodes_df.censor_date > pd.to_datetime(broad_episodes_df.index_date)].copy()
    print("episodes with positive follow-up left: %d (dropped %d)"
          % (len(broad_episodes_df), _n0 - len(broad_episodes_df)))


# ---- Baseline creatinine and eGFR (a covariate here) ------------------------------------------------------------------
CREATININE_ROOTS = (37029387, 37074896)

baseline_creatinine_sql = f"""
{episode_ctes()},
creatinine_concepts AS (
  SELECT DISTINCT ca.descendant_concept_id AS concept_id
  FROM UNNEST([{','.join(map(str, CREATININE_ROOTS))}]) AS root_id
  JOIN `{CDR}.concept_ancestor` ca ON ca.ancestor_concept_id = root_id
  UNION DISTINCT
  SELECT concept_id FROM UNNEST([{','.join(map(str, CREATININE_ROOTS))}]) AS concept_id
)
SELECT
  e.episode_id, e.person_id, e.index_date,
  m.measurement_datetime, m.value_as_number, m.unit_concept_id,
  u.concept_name AS unit_name
FROM episodes e
JOIN `{CDR}.measurement` m ON m.person_id = e.person_id
JOIN creatinine_concepts c ON c.concept_id = m.measurement_concept_id
LEFT JOIN `{CDR}.concept` u ON u.concept_id = m.unit_concept_id
WHERE m.value_as_number IS NOT NULL
  AND DATE(m.measurement_datetime) BETWEEN DATE_SUB(e.index_date, INTERVAL 730 DAY) AND e.index_date
"""

baseline_creatinine_raw_df = query_df(baseline_creatinine_sql, "baseline creatinine candidates")
baseline_creatinine_raw_df["measurement_datetime"] = pd.to_datetime(
    baseline_creatinine_raw_df["measurement_datetime"], errors="coerce", utc=True
).dt.tz_convert(None)

def sex_binary(row: pd.Series) -> str | None:
    for value in (row.get("sex_at_birth"), row.get("gender")):
        text = str(value).strip().lower()
        if text == "female" or "female" in text:
            return "Female"
        if text == "male" or re.search(r"\bmale\b", text):
            return "Male"
    return None

def creatinine_to_mg_dl(value, unit_name, unit_concept_id=None):
    if pd.isna(value):
        return np.nan
    value = float(value)
    unit = str(unit_name).lower()
    if "µmol" in unit or "umol" in unit or "micromol" in unit:
        value = value / 88.4
    elif "mmol/l" in unit:
        value = value * 11.312
    elif (
        "mg/dl" in unit
        or "milligram per deciliter" in unit
        or (pd.notna(unit_concept_id) and int(unit_concept_id) == 8840)
    ):
        pass
    elif 0.1 <= value <= 20:
        pass
    else:
        return np.nan
    return value if 0.1 <= value <= 20 else np.nan

def egfr_2021(scr_mg_dl, age, sex):
    if not np.isfinite(scr_mg_dl) or not np.isfinite(age) or sex not in {"Female", "Male"}:
        return np.nan
    kappa = 0.7 if sex == "Female" else 0.9
    alpha = -0.241 if sex == "Female" else -0.302
    ratio = scr_mg_dl / kappa
    female_factor = 1.012 if sex == "Female" else 1.0
    return 142.0 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.200 * 0.9938 ** age * female_factor

episode_demo = broad_episodes_df.set_index("episode_id")
baseline_creatinine_raw_df = baseline_creatinine_raw_df.join(
    episode_demo[["date_of_birth", "sex_at_birth", "gender"]], on="episode_id"
)
baseline_creatinine_raw_df["sex_binary"] = baseline_creatinine_raw_df.apply(sex_binary, axis=1)
baseline_creatinine_raw_df["age_at_measurement"] = (
    baseline_creatinine_raw_df.measurement_datetime.dt.normalize()
    - pd.to_datetime(
        baseline_creatinine_raw_df.date_of_birth, errors="coerce", utc=True
    ).dt.tz_convert(None).dt.normalize()
).dt.days / 365.25
baseline_creatinine_raw_df["creatinine_mg_dl"] = baseline_creatinine_raw_df.apply(
    lambda r: creatinine_to_mg_dl(r.value_as_number, r.unit_name, r.unit_concept_id), axis=1
)
baseline_creatinine_raw_df["egfr"] = baseline_creatinine_raw_df.apply(
    lambda r: egfr_2021(r.creatinine_mg_dl, r.age_at_measurement, r.sex_binary), axis=1
)

valid_baseline = baseline_creatinine_raw_df.dropna(subset=["egfr"]).copy()
latest_baseline_datetime = valid_baseline.groupby("episode_id")["measurement_datetime"].transform("max")
latest_baseline_candidates = valid_baseline.loc[
    valid_baseline.measurement_datetime.eq(latest_baseline_datetime)
].copy()

# Multiple records can share the latest timestamp. Use their converted-creatinine
# median so neither query row order nor an extreme value determines eligibility.
baseline_egfr_df = (
    latest_baseline_candidates.groupby(
        ["episode_id", "measurement_datetime", "sex_binary"],
        as_index=False,
        sort=True,
    )
    .agg(
        creatinine_mg_dl=("creatinine_mg_dl", "median"),
        age_at_measurement=("age_at_measurement", "median"),
    )
)
baseline_egfr_df["egfr"] = baseline_egfr_df.apply(
    lambda r: egfr_2021(r.creatinine_mg_dl, r.age_at_measurement, r.sex_binary), axis=1
)
baseline_egfr_df = baseline_egfr_df[[
    "episode_id", "measurement_datetime", "creatinine_mg_dl", "egfr"
]].rename(columns={
    "measurement_datetime": "baseline_creatinine_datetime",
    "creatinine_mg_dl": "baseline_creatinine_mg_dl",
    "egfr": "baseline_egfr",
})

# ---- Eligible cohort, MACE4 outcome and post-index cardiovascular records ----------------------------------------------
# Eligibility of the September 2026 final CVD code for MACE4: adults with binary sex whose index date lies inside the
# observation period, with no qualifying MACE4 event on or before the index date and no acute encounter spanning the
# index date that is linked to a MACE4 component. Baseline eGFR is a covariate here, not an eligibility criterion.
# A qualifying event is an acute myocardial infarction, stroke, heart failure or coded sudden cardiac death condition
# recorded in an inpatient or emergency visit (linked by visit id, or by date when the visit id is missing); the event
# date is the condition date.
MACE4_COMPONENTS = ("AMI", "stroke", "HF", "SCD")


def query_persons(sql, person_ids, label):
    """Run a SQL script whose person set is the array parameter @pids."""
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter("pids", "INT64", sorted(int(x) for x in pd.unique(person_ids)))])
    t0 = time.time()
    frame = client.query(sql, job_config=cfg).result().to_dataframe(create_bqstorage_client=False)
    print("%s: %d rows in %.0f s" % (label, len(frame), time.time() - t0), flush=True)
    return frame


def fill_sql(template):
    return (template.replace("@CDR@", CDR).replace("@ADMIN_END@", ADMIN_END.strftime("%Y-%m-%d"))
            .replace("@FROM@", INDEX_START.strftime("%Y-%m-%d")).replace("@EPISODES@", episode_ctes()))


EVENT_SQL = fill_sql(r"""
CREATE TEMP TABLE people AS SELECT person_id FROM UNNEST(@pids) AS person_id;
CREATE TEMP TABLE dxmap AS SELECT DISTINCT r.label,ca.descendant_concept_id id FROM (SELECT 'T2D' label,201826 root UNION ALL SELECT 'T2D' label,443734 root UNION ALL SELECT 'T2D' label,443767 root UNION ALL SELECT 'T2D' label,192279 root UNION ALL SELECT 'T1D' label,201254 root UNION ALL SELECT 'T1D' label,435216 root UNION ALL SELECT 'T1D' label,200687 root UNION ALL SELECT 'T1D' label,377821 root UNION ALL SELECT 'T1D' label,318712 root UNION ALL SELECT 'secondary' label,195771 root UNION ALL SELECT 'AMI' label,4329847 root UNION ALL SELECT 'stroke' label,443454 root UNION ALL SELECT 'HF' label,316139 root UNION ALL SELECT 'SCD' label,4048809 root UNION ALL SELECT 'SCD' label,321042 root UNION ALL SELECT 'SCD' label,442289 root UNION ALL SELECT 'SCD' label,4317150 root UNION ALL SELECT 'SCD' label,4132309 root UNION ALL SELECT 'AKI' label,197320 root UNION ALL SELECT 'AKI' label,432961 root UNION ALL SELECT 'AKI' label,444044 root UNION ALL SELECT 'CVD' label,319844 root UNION ALL SELECT 'CVD' label,321318 root UNION ALL SELECT 'CVD' label,312337 root UNION ALL SELECT 'CVD' label,4278217 root UNION ALL SELECT 'CVD' label,40484167 root UNION ALL SELECT 'CVD' label,318443 root UNION ALL SELECT 'CVD' label,40479625 root UNION ALL SELECT 'CVD' label,372924 root UNION ALL SELECT 'CVD' label,376713 root UNION ALL SELECT 'CVD' label,381591 root UNION ALL SELECT 'CVD' label,315286 root UNION ALL SELECT 'CVD' label,44782819 root UNION ALL SELECT 'CVD' label,316995 root UNION ALL SELECT 'CVD' label,442774 root UNION ALL SELECT 'CVD' label,439847 root UNION ALL SELECT 'CVD' label,434056 root UNION ALL SELECT 'CVD' label,4146311 root UNION ALL SELECT 'CVD' label,4329847 root UNION ALL SELECT 'CVD' label,4296029 root UNION ALL SELECT 'CVD' label,317309 root UNION ALL SELECT 'CVD' label,321822 root UNION ALL SELECT 'CVD' label,313928 root UNION ALL SELECT 'CVD' label,44782775 root UNION ALL SELECT 'CVD' label,441039 root UNION ALL SELECT 'CVD' label,4067424 root UNION ALL SELECT 'CVD' label,443239 root UNION ALL SELECT 'CVD' label,4318842 root UNION ALL SELECT 'CVD' label,432923 root UNION ALL SELECT 'CVD' label,439040 root UNION ALL SELECT 'CVD' label,4141106 root UNION ALL SELECT 'CVD' label,4194610 root UNION ALL SELECT 'CVD' label,4189293 root) r JOIN `@CDR@`.concept_ancestor ca ON ca.ancestor_concept_id=r.root
UNION DISTINCT SELECT 'stroke',id FROM UNNEST([372924,375557,441874,376713,439847,432923,43530727,4148906]) id
UNION DISTINCT SELECT 'CVD',id FROM UNNEST([314659,134057,321052]) id;
DELETE FROM dxmap WHERE (label='AMI' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=314666)) OR (label='HF' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=315295)) OR (label='SCD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=437894)) OR (label='CVD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id IN (4124841,40484541,312902,4288310,316494,4313767,372721,40480453,46272492,4324690,441246,380113,192763,4275428,260841,318137,320749,440417,380943,320741,4132546,318169,443752,432346)));

CREATE TEMP TABLE cd AS
SELECT c.person_id,m.label,c.condition_start_date dx_date,c.visit_occurrence_id
FROM `@CDR@.condition_occurrence` c JOIN people USING(person_id)
JOIN dxmap m ON m.id=c.condition_concept_id
WHERE m.label IN ('AMI','HF','stroke','SCD') AND c.condition_start_date<=DATE '@ADMIN_END@';
CREATE TEMP TABLE acute_codes AS SELECT descendant_concept_id FROM `@CDR@.concept_ancestor` WHERE ancestor_concept_id IN (262,9201,9203) UNION DISTINCT SELECT id FROM UNNEST([262,9201,9203]) id;
CREATE TEMP TABLE av AS
SELECT v.person_id,v.visit_occurrence_id,v.visit_start_date,COALESCE(v.visit_end_date,v.visit_start_date) visit_end_date,v.visit_end_date IS NULL imputed_end
FROM `@CDR@.visit_occurrence` v JOIN people USING(person_id)
JOIN acute_codes ac ON ac.descendant_concept_id=v.visit_concept_id WHERE TRUE
AND v.visit_start_date<=DATE '@ADMIN_END@';
SELECT DISTINCT c.person_id,c.label,c.dx_date,v.visit_start_date,v.visit_end_date,
CASE WHEN c.visit_occurrence_id=v.visit_occurrence_id THEN 'explicit_id' WHEN c.visit_occurrence_id IS NULL OR c.visit_occurrence_id=0 THEN 'missing_id_date_match' ELSE 'discordant_id_date_match' END linkage
FROM cd c JOIN av v ON c.person_id=v.person_id AND c.dx_date BETWEEN v.visit_start_date AND v.visit_end_date
""")
CVD_HISTORY_SQL = fill_sql(r"""
CREATE TEMP TABLE ep AS @EPISODES@
SELECT * FROM episodes;CREATE TEMP TABLE dxmap AS SELECT DISTINCT r.label,ca.descendant_concept_id id FROM (SELECT 'T2D' label,201826 root UNION ALL SELECT 'T2D' label,443734 root UNION ALL SELECT 'T2D' label,443767 root UNION ALL SELECT 'T2D' label,192279 root UNION ALL SELECT 'T1D' label,201254 root UNION ALL SELECT 'T1D' label,435216 root UNION ALL SELECT 'T1D' label,200687 root UNION ALL SELECT 'T1D' label,377821 root UNION ALL SELECT 'T1D' label,318712 root UNION ALL SELECT 'secondary' label,195771 root UNION ALL SELECT 'AMI' label,4329847 root UNION ALL SELECT 'stroke' label,443454 root UNION ALL SELECT 'HF' label,316139 root UNION ALL SELECT 'SCD' label,4048809 root UNION ALL SELECT 'SCD' label,321042 root UNION ALL SELECT 'SCD' label,442289 root UNION ALL SELECT 'SCD' label,4317150 root UNION ALL SELECT 'SCD' label,4132309 root UNION ALL SELECT 'AKI' label,197320 root UNION ALL SELECT 'AKI' label,432961 root UNION ALL SELECT 'AKI' label,444044 root UNION ALL SELECT 'CVD' label,319844 root UNION ALL SELECT 'CVD' label,321318 root UNION ALL SELECT 'CVD' label,312337 root UNION ALL SELECT 'CVD' label,4278217 root UNION ALL SELECT 'CVD' label,40484167 root UNION ALL SELECT 'CVD' label,318443 root UNION ALL SELECT 'CVD' label,40479625 root UNION ALL SELECT 'CVD' label,372924 root UNION ALL SELECT 'CVD' label,376713 root UNION ALL SELECT 'CVD' label,381591 root UNION ALL SELECT 'CVD' label,315286 root UNION ALL SELECT 'CVD' label,44782819 root UNION ALL SELECT 'CVD' label,316995 root UNION ALL SELECT 'CVD' label,442774 root UNION ALL SELECT 'CVD' label,439847 root UNION ALL SELECT 'CVD' label,434056 root UNION ALL SELECT 'CVD' label,4146311 root UNION ALL SELECT 'CVD' label,4329847 root UNION ALL SELECT 'CVD' label,4296029 root UNION ALL SELECT 'CVD' label,317309 root UNION ALL SELECT 'CVD' label,321822 root UNION ALL SELECT 'CVD' label,313928 root UNION ALL SELECT 'CVD' label,44782775 root UNION ALL SELECT 'CVD' label,441039 root UNION ALL SELECT 'CVD' label,4067424 root UNION ALL SELECT 'CVD' label,443239 root UNION ALL SELECT 'CVD' label,4318842 root UNION ALL SELECT 'CVD' label,432923 root UNION ALL SELECT 'CVD' label,439040 root UNION ALL SELECT 'CVD' label,4141106 root UNION ALL SELECT 'CVD' label,4194610 root UNION ALL SELECT 'CVD' label,4189293 root) r JOIN `@CDR@`.concept_ancestor ca ON ca.ancestor_concept_id=r.root
UNION DISTINCT SELECT 'stroke',id FROM UNNEST([372924,375557,441874,376713,439847,432923,43530727,4148906]) id
UNION DISTINCT SELECT 'CVD',id FROM UNNEST([314659,134057,321052]) id;
DELETE FROM dxmap WHERE (label='AMI' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=314666)) OR (label='HF' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=315295)) OR (label='SCD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=437894)) OR (label='CVD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id IN (4124841,40484541,312902,4288310,316494,4313767,372721,40480453,46272492,4324690,441246,380113,192763,4275428,260841,318137,320749,440417,380943,320741,4132546,318169,443752,432346)));
CREATE TEMP TABLE cvhist AS
SELECT e.episode_id,1 cv_ascvd_history,MAX(IF(c.condition_start_date>=DATE_SUB(e.index_date,INTERVAL 365 DAY),1,0)) cv_ascvd_recent365
FROM ep e JOIN `@CDR@.condition_occurrence` c ON c.person_id=e.person_id AND c.condition_start_date<e.index_date
JOIN dxmap d ON d.id=c.condition_concept_id AND d.label='CVD' GROUP BY e.episode_id;
CREATE TEMP TABLE procmap AS SELECT DISTINCT descendant_concept_id id FROM `@CDR@.concept_ancestor` WHERE ancestor_concept_id IN (4150819,4331725);
CREATE TEMP TABLE prochist AS SELECT e.episode_id,1 cv_revascularization_history
FROM ep e JOIN `@CDR@.procedure_occurrence` r ON r.person_id=e.person_id AND r.procedure_date<e.index_date JOIN procmap m ON m.id=r.procedure_concept_id GROUP BY e.episode_id;
SELECT e.episode_id,COALESCE(c.cv_ascvd_history,0) cv_ascvd_history,COALESCE(c.cv_ascvd_recent365,0) cv_ascvd_recent365,COALESCE(r.cv_revascularization_history,0) cv_revascularization_history FROM ep e LEFT JOIN cvhist c USING(episode_id) LEFT JOIN prochist r USING(episode_id)
""")
POST_INDEX_SQL = fill_sql(r"""
CREATE TEMP TABLE people AS SELECT person_id FROM UNNEST(@pids) AS person_id;
CREATE TEMP TABLE dxmap AS SELECT DISTINCT r.label,ca.descendant_concept_id id FROM (SELECT 'T2D' label,201826 root UNION ALL SELECT 'T2D' label,443734 root UNION ALL SELECT 'T2D' label,443767 root UNION ALL SELECT 'T2D' label,192279 root UNION ALL SELECT 'T1D' label,201254 root UNION ALL SELECT 'T1D' label,435216 root UNION ALL SELECT 'T1D' label,200687 root UNION ALL SELECT 'T1D' label,377821 root UNION ALL SELECT 'T1D' label,318712 root UNION ALL SELECT 'secondary' label,195771 root UNION ALL SELECT 'AMI' label,4329847 root UNION ALL SELECT 'stroke' label,443454 root UNION ALL SELECT 'HF' label,316139 root UNION ALL SELECT 'SCD' label,4048809 root UNION ALL SELECT 'SCD' label,321042 root UNION ALL SELECT 'SCD' label,442289 root UNION ALL SELECT 'SCD' label,4317150 root UNION ALL SELECT 'SCD' label,4132309 root UNION ALL SELECT 'AKI' label,197320 root UNION ALL SELECT 'AKI' label,432961 root UNION ALL SELECT 'AKI' label,444044 root UNION ALL SELECT 'CVD' label,319844 root UNION ALL SELECT 'CVD' label,321318 root UNION ALL SELECT 'CVD' label,312337 root UNION ALL SELECT 'CVD' label,4278217 root UNION ALL SELECT 'CVD' label,40484167 root UNION ALL SELECT 'CVD' label,318443 root UNION ALL SELECT 'CVD' label,40479625 root UNION ALL SELECT 'CVD' label,372924 root UNION ALL SELECT 'CVD' label,376713 root UNION ALL SELECT 'CVD' label,381591 root UNION ALL SELECT 'CVD' label,315286 root UNION ALL SELECT 'CVD' label,44782819 root UNION ALL SELECT 'CVD' label,316995 root UNION ALL SELECT 'CVD' label,442774 root UNION ALL SELECT 'CVD' label,439847 root UNION ALL SELECT 'CVD' label,434056 root UNION ALL SELECT 'CVD' label,4146311 root UNION ALL SELECT 'CVD' label,4329847 root UNION ALL SELECT 'CVD' label,4296029 root UNION ALL SELECT 'CVD' label,317309 root UNION ALL SELECT 'CVD' label,321822 root UNION ALL SELECT 'CVD' label,313928 root UNION ALL SELECT 'CVD' label,44782775 root UNION ALL SELECT 'CVD' label,441039 root UNION ALL SELECT 'CVD' label,4067424 root UNION ALL SELECT 'CVD' label,443239 root UNION ALL SELECT 'CVD' label,4318842 root UNION ALL SELECT 'CVD' label,432923 root UNION ALL SELECT 'CVD' label,439040 root UNION ALL SELECT 'CVD' label,4141106 root UNION ALL SELECT 'CVD' label,4194610 root UNION ALL SELECT 'CVD' label,4189293 root) r JOIN `@CDR@`.concept_ancestor ca ON ca.ancestor_concept_id=r.root
UNION DISTINCT SELECT 'stroke',id FROM UNNEST([372924,375557,441874,376713,439847,432923,43530727,4148906]) id
UNION DISTINCT SELECT 'CVD',id FROM UNNEST([314659,134057,321052]) id;
DELETE FROM dxmap WHERE (label='AMI' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=314666)) OR (label='HF' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=315295)) OR (label='SCD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id=437894)) OR (label='CVD' AND id IN (SELECT descendant_concept_id FROM `@CDR@`.concept_ancestor WHERE ancestor_concept_id IN (4124841,40484541,312902,4288310,316494,4313767,372721,40480453,46272492,4324690,441246,380113,192763,4275428,260841,318137,320749,440417,380943,320741,4132546,318169,443752,432346)));

CREATE TEMP TABLE acute_codes AS SELECT descendant_concept_id id FROM `@CDR@.concept_ancestor` WHERE ancestor_concept_id IN (262,9201,9203) UNION DISTINCT SELECT id FROM UNNEST([262,9201,9203]) id;
CREATE TEMP TABLE lab_codes AS SELECT concept_id id, REGEXP_EXTRACT(LOWER(concept_name), r'troponin [it]|natriuretic peptide.b prohormone n-terminal|natriuretic peptide b|creatine kinase.mb') analyte FROM `@CDR@.concept` WHERE domain_id = 'Measurement' AND REGEXP_CONTAINS(LOWER(concept_name), r'troponin [it]|natriuretic peptide.b|creatine kinase.mb');
CREATE TEMP TABLE revasc_codes AS SELECT descendant_concept_id id FROM `@CDR@.concept_ancestor` WHERE ancestor_concept_id IN (4150819,4331725);
SELECT c.person_id, CONCAT('code_', m.label) kind, c.condition_start_date d, CAST(NULL AS FLOAT64) v, CAST(NULL AS FLOAT64) rh, CAST(NULL AS STRING) unit FROM `@CDR@.condition_occurrence` c JOIN people USING(person_id) JOIN dxmap m ON m.id = c.condition_concept_id WHERE m.label IN ('AMI','HF','stroke','SCD') AND c.condition_start_date BETWEEN DATE '@FROM@' AND DATE '@ADMIN_END@'
UNION ALL SELECT v.person_id, 'acute_visit', v.visit_start_date, NULL, NULL, NULL FROM `@CDR@.visit_occurrence` v JOIN people USING(person_id) JOIN acute_codes a ON a.id = v.visit_concept_id WHERE v.visit_start_date BETWEEN DATE '@FROM@' AND DATE '@ADMIN_END@'
UNION ALL SELECT DISTINCT v.person_id, 'visit_month', DATE_TRUNC(v.visit_start_date, MONTH), CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64), CAST(NULL AS STRING) FROM `@CDR@.visit_occurrence` v JOIN people USING(person_id) WHERE v.visit_start_date BETWEEN DATE '@FROM@' AND DATE '@ADMIN_END@'
UNION ALL SELECT m.person_id, l.analyte, DATE(m.measurement_datetime), m.value_as_number, m.range_high, LOWER(IFNULL(u.concept_name, '')) FROM `@CDR@.measurement` m JOIN people USING(person_id) JOIN lab_codes l ON l.id = m.measurement_concept_id LEFT JOIN `@CDR@.concept` u ON u.concept_id = m.unit_concept_id WHERE m.value_as_number IS NOT NULL AND l.analyte IS NOT NULL AND DATE(m.measurement_datetime) BETWEEN DATE '@FROM@' AND DATE '@ADMIN_END@'
UNION ALL SELECT p.person_id, 'revasc', DATE(p.procedure_datetime), NULL, NULL, NULL FROM `@CDR@.procedure_occurrence` p JOIN people USING(person_id) JOIN revasc_codes r ON r.id = p.procedure_concept_id WHERE DATE(p.procedure_datetime) BETWEEN DATE '@FROM@' AND DATE '@ADMIN_END@'
UNION ALL SELECT d.person_id, 'death', d.death_date, NULL, NULL, NULL FROM `@CDR@.death` d JOIN people USING(person_id)
""")

eligibility_df = broad_episodes_df.copy()
eligibility_df["sex_binary"] = eligibility_df.apply(sex_binary, axis=1)
eligibility_df["age_at_index"] = (
    eligibility_df.index_date.dt.normalize() - eligibility_df.date_of_birth.dt.normalize()
).dt.days / 365.25

flow_rows = []


def add_flow(label, frame):
    flow_rows.append({"stage": label, "initiations": len(frame), "persons": frame.person_id.nunique()})


add_flow("Broad treatment initiations", eligibility_df)
eligibility_df = eligibility_df[eligibility_df.age_at_index.between(18, 100) & eligibility_df.sex_binary.notna()].copy()
add_flow("Adult + binary sex available", eligibility_df)
eligibility_df = eligibility_df.merge(baseline_egfr_df, on="episode_id", how="left")
del baseline_creatinine_raw_df, valid_baseline, latest_baseline_candidates, episode_demo
gc.collect()

observation_start_df = query_persons(
    "SELECT person_id, MIN(observation_period_start_date) AS observation_start FROM `" + CDR
    + ".observation_period` WHERE person_id IN UNNEST(@pids) GROUP BY person_id",
    eligibility_df.person_id, "observation period starts")
eligibility_df = eligibility_df.merge(observation_start_df, on="person_id", how="left")
eligibility_df = eligibility_df[pd.to_datetime(eligibility_df.observation_start) <= eligibility_df.index_date].copy()
add_flow("Index date inside the observation period", eligibility_df)

cv_events_df = query_persons(EVENT_SQL, eligibility_df.person_id, "MACE4 component events")
for _c in ["dx_date", "visit_start_date", "visit_end_date"]:
    cv_events_df[_c] = pd.to_datetime(cv_events_df[_c])
cv_events_df = cv_events_df.loc[cv_events_df.linkage.ne("discordant_id_date_match")
                                & cv_events_df.label.isin(MACE4_COMPONENTS)]
cv_events_df = eligibility_df[["episode_id", "person_id", "index_date"]].merge(
    cv_events_df[["person_id", "dx_date", "visit_start_date", "visit_end_date"]], on="person_id", how="inner")
if not BUILD_OUTCOME:   # unlabelled run: event rows after the index date are dropped before any use
    cv_events_df = cv_events_df.loc[(cv_events_df.dx_date <= cv_events_df.index_date)
                                    | (cv_events_df.visit_start_date <= cv_events_df.index_date)].copy()
prior_event_ids = set(cv_events_df.loc[cv_events_df.dx_date <= cv_events_df.index_date, "episode_id"])
spanning_ids = set(cv_events_df.loc[(cv_events_df.visit_start_date <= cv_events_df.index_date)
                                    & (cv_events_df.visit_end_date >= cv_events_df.index_date), "episode_id"])
final_episodes_df = eligibility_df[~eligibility_df.episode_id.isin(prior_event_ids)].copy()
add_flow("No qualifying MACE4 event on or before the index date", final_episodes_df)
final_episodes_df = final_episodes_df[~final_episodes_df.episode_id.isin(spanning_ids)].copy()
add_flow("No MACE4-linked acute encounter spanning the index date", final_episodes_df)
cohort_flow_df = pd.DataFrame(flow_rows)
display(cohort_flow_df)
assert final_episodes_df.episode_id.is_unique
assert final_episodes_df.groupby("treatment_group").size().min() >= 100
assert (final_episodes_df.censor_date > final_episodes_df.index_date).all()

if BUILD_OUTCOME:
    _post = cv_events_df.loc[cv_events_df.episode_id.isin(final_episodes_df.episode_id)
                             & (cv_events_df.dx_date > cv_events_df.index_date)]
    primary_outcome_df = final_episodes_df.copy()
    primary_outcome_df["event_date"] = primary_outcome_df.episode_id.map(_post.groupby("episode_id").dx_date.min())
    primary_outcome_df["event"] = (primary_outcome_df.event_date.notna()
                                   & (primary_outcome_df.event_date <= primary_outcome_df.censor_date)).astype(int)
    _end = primary_outcome_df.event_date.where(primary_outcome_df.event.eq(1), primary_outcome_df.censor_date)
    primary_outcome_df["time_days"] = (_end - primary_outcome_df.index_date).dt.days.astype(float)
    assert primary_outcome_df.time_days.between(1, MAX_FOLLOWUP_DAYS).all()
    display(primary_outcome_df.groupby("treatment_group").agg(rows=("episode_id", "size"), events=("event", "sum")))
del cv_events_df

cvd_history_df = query_df(CVD_HISTORY_SQL, "cardiovascular history")
assert cvd_history_df.episode_id.is_unique
cvd_history_df = cvd_history_df.loc[cvd_history_df.episode_id.isin(final_episodes_df.episode_id)].reset_index(drop=True)

followup_cvd_df = query_persons(POST_INDEX_SQL, final_episodes_df.person_id, "post-index cardiovascular records")
followup_cvd_df["d"] = pd.to_datetime(followup_cvd_df.d)
followup_cvd_df.to_parquet(RUN_DIR / "followup_cvd.parquet", index=False)
gc.collect()


# ---- Nearest pre-index measurement covariates ------------------------------------------------------------------------
BASELINE_MEASUREMENT_SETS = {
    "BMI_components", "HbA1c", "SBP or BP", "DBP or BP", "UACR",
    "Fasting Glucose", "Glucose-non-challenge", "HDL", "LDL", "TotChol", "triglycerides",
}
baseline_measurement_roots = [r for r in ROOTS if r.set_name in BASELINE_MEASUREMENT_SETS]

baseline_measurement_sql = f"""
{episode_ctes()},
roots AS (
  {roots_sql(baseline_measurement_roots)}
),
expanded AS (
  SELECT DISTINCT r.set_name, r.component_name, ca.descendant_concept_id AS concept_id
  FROM roots r
  JOIN `{CDR}.concept_ancestor` ca ON ca.ancestor_concept_id = r.root_concept_id
  UNION DISTINCT
  SELECT set_name, component_name, root_concept_id FROM roots
)
SELECT
  e.episode_id, x.set_name, x.component_name,
  m.measurement_datetime, m.value_as_number, m.unit_concept_id,
  u.concept_name AS unit_name
FROM episodes e
JOIN `{CDR}.measurement` m ON m.person_id = e.person_id
JOIN expanded x ON x.concept_id = m.measurement_concept_id
LEFT JOIN `{CDR}.concept` u ON u.concept_id = m.unit_concept_id
WHERE m.value_as_number IS NOT NULL
  AND DATE(m.measurement_datetime) BETWEEN DATE_SUB(e.index_date, INTERVAL 730 DAY) AND e.index_date
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY e.episode_id, x.set_name, x.component_name
  ORDER BY m.measurement_datetime DESC, m.measurement_id DESC, m.value_as_number DESC
) = 1
"""

baseline_measurement_df = query_df(baseline_measurement_sql, "nearest baseline measurements")
baseline_measurement_df = baseline_measurement_df[
    baseline_measurement_df.episode_id.isin(final_episodes_df.episode_id)
].copy()

def unit_text(row):
    return str(row.get("unit_name", "")).strip().lower()

def canonical_measurement(row):
    value = float(row.value_as_number) if pd.notna(row.value_as_number) else np.nan
    if not np.isfinite(value):
        return None, np.nan
    set_name = row.set_name
    component = row.component_name
    unit = unit_text(row)

    if set_name == "BMI_components" and component == "BMI":
        return "baseline_bmi", value if 10 <= value <= 80 else np.nan
    if set_name == "BMI_components" and component == "Height":
        if "centimeter" in unit or unit == "cm" or value > 3:
            value = value / 100
        elif "inch" in unit:
            value = value * 0.0254
        return "baseline_height_m", value if 1.2 <= value <= 2.3 else np.nan
    if set_name == "BMI_components" and component == "Weight":
        if "pound" in unit or unit == "lb":
            value = value * 0.45359237
        return "baseline_weight_kg", value if 30 <= value <= 350 else np.nan
    if set_name == "HbA1c":
        if "mmol/mol" in unit or value > 25:
            value = 0.09148 * value + 2.152
        return "baseline_hba1c_pct", value if 3 <= value <= 25 else np.nan
    if set_name == "SBP or BP":
        return "baseline_sbp", value if 60 <= value <= 260 else np.nan
    if set_name == "DBP or BP":
        return "baseline_dbp", value if 30 <= value <= 160 else np.nan
    if set_name == "UACR" and component == "Direct_UACR":
        # Correction (2026-10-16) of the September 2026 code, which divided by 8.84 only for unit names containing
        # "mg/g". Every Direct_UACR concept is an albumin/creatinine mass ratio (LOINC 14959-1 and 9318-7, [Mass
        # Ratio]); in All of Us its results are mg/g-equivalent whatever unit is recorded (mg/g, ug/mg, unmapped or
        # missing units, and "mg/mmol{creat}", which has the same distribution). Concentrations (per liter, per
        # deciliter) and the scale-ambiguous dimensionless "ratio" are not used.
        if "per liter" in unit or "per deciliter" in unit or unit == "ratio":
            return "baseline_uacr_mg_mmol", np.nan
        value = value / 8.84
        return "baseline_uacr_mg_mmol", value if 0 <= value <= 5000 else np.nan
    if set_name in {"Fasting Glucose", "Glucose-non-challenge"}:
        if "mg/dl" in unit or value > 35:
            value = value * 0.0555
        key = "baseline_fasting_glucose_mmol_l" if set_name == "Fasting Glucose" else "baseline_glucose_mmol_l"
        return key, value if 1 <= value <= 60 else np.nan
    if set_name in {"HDL", "LDL", "TotChol"}:
        if "mg/dl" in unit or value > 20:
            value = value * 0.02586
        key = {"HDL": "baseline_hdl_mmol_l", "LDL": "baseline_ldl_mmol_l", "TotChol": "baseline_total_chol_mmol_l"}[set_name]
        return key, value if 0.1 <= value <= 30 else np.nan
    if set_name == "triglycerides":
        if "mg/dl" in unit or value > 20:
            value = value * 0.01129
        return "baseline_triglycerides_mmol_l", value if 0.1 <= value <= 50 else np.nan
    return None, np.nan

canonical = baseline_measurement_df.apply(canonical_measurement, axis=1, result_type="expand")
canonical.columns = ["feature", "feature_value"]
baseline_measurement_df = pd.concat([baseline_measurement_df, canonical], axis=1)
valid_covariate_measurements = baseline_measurement_df.dropna(subset=["feature", "feature_value"])
lab_wide_df = valid_covariate_measurements.pivot_table(
    index="episode_id", columns="feature", values="feature_value", aggfunc="first"
).reset_index()

if {"baseline_height_m", "baseline_weight_kg"}.issubset(lab_wide_df.columns):
    derived_bmi = lab_wide_df.baseline_weight_kg / lab_wide_df.baseline_height_m.pow(2)
    if "baseline_bmi" not in lab_wide_df:
        lab_wide_df["baseline_bmi"] = derived_bmi
    else:
        lab_wide_df["baseline_bmi"] = lab_wide_df.baseline_bmi.fillna(derived_bmi)

lab_missing_df = (
    final_episodes_df[["episode_id"]].merge(lab_wide_df, on="episode_id", how="left")
    .drop(columns="episode_id").isna().mean().sort_values(ascending=False).rename("missing_fraction").reset_index()
)
display(lab_missing_df)
assert lab_wide_df.episode_id.is_unique
print("P5A QA PASSED — baseline lab covariates are canonicalized and one row per episode.")

del baseline_measurement_df, valid_covariate_measurements, canonical
_ = gc.collect()


# ---- Medications, kidney conditions/procedures, socioeconomic and pre-index survey summaries -------------------------
DRUG_SET_NAMES = {"Drug_TD", "covariate_drugs"}
drug_roots = [r for r in ROOTS if r.set_name in DRUG_SET_NAMES]
drug_feature_sql = f"""
{episode_ctes()},
roots AS ({roots_sql(drug_roots)}),
expanded AS (
  SELECT DISTINCT r.component_name, ca.descendant_concept_id AS concept_id
  FROM roots r JOIN `{CDR}.concept_ancestor` ca ON ca.ancestor_concept_id = r.root_concept_id
  UNION DISTINCT SELECT component_name, root_concept_id FROM roots
)
SELECT
  e.episode_id, x.component_name,
  MAX(IF(
    DATE(d.drug_exposure_start_datetime) < e.index_date
    AND COALESCE(DATE(d.drug_exposure_end_datetime), DATE_ADD(DATE(d.drug_exposure_start_datetime), INTERVAL CAST(COALESCE(d.days_supply, 0) AS INT64) DAY), DATE(d.drug_exposure_start_datetime)) >= e.index_date,
    1, 0
  )) AS active_at_index,
  MAX(IF(
    DATE(d.drug_exposure_start_datetime)
      BETWEEN DATE_SUB(e.index_date, INTERVAL 183 DAY) AND DATE_SUB(e.index_date, INTERVAL 1 DAY),
    1, 0
  )) AS recent_183d,
  COUNT(DISTINCT IF(
    DATE(d.drug_exposure_start_datetime)
      BETWEEN DATE_SUB(e.index_date, INTERVAL 730 DAY) AND DATE_SUB(e.index_date, INTERVAL 1 DAY),
    CAST(d.drug_exposure_id AS STRING), NULL
  )) AS count_2y
FROM episodes e
JOIN `{CDR}.drug_exposure` d ON d.person_id = e.person_id
JOIN expanded x ON x.concept_id = d.drug_concept_id
WHERE DATE(d.drug_exposure_start_datetime) < e.index_date
GROUP BY e.episode_id, x.component_name
"""

# Exact historical medication patterns recovered from Aubrey's
# T2D_kidney_PPCI_data_preprocess.ipynb. These were prespecified in the old
# Beamer but are not represented as three separate roots in the frozen 20 sets.
historical_med_feature_sql = f"""
{episode_ctes()},
historical_med_patterns AS (
  SELECT 'metformin' AS component_name, r'metformin' AS name_pattern UNION ALL
  SELECT 'insulin', r'insulin' UNION ALL
  SELECT 'statin', r'atorvastatin|rosuvastatin|simvastatin|pravastatin|lovastatin|fluvastatin|pitavastatin'
),
historical_med_concepts AS (
  SELECT DISTINCT c.concept_id, p.component_name
  FROM `{CDR}.concept` c
  CROSS JOIN historical_med_patterns p
  WHERE domain_id = 'Drug'
    AND invalid_reason IS NULL
    AND REGEXP_CONTAINS(LOWER(c.concept_name), p.name_pattern)
)
SELECT
  e.episode_id, h.component_name,
  MAX(IF(
    DATE(d.drug_exposure_start_datetime) < e.index_date
    AND COALESCE(
      DATE(d.drug_exposure_end_datetime),
      DATE_ADD(
        DATE(d.drug_exposure_start_datetime),
        INTERVAL CAST(COALESCE(d.days_supply, 0) AS INT64) DAY
      ),
      DATE(d.drug_exposure_start_datetime)
    ) >= e.index_date,
    1, 0
  )) AS active_at_index,
  MAX(IF(
    DATE(d.drug_exposure_start_datetime)
      BETWEEN DATE_SUB(e.index_date, INTERVAL 183 DAY) AND DATE_SUB(e.index_date, INTERVAL 1 DAY),
    1, 0
  )) AS recent_183d,
  COUNT(DISTINCT IF(
    DATE(d.drug_exposure_start_datetime)
      BETWEEN DATE_SUB(e.index_date, INTERVAL 730 DAY) AND DATE_SUB(e.index_date, INTERVAL 1 DAY),
    CAST(d.drug_exposure_id AS STRING), NULL
  )) AS count_2y
FROM episodes e
JOIN `{CDR}.drug_exposure` d ON d.person_id = e.person_id
JOIN historical_med_concepts h ON h.concept_id = d.drug_concept_id
WHERE DATE(d.drug_exposure_start_datetime) < e.index_date
GROUP BY e.episode_id, h.component_name
"""

condition_roots = [r for r in ROOTS if r.set_name in {"DKA", "covariate_conditions"}]
condition_feature_sql = f"""
{episode_ctes()},
roots AS ({roots_sql(condition_roots)}),
expanded AS (
  SELECT DISTINCT r.component_name, ca.descendant_concept_id AS concept_id
  FROM roots r JOIN `{CDR}.concept_ancestor` ca ON ca.ancestor_concept_id = r.root_concept_id
  UNION DISTINCT SELECT component_name, root_concept_id FROM roots
)
SELECT
  e.episode_id, x.component_name,
  1 AS ever_preindex,
  MAX(IF(DATE(c.condition_start_datetime) BETWEEN DATE_SUB(e.index_date, INTERVAL 365 DAY) AND e.index_date, 1, 0)) AS recent_365d,
  COUNT(DISTINCT IF(DATE(c.condition_start_datetime) BETWEEN DATE_SUB(e.index_date, INTERVAL 1825 DAY) AND e.index_date, CAST(c.condition_occurrence_id AS STRING), NULL)) AS count_5y
FROM episodes e
JOIN `{CDR}.condition_occurrence` c ON c.person_id = e.person_id
JOIN expanded x ON x.concept_id = c.condition_concept_id
WHERE DATE(c.condition_start_datetime) <= e.index_date
GROUP BY e.episode_id, x.component_name
"""

procedure_roots = [r for r in ROOTS if r.set_name == "covariate_procedures"]
procedure_feature_sql = f"""
{episode_ctes()},
roots AS ({roots_sql(procedure_roots)}),
expanded AS (
  SELECT DISTINCT r.component_name, ca.descendant_concept_id AS concept_id
  FROM roots r JOIN `{CDR}.concept_ancestor` ca ON ca.ancestor_concept_id = r.root_concept_id
  UNION DISTINCT SELECT component_name, root_concept_id FROM roots
)
SELECT e.episode_id, x.component_name, 1 AS ever_preindex,
       COUNT(DISTINCT CAST(p.procedure_occurrence_id AS STRING)) AS count_ever
FROM episodes e
JOIN `{CDR}.procedure_occurrence` p ON p.person_id = e.person_id
JOIN expanded x ON x.concept_id = p.procedure_concept_id
WHERE DATE(p.procedure_datetime) <= e.index_date
GROUP BY e.episode_id, x.component_name
"""

ses_feature_sql = f"""
{episode_ctes()}
SELECT
  e.episode_id,
  z.assisted_income AS fraction_assisted_income,
  z.high_school_education AS fraction_high_school_edu,
  z.median_income,
  z.no_health_insurance AS fraction_no_health_ins,
  z.poverty AS fraction_poverty,
  z.deprivation_index
FROM episodes e
JOIN `{INDEX_DATASET}.T_ENT_zipcodeSocioeconomic` z ON z.person_id = e.person_id
WHERE DATE(z.observation_datetime_utc) <= e.index_date
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY e.episode_id
  ORDER BY z.observation_datetime_utc DESC,
           z.deprivation_index DESC, z.median_income DESC,
           z.assisted_income DESC, z.high_school_education DESC,
           z.no_health_insurance DESC, z.poverty DESC
) = 1
"""

survey_feature_sql = f"""
{episode_ctes()}
SELECT
  e.episode_id,
  COUNT(*) AS preindex_survey_rows,
  COUNT(DISTINCT DATE(s.survey_datetime)) AS preindex_survey_dates,
  MAX(IF(REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_question,'')), r'(smok|tobacco|cigarette)')
         AND REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_answer,'')), r'(current|every day|some days)'), 1, 0)) AS current_smoker,
  MAX(IF(REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_question,'')), r'(smok|tobacco|cigarette)')
         AND REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_answer,'')), r'(former|used to|quit)'), 1, 0)) AS former_smoker,
  MAX(IF(REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_question,'')), r'(smok|tobacco|cigarette)')
         AND REGEXP_CONTAINS(LOWER(COALESCE(s.T_DISP_answer,'')), r'(never)'), 1, 0)) AS never_smoker,
  MAX(IF(LOWER(COALESCE(s.T_DISP_survey,'')) = 'healthcare access & utilization'
         AND LOWER(COALESCE(s.T_DISP_answer,'')) = 'yes', 1, 0)) AS healthcare_delay_yes
FROM episodes e
JOIN `{INDEX_DATASET}.T_ENT_surveyOccurrence` s ON s.person_id = e.person_id
WHERE DATE(s.survey_datetime) <= e.index_date
  AND LOWER(s.T_DISP_survey) IN ('the basics','lifestyle','healthcare access & utilization','social determinants of health')
GROUP BY e.episode_id
"""

drug_feature_long_df = query_df(drug_feature_sql, "baseline medication features")
historical_med_long_df = query_df(
    historical_med_feature_sql, "historical metformin/insulin/statin features"
)
condition_feature_long_df = query_df(condition_feature_sql, "baseline condition features")
procedure_feature_long_df = query_df(procedure_feature_sql, "baseline procedure features")
ses_feature_df = query_df(ses_feature_sql, "baseline SES features")
survey_feature_df = query_df(survey_feature_sql, "baseline survey features")

def pivot_component_features(frame, prefix, value_columns):
    if frame.empty:
        return pd.DataFrame({"episode_id": final_episodes_df.episode_id})
    pieces = []
    for value_col in value_columns:
        wide = frame.pivot_table(index="episode_id", columns="component_name", values=value_col, aggfunc="max")
        wide.columns = [f"{prefix}__{str(c)}__{value_col}" for c in wide.columns]
        pieces.append(wide)
    return pd.concat(pieces, axis=1).reset_index()

drug_wide_df = pivot_component_features(drug_feature_long_df, "drug", ["active_at_index", "recent_183d", "count_2y"])
historical_med_wide_df = pivot_component_features(
    historical_med_long_df,
    "historical_med",
    ["active_at_index", "recent_183d", "count_2y"],
)
condition_wide_df = pivot_component_features(condition_feature_long_df, "condition", ["ever_preindex", "recent_365d", "count_5y"])
procedure_wide_df = pivot_component_features(procedure_feature_long_df, "procedure", ["ever_preindex", "count_ever"])

for frame in [drug_wide_df, historical_med_wide_df, condition_wide_df, procedure_wide_df, ses_feature_df, survey_feature_df]:
    assert frame.episode_id.is_unique
print("P5B QA PASSED — non-lab baseline domains are one row per episode.")

del drug_feature_long_df, historical_med_long_df, condition_feature_long_df, procedure_feature_long_df
_ = gc.collect()


# ---- Propensity-score design matrix (X assembly), executed per comparison by build_cohort.py -------------------------
X_ASSEMBLY_SOURCE = r'''
# P5C — assemble covariates, impute, encode, and freeze PS/Cox matrices
analysis_df = primary_outcome_df.copy()
for frame in [lab_wide_df, drug_wide_df, historical_med_wide_df, condition_wide_df, procedure_wide_df, ses_feature_df, survey_feature_df]:
    analysis_df = analysis_df.merge(frame, on="episode_id", how="left")

# Freeze a canonical order before imputation and matrix construction.
analysis_df = analysis_df.sort_values(["episode_id"], kind="mergesort").reset_index(drop=True)

# Absence of a pre-index coded drug/condition/procedure record is a structural zero,
# not an unknown continuous value.  Likewise, no pre-index survey rows/dates means 0.
# SES and lab non-observation remain genuine missingness and are imputed below.
structural_zero_cols = [
    c for c in analysis_df.columns
    if c.startswith(("drug__", "historical_med__", "condition__", "procedure__"))
    or c in {"preindex_survey_rows", "preindex_survey_dates"}
]
analysis_df[structural_zero_cols] = analysis_df[structural_zero_cols].fillna(0)

analysis_df["index_year"] = analysis_df.index_date.dt.year
analysis_df["index_month_sin"] = np.sin(2 * np.pi * analysis_df.index_date.dt.month / 12)
analysis_df["index_month_cos"] = np.cos(2 * np.pi * analysis_df.index_date.dt.month / 12)
analysis_df["egfr_lt60"] = (analysis_df.baseline_egfr < 60).astype(float).where(analysis_df.baseline_egfr.notna())
analysis_df["egfr_stage"] = pd.cut(
    analysis_df.baseline_egfr,
    bins=[-np.inf, 30, 45, 60, 90, np.inf],
    labels=["G4_5", "G3b", "G3a", "G2", "G1"],
)
def series_or_zero(frame, column):
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(float)
    return pd.Series(0.0, index=frame.index)

analysis_df["smoking_status"] = np.select(
    [series_or_zero(analysis_df, "current_smoker").eq(1),
     series_or_zero(analysis_df, "former_smoker").eq(1),
     series_or_zero(analysis_df, "never_smoker").eq(1)],
    ["Current", "Former", "Never"], default="Unknown"
)

if "baseline_uacr_mg_mmol" in analysis_df:
    analysis_df["log1p_baseline_uacr"] = np.log1p(analysis_df.baseline_uacr_mg_mmol.clip(lower=0))
if "baseline_triglycerides_mmol_l" in analysis_df:
    analysis_df["log1p_baseline_triglycerides"] = np.log1p(analysis_df.baseline_triglycerides_mmol_l.clip(lower=0))
for col in [c for c in analysis_df.columns if c.endswith("count_2y") or c.endswith("count_5y") or c in {"preindex_survey_rows", "preindex_survey_dates"}]:
    analysis_df[f"log1p__{col}"] = np.log1p(pd.to_numeric(analysis_df[col], errors="coerce").clip(lower=0))

forbidden_tokens = (
    "event", "time_days", "followup", "censor", "switch", "confirmed_", "first_", "hard_",
    "glp1", "dpp4", "sulfonylurea", "oral_combinations",
)
always_exclude = {
    "person_id", "episode_id", "A", "index_date", "date_of_birth",
    "gender_concept_id", "race_concept_id", "ethnicity_concept_id", "sex_at_birth_concept_id",
    "baseline_creatinine_datetime", "lab_event_date", "event_date",
    "treatment_group", "gender", "sex_at_birth", "race", "ethnicity",
    "self_reported_category", "egfr_stage", "smoking_status",
}

numeric_candidates = []
dropped_high_missingness = []
HIGH_MISSINGNESS_THRESHOLD = 0.95
for col in analysis_df.columns:
    if col in always_exclude:
        continue
    if any(token in col.lower() for token in forbidden_tokens):
        continue
    if pd.api.types.is_numeric_dtype(analysis_df[col]):
        missing_fraction = pd.to_numeric(analysis_df[col], errors="coerce").isna().mean()
        if missing_fraction > HIGH_MISSINGNESS_THRESHOLD:
            dropped_high_missingness.append({
                "variable": col,
                "missing_fraction": float(missing_fraction),
                "reason": f">{HIGH_MISSINGNESS_THRESHOLD:.0%} missing",
            })
            continue
        numeric_candidates.append(col)

categorical_candidates = ["sex_binary", "race", "ethnicity", "egfr_stage", "smoking_status"]
categorical_candidates = [c for c in categorical_candidates if c in analysis_df]

numeric_raw = analysis_df[numeric_candidates].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
numeric_processed = pd.DataFrame(index=analysis_df.index)
imputation_rows = []
for col in numeric_raw.columns:
    missing = numeric_raw[col].isna()
    median = float(numeric_raw[col].median()) if numeric_raw[col].notna().any() else 0.0
    numeric_processed[col] = numeric_raw[col].fillna(median)
    if missing.any():
        numeric_processed[f"{col}__missing"] = missing.astype(float)
    imputation_rows.append({"variable": col, "missing_fraction": missing.mean(), "median": median})

categorical_processed = pd.get_dummies(
    analysis_df[categorical_candidates].astype("string").fillna("Unknown"),
    prefix=categorical_candidates,
    dummy_na=False,
    dtype=float,
)
X_unscaled_df = pd.concat([numeric_processed, categorical_processed], axis=1)
nonconstant = X_unscaled_df.nunique(dropna=False) > 1
X_unscaled_df = X_unscaled_df.loc[:, nonconstant]

target_history_cols = [c for c in X_unscaled_df.columns if any(t in c.lower() for t in ["glp1", "dpp4", "sulfonylurea", "oral_combinations"])]
assert target_history_cols == [], f"Target-treatment history leaked into X: {target_history_cols}"

scaler = StandardScaler()
X_ps = scaler.fit_transform(X_unscaled_df).astype(np.float32, copy=False)
feature_names = X_unscaled_df.columns.tolist()

# The historical analysis used a broad PS matrix and a smaller clinically selected
# Cox matrix.  Recreate that distinction without allocating another full-size frame.
def is_core_cox_feature(name):
    base = name.removesuffix("__missing")
    exact = {
        "age_at_index", "baseline_egfr", "index_year", "index_month_sin", "index_month_cos",
        "egfr_lt60", "baseline_uacr_mg_mmol", "log1p_baseline_uacr",
        "baseline_bmi", "baseline_bmi_kg_m2", "baseline_hba1c_pct",
        "baseline_sbp", "baseline_sbp_mmhg", "baseline_dbp", "baseline_dbp_mmhg",
        "baseline_glucose_mmol_l", "baseline_glucose_nonchallenge_mmol_l",
        "baseline_hdl_mmol_l", "baseline_ldl_mmol_l",
        "baseline_total_chol_mmol_l", "baseline_total_cholesterol_mmol_l",
        "baseline_triglycerides_mmol_l",
        "log1p_baseline_triglycerides", "fraction_assisted_income", "fraction_high_school_edu",
        "median_income", "fraction_no_health_ins", "fraction_poverty", "deprivation_index",
        "healthcare_delay_yes", "log1p__preindex_survey_rows", "log1p__preindex_survey_dates",
    }
    if base in exact:
        return True
    if base.startswith(("sex_binary_", "race_", "ethnicity_", "egfr_stage_", "smoking_status_")):
        return True
    if base.startswith("drug__") and base.endswith(("active_at_index", "recent_183d")):
        return True
    if base.startswith("historical_med__") and base.endswith(("active_at_index", "recent_183d")):
        return True
    if base.startswith("condition__") and base.endswith(("ever_preindex", "recent_365d")):
        return True
    if base.startswith("procedure__") and base.endswith("ever_preindex"):
        return True
    return False

core_feature_indices = [i for i, name in enumerate(feature_names) if is_core_cox_feature(name)]
core_feature_names = [feature_names[i] for i in core_feature_indices]
X_core = X_ps[:, core_feature_indices].copy()

imputation_df = pd.DataFrame(imputation_rows).sort_values("missing_fraction", ascending=False)
display(imputation_df.head(30))
if dropped_high_missingness:
    display(pd.DataFrame(dropped_high_missingness).sort_values("missing_fraction", ascending=False))
print("Analysis rows:", len(analysis_df), "PS features:", X_ps.shape[1], "core Cox features:", X_core.shape[1])

assert analysis_df.episode_id.is_unique
assert X_ps.shape[0] == len(analysis_df)
assert X_ps.shape[1] >= 10
assert 10 <= X_core.shape[1] < X_ps.shape[1]
assert np.isfinite(X_ps).all()
assert np.isfinite(X_core).all()
assert set(analysis_df.A.unique()) == {0, 1}
print("P5 QA PASSED — structural zeros, prespecified imputation, finite PS/core matrices, and no target-history leakage.")
'''


# ---- Propensity-score fit, overlap weights and balance, executed per comparison by build_cohort.py -------------------
PS_FIT_SOURCE = r'''
# P6 — fit ridge logistic PS, freeze overlap weights, and verify balance
# Re-seed at the stochastic boundary and impose a canonical episode order.
# This makes CV folds invariant to nondeterministic BigQuery result-row order.
import random
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
stable_order = np.argsort(analysis_df.episode_id.astype(str).to_numpy(), kind="mergesort")
analysis_df = analysis_df.iloc[stable_order].reset_index(drop=True)
X_ps = X_ps[stable_order]
X_core = X_core[stable_order]
A = analysis_df.A.to_numpy(dtype=int)
ps_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
ps_model = LogisticRegressionCV(
    Cs=np.logspace(-3, 3, 9),
    cv=ps_cv,
    penalty="l2",
    solver="lbfgs",
    scoring="neg_log_loss",
    max_iter=5000,
    n_jobs=1,  # memory-first: avoid parallel CV copies of the design matrix
    random_state=RANDOM_STATE,
    refit=True,
)
ps_model.fit(X_ps, A)
ps_raw = ps_model.predict_proba(X_ps)[:, 1]
ps = np.clip(ps_raw, *PS_CLIP)
overlap_weight = np.where(A == 1, 1 - ps, ps)

analysis_df["propensity_score"] = ps
analysis_df["overlap_weight"] = overlap_weight

def effective_sample_size(w):
    w = np.asarray(w, dtype=float)
    return w.sum() ** 2 / np.square(w).sum()

def smd_table(X, names, A, weights):
    rows = []
    for j, name in enumerate(names):
        x = X[:, j]
        summaries = {}
        for arm in (0, 1):
            mask = A == arm
            w = weights[mask]
            xv = x[mask]
            mean = np.average(xv, weights=w)
            var = np.average((xv - mean) ** 2, weights=w)
            summaries[arm] = (mean, var)
        denom = math.sqrt(max((summaries[0][1] + summaries[1][1]) / 2, 1e-12))
        rows.append({"feature": name, "smd": (summaries[1][0] - summaries[0][0]) / denom})
    return pd.DataFrame(rows)

raw_smd_df = smd_table(X_ps, feature_names, A, np.ones(len(A)))
ow_smd_df = smd_table(X_ps, feature_names, A, overlap_weight)
balance_summary_df = pd.DataFrame({
    "metric": ["median_abs_smd", "mean_abs_smd", "max_abs_smd", "n_abs_smd_gt_0.10"],
    "raw": [raw_smd_df.smd.abs().median(), raw_smd_df.smd.abs().mean(), raw_smd_df.smd.abs().max(), (raw_smd_df.smd.abs() > .10).sum()],
    "overlap_weighted": [ow_smd_df.smd.abs().median(), ow_smd_df.smd.abs().mean(), ow_smd_df.smd.abs().max(), (ow_smd_df.smd.abs() > .10).sum()],
})

ps_diagnostics_df = pd.DataFrame({
    "metric": ["selected_C", "AUC", "log_loss", "Brier", "PS_min", "PS_max", "weight_max"],
    "value": [float(ps_model.C_[0]), roc_auc_score(A, ps), log_loss(A, ps), brier_score_loss(A, ps), ps.min(), ps.max(), overlap_weight.max()],
})
ess_df = pd.DataFrame([
    {
        "treatment_group": group,
        "n": int(mask.sum()),
        "OW_ESS": effective_sample_size(overlap_weight[mask]),
        "ESS_fraction": effective_sample_size(overlap_weight[mask]) / mask.sum(),
        "PS_p01": np.quantile(ps[mask], .01),
        "PS_median": np.median(ps[mask]),
        "PS_p99": np.quantile(ps[mask], .99),
    }
    for group, mask in [("DPP4_or_SU", A == 0), ("GLP1", A == 1)]
])

display(ps_diagnostics_df)
display(ess_df)
display(balance_summary_df)
display(ow_smd_df.assign(abs_smd=ow_smd_df.smd.abs()).sort_values("abs_smd", ascending=False).head(20))

assert np.isfinite(ps).all() and np.isfinite(overlap_weight).all()
assert (overlap_weight > 0).all()
assert ess_df.ESS_fraction.min() >= 0.25
assert ow_smd_df.smd.abs().max() < 0.10, "Post-OW balance failed; stop before Cox and review PS covariates."
print("P6 QA PASSED — overlap weights are frozen; all retained covariates have |SMD|<0.10.")
'''


# ---- Estimation functions (estimation_core.py) -----------------------------------------------------------------------
from estimation_core import (
    ess,
    cluster_se,
    summary,
    encode,
    fit_ps,
    balance,
    design,
    km,
    censor_weights,
    crossfit_coordinate,
    observation_nuisance,
    continuous,
    bh,
    choose_bandwidth,
    km_arm,
    db_dtypes,
    np,
    pd,
    norm,
    GroupKFold,
    SimpleImputer,
    StandardScaler,
    LogisticRegressionCV,
    LogisticRegression,
    Ridge,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)


# ---- Cohort table with baseline features for all comparisons ---------------------------------------------------------
FRAMES = ['lab_wide_df', 'drug_wide_df', 'historical_med_wide_df',
          'condition_wide_df', 'procedure_wide_df', 'ses_feature_df', 'survey_feature_df', 'cvd_history_df']
PAIRS = list(COMPARISONS)
HORIZON_DAYS = 1095

baseline_X = (primary_outcome_df if BUILD_OUTCOME else final_episodes_df).copy()
for _f in FRAMES:
    baseline_X = baseline_X.merge(globals()[_f], on='episode_id', how='left', validate='one_to_one')
stage('baseline_X', rows=len(baseline_X), cols=baseline_X.shape[1])
baseline_X.to_parquet(RUN_DIR/'baseline_X.parquet', index=False)
