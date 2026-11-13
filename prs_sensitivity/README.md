# Polygenic-score coordinate for the individualized analyses (sensitivity analysis)

The study cohort is defined by whole-genome sequencing. This folder uses the genomes once: a polygenic score replaces the
clinical risk score as the coordinate along which individualized effects are estimated, as a sensitivity analysis of the
three FINAL branches. Population and subgroup results are not affected and are not recomputed.

| Outcome | Main coordinate (FINAL) | Polygenic score (PGS Catalog) |
|---|---|---|
| Kidney outcome | CKD-PC risk equation | GPS_CKD, PGS002237 (Khan et al., Nat Med 2022; polygenic part of the eMERGE CKD score) |
| MACE | PREVENT 10-year CVD risk | GPS_Mult, PGS003725 (Patel et al., Nat Med 2023; coronary artery disease) |
| Weight loss (>= 15%) | log baseline BMI | G23_BMI_2025_PRSCSx_META, PGS005199 (Smit et al., Nat Med 2025; eMERGE obesity score) |

None of the three scores lists All of Us among its training or GWAS cohorts.

## Steps (on the All of Us workbench)

| Step | Command | What it does |
|---|---|---|
| 1 | `python3 prs_compute.py` | raw scores for every CDR v9 participant with short-read WGS: v9 ACAF-threshold BGEN, only the score variants (byte ranges from the .bgi index), matched on position and alleles; dosage from genotype probabilities, a missing genotype gets the variant mean (about 70 min) |
| 2 | `python3 prs_adjust.py` | each score regressed on the 16 genetic principal components of the v9 ancestry file; the residual standardized |
| 3 | `python3 prs_local.py kidney`, `cvd`, `weight` | individualized analysis with the score as coordinate (below) |

Row-level files stay in `~/prs_work` on the workbench VM. `results/` holds aggregate tables only.

## Design of step 3

The design of the branch's PCA and t-SNE sensitivity coordinates (its `protocol.py`), reusing the branch code read-only:

- coordinate: the ancestry-adjusted score, standardized in the study cohort; higher = higher genetic risk;
- the coordinate must be known for cohort and external initiators (kernel localization of the controls and the
  coordinate's own transport), so the cohort initiators and the external initiators without a v9 genome are left out;
- bandwidth: the branch's design gates at the nine decile anchors (the main coordinate is the prognostic score of the
  balance gate), chosen before any local effect; the next passing value is the sensitivity bandwidth;
- local cohort-only effect at the nine deciles; each source transported with the coordinate and its quintile indicators
  in the balance set; PP with fixed (main) and honest (sensitivity) transport-weight variance;
- weight loss: the main target (at least 15% of baseline weight).

Outputs per branch: `results/<branch>_prs_coordinate.csv` (bandwidths, discrimination of the horizon event, share of
initiators with a genome), `_bandwidth.csv` (design audit), `_transport_diagnostics.csv`, `_local_effects.csv` (local
effect, cohort-only and PP, CI narrowing). Counts of 1 to 20 are never written.
