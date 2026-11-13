#!/bin/bash
# Polygenic-score sensitivity coordinate for the individualized analyses (about 2 hours). Needs the three FINAL
# branches (kidney, cvd, weight: population + subgroup_and_individual) to have been run on this workbench, so that
# their work folders (~/<branch>_population_work, ~/<branch>_subgroup_and_individual_work) exist; they are only read.
# Run on the All of Us workbench from any directory:
#   bash AoU_GLP1_analysis/prs_sensitivity/run_all.sh
# Row-level files go to ~/prs_work (on the VM); aggregate tables to prs_sensitivity/results. No log files are written.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1           # no bytecode caches in the folder
cd "$(dirname "$0")"
mkdir -p results
python3 prs_compute.py                     # step 1: raw scores of every CDR v9 participant with short-read WGS
python3 prs_adjust.py                      # step 2: ancestry adjustment (16 genetic principal components)
for b in kidney cvd weight; do             # step 3: individualized analysis with the score as coordinate
  python3 prs_local.py "$b"
done
echo "done; results in $(pwd)/results"
