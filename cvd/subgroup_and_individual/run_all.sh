#!/bin/bash
# Cardiovascular (MACE4) subgroup and risk-localized analyses, noPP and PP (about 50 minutes). Needs a completed
# cvd/population run (~/cvd_population_work). Run on the All of Us workbench from any directory:
#   bash cvd/subgroup_and_individual/run_all.sh
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1           # no bytecode caches in the folders
cd "$(dirname "$0")"
LOG="$HOME/cvd_subgroup_and_individual_work/logs"
mkdir -p "$LOG" results
python3 subgroup_levels.py              > "$LOG/1_subgroup_levels.log" 2>&1
python3 risk_localized.py               > "$LOG/2_risk_localized.log" 2>&1
python3 transports.py                   > "$LOG/3_transports.log" 2>&1
python3 prediction_powered_local.py     > "$LOG/4_prediction_powered_local.log" 2>&1
python3 decision_support.py             > "$LOG/5_decision_support.log" 2>&1
python3 benefit.py                      > "$LOG/6_benefit.log" 2>&1
echo "done; results in $(pwd)/results, logs in $LOG"
