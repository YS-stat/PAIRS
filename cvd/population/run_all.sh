#!/bin/bash
# Cardiovascular (MACE4) population analysis, end to end (about 1 hour). Run on the All of Us workbench from any directory:
#   bash cvd/population/run_all.sh
# Python environments: python3 (BigQuery client, pandas, scikit-learn), ~/eval_env (LightGBM), ~/tab_env (TabICL, GPU).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1           # no bytecode caches in the folder
cd "$(dirname "$0")"
LOG="$HOME/cvd_population_work/logs"
mkdir -p "$LOG" results
python3 build_cohort.py labelled           > "$LOG/1_build_labelled.log" 2>&1
python3 build_cohort.py unlabelled         > "$LOG/2_build_unlabelled.log" 2>&1
python3 prepare_analysis.py                > "$LOG/3_prepare_analysis.log" 2>&1
~/eval_env/bin/python predict.py lightgbm  > "$LOG/4_predict_lightgbm.log" 2>&1
~/tab_env/bin/python predict.py tabicl     > "$LOG/4_predict_tabicl.log" 2>&1
python3 prediction_powered.py              > "$LOG/5_prediction_powered.log" 2>&1
echo "done; results in $(pwd)/results, logs in $LOG"
