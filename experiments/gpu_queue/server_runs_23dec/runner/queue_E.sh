#!/usr/bin/env bash
# GPU E (RTX 6000 Ada, job 25840253, ~6 h left): exp 9 RPI seed 13 folds 0-4 -> exp 9 INJ seed 13 -> exp 9 evaluate -> exp 11 baselines
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" E
LOCK="$ROOT/logs/exp9_evaluate.lock"
E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; cd "$E9"
for k in 0 1 2 3 4; do step exp9_RPI_s13_fold$k ./run.sh RPI $k 13; trim_work "$E9/outputs"; done
step exp9_INJ_s13           ./run.sh INJ all 13
trim_work "$E9/outputs"
step exp9_evaluate_E        flock "$LOCK" ./run.sh evaluate
cd "$ROOT/repo_E/experiments/gpu_queue/11_baselines_on_real_errors"
step exp11_baselines        ./run.sh baselines
echo "[$(date '+%F %T')] QUEUE E DONE" | tee -a "$STEPLOG"
