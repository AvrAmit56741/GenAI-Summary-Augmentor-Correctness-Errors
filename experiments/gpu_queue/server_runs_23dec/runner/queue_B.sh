#!/usr/bin/env bash
# GPU B (RTX 6000 Ada, ~17 h job): experiment 9, training on real errors (INJ control, RPI folds, RP folds)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" B
R="$ROOT/repo_B"; G="$R/experiments/gpu_queue"; cd "$G/9_train_on_real_errors"
step exp9_INJ_all           ./run.sh INJ all
trim_work "$PWD/outputs"
for k in 0 1 2 3 4; do step exp9_RPI_fold$k ./run.sh RPI $k; trim_work "$PWD/outputs"; done
step exp9_evaluate_partial  env REQUIRE_ALL_FOLDS=0 ./run.sh evaluate
for k in 0 1 2 3 4; do step exp9_RP_fold$k ./run.sh RP $k; trim_work "$PWD/outputs"; done
step exp9_evaluate          ./run.sh evaluate
echo "[$(date '+%F %T')] QUEUE B DONE" | tee -a "$STEPLOG"
