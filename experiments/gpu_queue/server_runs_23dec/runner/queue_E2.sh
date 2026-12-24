#!/usr/bin/env bash
# GPU E, second part (RTX 6000 Ada, job 25840253, ends ~15:15): waits for queue E to finish, then experiment 9 RPI seed 7 folds 0-4 -> evaluate
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" E2
until grep -q "QUEUE E DONE" "$ROOT/logs/E.steps.log"; do sleep 60; done
LOCK="$ROOT/logs/exp9_evaluate.lock"
E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; cd "$E9"
for k in 0 1 2 3 4; do step exp9_RPI_s7_fold$k ./run.sh RPI $k 7; trim_work "$E9/outputs"; done
step exp9_evaluate_E2       flock "$LOCK" ./run.sh evaluate
echo "[$(date '+%F %T')] QUEUE E2 DONE" | tee -a "$STEPLOG"
