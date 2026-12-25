#!/usr/bin/env bash
# GPU J (RTX 6000 Ada, keeper job 25847885): PWFR = PWF-scale injected pairs (4000, 1 epoch) + real pairs x8, folds 0-2,
# then waits for folds 3-4 (queue J2, RTX 4090) and evaluates out-of-fold on the real errors
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" J
E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; cd "$E9"
export OUT_ROOT="$E9/outputs_PWFR" PAIRS=4000 EPOCHS=1 PW_EXTRA_REPEAT=8
for k in 0 1 2; do step PWFR_fold$k ./run.sh RPI $k 42; trim_work "$OUT_ROOT"; done
until grep -q "QUEUE J2 DONE" "$ROOT/logs/J2.steps.log" 2>/dev/null; do sleep 60; done
step PWFR_evaluate env RESULTS_DIR="$E9/results_PWFR" ./run.sh evaluate
echo "[$(date '+%F %T')] QUEUE J DONE" | tee -a "$STEPLOG"
