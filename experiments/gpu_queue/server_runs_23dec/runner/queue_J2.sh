#!/usr/bin/env bash
# GPU J2 (RTX 4090, job 25844414, ends ~17:40): PWFR folds 3-4 (see queue_J.sh)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" J2
E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; cd "$E9"
export OUT_ROOT="$E9/outputs_PWFR" PAIRS=4000 EPOCHS=1 PW_EXTRA_REPEAT=8
for k in 3 4; do step PWFR_fold$k ./run.sh RPI $k 42; trim_work "$OUT_ROOT"; done
echo "[$(date '+%F %T')] QUEUE J2 DONE" | tee -a "$STEPLOG"
