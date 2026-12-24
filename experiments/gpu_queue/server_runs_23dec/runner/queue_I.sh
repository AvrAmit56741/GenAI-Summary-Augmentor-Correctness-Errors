#!/usr/bin/env bash
# GPU I (RTX 2080 Ti 11 GB, job 25852228): experiment 11 baselines (scoring only, fits in 11 GB). Moved here from queue E;
# repo_E/.../11_baselines_on_real_errors/run.sh was renamed run.sh.moved_to_queue_I so queue E skips that step.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" I
cd "$ROOT/repo_E/experiments/gpu_queue/11_baselines_on_real_errors"
step exp11_baselines        ./run_gpu_I.sh baselines
echo "[$(date '+%F %T')] QUEUE I DONE" | tee -a "$STEPLOG"
