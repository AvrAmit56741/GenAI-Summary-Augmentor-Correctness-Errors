#!/usr/bin/env bash
# smoke for queues E/F: exp11 baselines at tiny size (repo_smokeE), exp9 seed-13 rehearsal (repo_B code, scratch output)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" smokeE
cd "$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"
step smoke_exp9_RPI_s13 env PAIRS=8 EPOCHS=1 PW_HELD=2 PW_EXTRA_REPEAT=1 OUT_ROOT="$ROOT/smoke_out/e9" ./run.sh RPI 0 13
ls "$ROOT/smoke_out/e9"
cd "$ROOT/repo_smokeE/experiments/gpu_queue/11_baselines_on_real_errors"
step smoke_exp11_baselines env REAL_LIMIT=2 HELD_N=1 timeout 1500 ./run.sh baselines
ls -R results | head -30
echo SMOKE_E_DONE
