#!/usr/bin/env bash
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" smokeH
cd "$ROOT/repo_H/experiments/gpu_queue/2_ablation_generic_vs_morph"
step smoke_PA2 env PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_MAXLEN=1024 OUT_ROOT="$ROOT/smoke_out/e2" ./run.sh pairwise PA2 42
ls "$ROOT/smoke_out/e2"; cat "$ROOT/smoke_out/e2/verifier_PA2_seed42/all_results.json"
echo SMOKE_H_DONE
