#!/usr/bin/env bash
# GPU V5 (RTX 4090 <node>, job 25901193, idle after exp 10/5 training): exp 5 evaluation, run beside the exp 10 evaluation on E6.
# Moving smoke5_ok away makes E6 skip its own exp5_evaluate (that check runs at the time, after exp10_evaluate), so it runs once.
set -u; Q=V5; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTHON="$HOME/.conda/envs/mfact/bin/python" RELEASED="$HOME/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E5="$ROOT/repo_M/experiments/gpu_queue/5_token_level_supervision"; CL="$ROOT/logs/exp10_5_claims"
mv "$CL/smoke5_ok" "$CL/smoke5_ok.evaluated_by_V5" || { echo "[$(date "+%F %T")] V5: smoke5_ok missing, not running" | tee -a "$STEPLOG"; exit 1; }
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
cd "$E5"; step exp5_evaluate ./run.sh evaluate
kill $MON; echo "[$(date "+%F %T")] QUEUE V5 DONE" | tee -a "$STEPLOG"
