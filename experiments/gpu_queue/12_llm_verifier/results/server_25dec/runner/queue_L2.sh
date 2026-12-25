#!/usr/bin/env bash
# GPU L2 (RTX 4090 <node>, job 25901192): experiment 12 LZS and LRPI folds 2-4 (same checkout as L1); then the out-of-fold evaluation once L1 is done.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" L2
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LLM_GRAD_CKPT=1
E12="$ROOT/exp12_gc/experiments/gpu_queue/12_llm_verifier"; cd "$E12"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/L2.gpu.txt"; done) & MON=$!
step exp12_LZS ./run.sh LZS all
for f in 2 3 4; do step exp12_LRPI_fold$f ./run.sh LRPI $f; done
until grep -q "QUEUE L1 DONE" "$ROOT/logs/L1.steps.log" 2>/dev/null; do sleep 60; done
step exp12_evaluate ./run.sh evaluate
kill $MON; echo "[$(date '+%F %T')] QUEUE L2 DONE" | tee -a "$STEPLOG"
