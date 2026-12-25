#!/usr/bin/env bash
# GPU L1 (RTX 4090 <node>, job 25901191): experiment 12 (DictaLM-3.0-1.7B-Instruct verifier), server checkout exp12_gc of repo_M 90066bd
# with gradient checkpointing (LLM_GRAD_CKPT=1, 2 lines in common/llm_verifier.py). Full-length smoke test passed on this GPU at 09:12.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" L1
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LLM_GRAD_CKPT=1
E12="$ROOT/exp12_gc/experiments/gpu_queue/12_llm_verifier"; cd "$E12"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/L1.gpu.txt"; done) & MON=$!
step exp12_LINJ ./run.sh LINJ all
for f in 0 1; do step exp12_LRPI_fold$f ./run.sh LRPI $f; done
kill $MON; echo "[$(date '+%F %T')] QUEUE L1 DONE" | tee -a "$STEPLOG"
