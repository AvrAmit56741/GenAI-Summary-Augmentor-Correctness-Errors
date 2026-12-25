#!/usr/bin/env bash
# GPU QT2 (RTX 6000 Ada, keeper job 25847885): (1) timed test of exp 13 qwen_four_row with gradient checkpointing:
# 300 steps, progress every 25 steps, GPU use every 15 s; separate output folder. Experiment 12 runs on the two RTX 4090s (queues L1, L2).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QT2
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GRAD_CKPT=1 PROGRESS=25
export DATA="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server/data" OUT_ROOT="$ROOT/exp13_qwen_gc/outputs_timed"
cd "$ROOT/exp13_qwen_gc/13_source_dependent_sentence_verifier/gpu_server"
(while sleep 15; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/QT2.gpu.txt"; done) & MON=$!
step exp13gc_qwen_timed_300 timeout 3h env STEPS=300 ./run.sh qwen_four_row 42
kill $MON; echo "[$(date '+%F %T')] QUEUE QT2 DONE" | tee -a "$STEPLOG"
