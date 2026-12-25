#!/usr/bin/env bash
# GPU QS3 (L40S 48 GB, job 25900382): experiment 13 qwen_four_row x 3 seeds with gradient checkpointing (server copy exp13_qwen_gc,
# GRAD_CKPT=1), progress every 100 steps; 3 h timeout per seed so a hang cannot block the queue. Timed test: 300 steps in 4.9 min, 18.9 GB.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QS3
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GRAD_CKPT=1 PROGRESS=100
export DATA="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server/data" OUT_ROOT="$ROOT/exp13_qwen_gc/outputs_v2"
cd "$ROOT/exp13_qwen_gc/13_source_dependent_sentence_verifier/gpu_server"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/QS3.gpu.txt"; done) & MON=$!
for s in 42 13 7; do step exp13gc_qwen_four_row_s$s timeout 3h ./run.sh qwen_four_row $s; done
kill $MON; echo "[$(date '+%F %T')] QUEUE QS3 DONE" | tee -a "$STEPLOG"
