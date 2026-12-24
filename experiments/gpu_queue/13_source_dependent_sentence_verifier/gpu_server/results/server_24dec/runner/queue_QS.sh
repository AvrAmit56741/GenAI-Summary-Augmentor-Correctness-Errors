#!/usr/bin/env bash
# GPU QS (RTX 6000 Ada, keeper job 25847885, beside queue J): experiment 13 Qwen3-8B smoke test (20 steps) in the
# separate environment envs/qwen (transformers 4.56, peft 0.21; torch 2.6 from the shared env, which is not changed).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QS
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" OUT_ROOT="$ROOT/smoke_qwen_out"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
(while sleep 10; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$ROOT/logs/QS.mem.txt"; done) & MON=$!
step exp13_smoke_qwen ./run.sh smoke_qwen
kill $MON; echo "peak MiB on the GPU (all processes): $(sort -n "$ROOT/logs/QS.mem.txt" | tail -1)" | tee -a "$STEPLOG"
echo "[$(date '+%F %T')] QUEUE QS DONE" | tee -a "$STEPLOG"
