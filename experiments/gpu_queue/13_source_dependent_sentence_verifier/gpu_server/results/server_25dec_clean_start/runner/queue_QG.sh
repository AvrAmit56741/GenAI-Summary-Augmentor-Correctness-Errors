#!/usr/bin/env bash
# GPU QG (RTX 6000 Ada, job 25881556): experiment 13 qwen_four_row with gradient checkpointing, from a separate copy of the
# code (exp13_qwen_gc/, based on repo_M at 0dea559; only train.py changed: GRAD_CKPT=1). Data from repo_M; outputs in
# exp13_qwen_gc/outputs. 20-step smoke test first; the 3 seeds only if it reaches step 20.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QG
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GRAD_CKPT=1
export DATA="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server/data" OUT_ROOT="$ROOT/exp13_qwen_gc/outputs"
cd "$ROOT/exp13_qwen_gc/13_source_dependent_sentence_verifier/gpu_server"
(while sleep 15; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$ROOT/logs/QG.mem.txt"; done) & MON=$!
step exp13gc_smoke_qwen ./run.sh smoke_qwen
if grep -q '"step": 20' "$OUT_ROOT/smoke_qwen/log.jsonl" 2>/dev/null && grep -q "gradient checkpointing on" "$OUT_ROOT/smoke_qwen/console.log"; then
  for s in 42 13 7; do step exp13gc_qwen_four_row_s$s ./run.sh qwen_four_row $s; done
else echo "[$(date '+%F %T')] smoke test did not reach step 20 with checkpointing: seeds not started" | tee -a "$STEPLOG"; fi
kill $MON; echo "peak MiB: $(sort -n "$ROOT/logs/QG.mem.txt" | tail -1)" | tee -a "$STEPLOG"
echo "[$(date '+%F %T')] QUEUE QG DONE" | tee -a "$STEPLOG"
