#!/usr/bin/env bash
# GPU QT (RTX 6000 Ada, job 25851647): experiment 13 Qwen3-8B four-row adapter training, which needs the whole 48 GB
# (the smoke test beside another run ran out of memory at 27.7 GB). Waits until queues J2 and K on this GPU are done,
# reruns the 20-step smoke test, and trains the 3 seeds only if the smoke test reached step 20.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" QT
export PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "QUEUE J2 DONE" "$ROOT/logs/J2.steps.log" 2>/dev/null && grep -q "QUEUE K DONE" "$ROOT/logs/K.steps.log" 2>/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] J2 and K done, GPU free" | tee -a "$STEPLOG"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
# qwen_zero moved here from QS2: with EVAL_ONLY, train.py leaves every weight trainable and casts the model to float32 (~33 GB), which does not fit beside another run
step exp13_qwen_zero ./run.sh qwen_zero
# speed also moved here: its batched Qwen pass ran out of memory beside another run (QS2, 18:59)
step exp13_speed ./run.sh speed
step exp13_smoke_qwen_full_gpu env OUT_ROOT="$ROOT/smoke_qwen_out2" ./run.sh smoke_qwen
if grep -q '"step": 20' "$ROOT/smoke_qwen_out2/smoke_qwen/log.jsonl" 2>/dev/null; then
  for s in 42 13 7; do step exp13_qwen_four_row_s$s ./run.sh qwen_four_row $s; done
else echo "[$(date '+%F %T')] smoke_qwen did not reach step 20: qwen_four_row not started" | tee -a "$STEPLOG"; fi
echo "[$(date '+%F %T')] QUEUE QT DONE" | tee -a "$STEPLOG"
