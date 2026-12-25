#!/usr/bin/env bash
# Exp 3 stage 1 (B1 seed 42, full setting from hyperparameters_v2.args, + evaluation) on the first RTX 4090 that finishes its
# exp10/exp5 queue. Does not fit the 11 GB RTX 2080 (out of memory at 4096 tokens; NeoBERT has no gradient checkpointing; 25 Dec 15:09).
# Usage: exp3_after.sh <queue name> <wait-for file> <wait-for text>; the first queue to get the mkdir lock runs it, the others exit.
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTHON="$HOME/.conda/envs/mfact/bin/python" PATH="$HOME/.conda/envs/mfact/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "$3" "$2" 2>/dev/null; do sleep 60; done
mkdir "$ROOT/logs/exp3_claim" 2>/dev/null || { echo "[$(date '+%F %T')] $Q: exp 3 already taken by another GPU" | tee -a "$STEPLOG"; exit 0; }
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
G="$ROOT/repo_M/experiments/gpu_queue"; cd "$G"
step exp3_validate_data "$PYTHON" validate_data.py
if tail -n 5 "$ROOT/logs/$Q.tmux.log" | grep -q "total FAIL lines: 0"; then
  cd "$G/3_retrain_balanced_errors"; step exp3_stage1 ./run.sh stage1
else echo "[$(date '+%F %T')] exp 3: validate_data.py did not end with 'total FAIL lines: 0'; not run" | tee -a "$STEPLOG"; fi
kill $MON; echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
