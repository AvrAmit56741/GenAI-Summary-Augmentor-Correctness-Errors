#!/usr/bin/env bash
# Shared task list for the rest of exp 10 (SRPI/SRP folds 2-4) and exp 5 (TK, TKPW seed 42), repo_M, encoder env (mfact).
# Split over the three RTX 4090s on 25 Dec ~15:00 (before: one sequential queue X2; X2 had done SINJ, SRPI/SRP folds 0-1).
# Usage: exp10_5_tasks.sh <queue name> <wait-for file> <wait-for text>. Tasks are claimed with mkdir; each finished task leaves done_<i>;
# the worker that finds every task done runs both evaluations (once, mkdir lock). exp 5 starts with its full-length rehearsal.
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTHON="$HOME/.conda/envs/mfact/bin/python" RELEASED="$HOME/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E10="$ROOT/repo_M/experiments/gpu_queue/10_sentence_level_verifier"; E5="$ROOT/repo_M/experiments/gpu_queue/5_token_level_supervision"
CL="$ROOT/logs/exp10_5_claims"; mkdir -p "$CL"
until grep -q "$3" "$2" 2>/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] $Q: GPU free ($3), starting exp 10 / exp 5 tasks" | tee -a "$STEPLOG"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
T=("5 TK" "5 TKPW" "10 SRPI 2" "10 SRP 2" "10 SRPI 3" "10 SRP 3" "10 SRPI 4" "10 SRP 4")
for i in "${!T[@]}"; do
  mkdir "$CL/$i" 2>/dev/null || continue
  set -- ${T[$i]}
  if [ "$1" = 10 ]; then cd "$E10"; step exp10_$2_fold$3 ./run.sh $2 $3; trim_work "$E10/outputs"
  else cd "$E5"
    if [ "$2" = TK ]; then
      step exp5_smoke env OUT_ROOT="$E5/outputs_smoke" PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 ./run.sh TK 42
      if [ -f "$E5/outputs_smoke/verifier_TK_seed42/all_results.json" ]; then rm -rf "$E5/outputs_smoke"/verifier_* "$E5/outputs_smoke"/work_*/model*; touch "$CL/smoke5_ok"
      else touch "$CL/smoke5_fail"; echo "[$(date '+%F %T')] exp5 rehearsal failed: no exp5 runs" | tee -a "$STEPLOG"; fi
    else until [ -f "$CL/smoke5_ok" ] || [ -f "$CL/smoke5_fail" ]; do sleep 30; done; fi
    [ -f "$CL/smoke5_ok" ] && { step exp5_$2_s42 ./run.sh $2 42; trim_work "$E5/outputs"; }
  fi
  touch "$CL/done_$i"
done
echo "[$(date '+%F %T')] $Q: no unclaimed task left" | tee -a "$STEPLOG"
all=1; for i in "${!T[@]}"; do [ -f "$CL/done_$i" ] || all=0; done
if [ $all = 1 ] && mkdir "$CL/evaluate" 2>/dev/null; then
  cd "$E10"; step exp10_evaluate ./run.sh evaluate
  [ -f "$CL/smoke5_ok" ] && { cd "$E5"; step exp5_evaluate ./run.sh evaluate; }
fi
kill $MON; echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
