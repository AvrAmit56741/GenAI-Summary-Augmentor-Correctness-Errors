#!/usr/bin/env bash
# Exp 3 after stage 1 passed (25 Dec 19:36), split over the RTX 4090s, plus the exp 13 qwen_zero rerun (server patch:
# no fp32 copy when scoring only, logs/exp13_qwen_zero_eval_patch.diff). Tasks are claimed with mkdir; ./run.sh rest of
# 3_retrain_balanced_errors runs the same three trainings in one sequence, here they are split per GPU.
# The worker that finds every task done runs the exp 3 evaluation (run_evaluation.sh B) once, then nothing else.
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP="$ROOT/repo_M/experiments/verifier_retrain_sparse_errors"; G13="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
CL="$ROOT/logs/exp3_rest_claims"; mkdir -p "$CL"
echo "[$(date '+%F %T')] $Q: starting exp 3 rest / qwen_zero tasks" | tee -a "$STEPLOG"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
T=("B1 13" "qwen_zero -" "B1 7" "B2 42")
for i in "${!T[@]}"; do
  mkdir "$CL/$i" 2>/dev/null || continue
  set -- ${T[$i]}
  if [ "$1" = qwen_zero ]; then
    cd "$G13"; rm -rf "$G13/outputs_26dec/qwen_zero"
    step exp13_qwen_zero env PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" DATA="$G13/data_26dec" OUT_ROOT="$G13/outputs_26dec" ./run.sh qwen_zero
    step exp13_aggregate_26dec_with_qwen env DATA="$G13/data_26dec" OUT_ROOT="$G13/outputs_26dec" RESULTS_TAG=_26dec ./run.sh aggregate
  else
    cd "$EXP/finetune"; step exp3_${1}_s$2 ./run_v2.sh $1 $2; trim_ckpt "$EXP/finetune/outputs/verifier_${1}_seed$2"
  fi
  touch "$CL/done_$i"
done
echo "[$(date '+%F %T')] $Q: no unclaimed task left" | tee -a "$STEPLOG"
all=1; for i in "${!T[@]}"; do [ -f "$CL/done_$i" ] || all=0; done
if [ $all = 1 ] && mkdir "$CL/evaluate" 2>/dev/null; then cd "$EXP/evaluate"; step exp3_evaluate_B ./run_evaluation.sh B; fi
kill $MON; echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
