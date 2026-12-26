#!/usr/bin/env bash
# Backlog after exp 3 (user, 25 Dec ~23:55): exp 4 PWF seed 7, exp 7 CI seeds 13 and 7, exp 9 INJ and RP folds 0-4 seed 7.
# Trained in the same server copies as their earlier seeds (repo_A: exp 4 and 7; repo_B: exp 9), so the evaluations
# put every seed in one table. Each worker waits for its exp 3 queue (Y1/Y2), then claims tasks with mkdir.
# When all tasks of an experiment are done, the worker that finished the last one runs its evaluation and the matched
# false-alarm scoring (rule 1 of the READMEs), once (mkdir lock).
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="$ROOT/repo_A/experiments/gpu_queue"; B9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; O7="$A/released_recipe/outputs"
CL="$ROOT/logs/backlog_claims"; mkdir -p "$CL"
until grep -q "$3" "$2" 2>/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] $Q: GPU free ($3), starting backlog tasks" | tee -a "$STEPLOG"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
T=("e4 PWF 7" "e7 CI 13" "e7 CI 7" "e9 INJ all" "e9 RP 0" "e9 RP 1" "e9 RP 2" "e9 RP 3" "e9 RP 4")
group_done() { local g=$1 i; for i in "${!T[@]}"; do case "${T[$i]}" in "$g "*) [ -f "$CL/done_$i" ] || return 1 ;; esac; done; return 0; }
for i in "${!T[@]}"; do
  mkdir "$CL/$i" 2>/dev/null || continue
  set -- ${T[$i]}; g=$1 a=$2 x=$3
  case "$g" in
    e4) cd "$A"; step exp4_PWF${x}_train ./4_pairwise_margin/run.sh PWF $x; trim_work "$A/4_pairwise_margin/outputs" ;;
    e7) cd "$A"; step exp7_CI${x}_train ./7_single_part_training/run.sh CI $x; trim_ckpt "$O7/verifier_CI_seed$x" ;;
    e9) cd "$B9"; if [ "$a" = INJ ]; then step exp9_INJ_s7 ./run.sh INJ all 7; else step exp9_RP_s7_fold$x ./run.sh RP $x 7; fi; trim_work "$B9/outputs" ;;
  esac
  touch "$CL/done_$i"
  if group_done "$g" && mkdir "$CL/eval_$g" 2>/dev/null; then
    case "$g" in
      e4) cd "$A"; step exp4_evaluate ./4_pairwise_margin/run.sh evaluate
          R="$ROOT/repo_A"; step exp4_PWF7_matched_fpr matched "$A/4_pairwise_margin/outputs/verifier_PWF_seed7" PWF_seed7 ;;
      e7) cd "$A"; step exp7_evaluate ./7_single_part_training/run.sh evaluate
          R="$ROOT/repo_A"; for s in 13 7; do step exp7_CI${s}_matched_fpr matched "$O7/verifier_CI_seed$s" CI_seed$s; done ;;
      e9) cd "$B9"; step exp9_evaluate flock "$ROOT/logs/exp9_evaluate.lock" ./run.sh evaluate ;;
    esac
  fi
done
kill $MON; echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
