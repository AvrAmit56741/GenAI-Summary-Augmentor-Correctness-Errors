#!/usr/bin/env bash
# Exp 5 seeds 13/7 (both arms: TK and TKPW gave mixed seed-42 results) and exp 6 (user, 26 Dec 08:30).
# Exp 5 trains in repo_M (same copy as its seed 42). Exp 6 trains in repo_A (same copy as CPWF seed 42), so one
# evaluation table holds every seed. Order follows exp 6 README: SPW 42 first as the gate; SCE/SPWF/STKPWF and the
# seeds 13/7 of the from-scratch arms only start if SPW 42 saved a model and its Injected AUC is >= 0.95.
# Workers claim tasks with mkdir; a worker only claims a task if its Slurm job has more than MIN_LEFT_H hours left.
set -u; Q="$1"; JOB="$2"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M5="$ROOT/repo_M/experiments/gpu_queue/5_token_level_supervision"
A="$ROOT/repo_A/experiments/gpu_queue"; E6="$A/6_from_scratch_pairwise_token"
CJ42="$A/released_recipe/outputs/verifier_CJ_seed42"
CL="$ROOT/logs/exp56_claims"; mkdir -p "$CL"; MIN_LEFT_H="${MIN_LEFT_H:-4}"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
T=("e6 SPW 42" "e5 TK 13" "e5 TKPW 13" "e5 TK 7" "e5 TKPW 7" "e6 CPWF 13" "e6 CPWF 7"
   "e6 SCE 42" "e6 SPWF 42" "e6 STKPWF 42"
   "e6 SPW 13" "e6 SCE 13" "e6 SPWF 13" "e6 STKPWF 13" "e6 SPW 7" "e6 SCE 7" "e6 SPWF 7" "e6 STKPWF 7")
hours_left() { local L; L=$(squeue -h -j "$JOB" -o %L 2>/dev/null); [ -z "$L" ] && { echo 0; return; }
  local d=0; case "$L" in *-*) d=${L%%-*}; L=${L#*-} ;; esac
  IFS=: read -r a b c <<< "$L"; [ -z "$c" ] && { c=$b; b=$a; a=0; }
  echo $(( d*24 + 10#$a )); }
group_done() { local g=$1 i; for i in "${!T[@]}"; do case "${T[$i]}" in "$g "*) [ -f "$CL/done_$i" ] || [ -f "$CL/skip_$i" ] || return 1 ;; esac; done; return 0; }
gate() {  # wait for the SPW 42 decision; 0 = go
  until [ -f "$CL/gate_ok" ] || [ -f "$CL/gate_fail" ]; do sleep 120; done; [ -f "$CL/gate_ok" ]; }
echo "[$(date '+%F %T')] $Q: starting exp5/exp6 tasks (job $JOB, ${MIN_LEFT_H}h minimum left per task)" | tee -a "$STEPLOG"
for i in "${!T[@]}"; do
  [ -d "$CL/$i" ] && continue
  if [ "$(hours_left)" -lt "$MIN_LEFT_H" ]; then echo "[$(date '+%F %T')] $Q: job has less than ${MIN_LEFT_H}h left, not claiming more" | tee -a "$STEPLOG"; break; fi
  set -- ${T[$i]}; g=$1 a=$2 x=$3
  if [ "$g" = e6 ] && [ "$a" != CPWF ] && ! { [ "$a" = SPW ] && [ "$x" = 42 ]; }; then
    gate || { mkdir "$CL/$i" 2>/dev/null && touch "$CL/skip_$i" && echo "[$(date '+%F %T')] SKIP exp6_${a}${x}: SPW 42 gate failed" | tee -a "$STEPLOG"; continue; }
  fi
  mkdir "$CL/$i" 2>/dev/null || continue
  case "$g" in
    e5) cd "$M5"; step exp5_${a}_s$x ./run.sh $a $x; trim_work "$M5/outputs"
        [ -f "$M5/outputs/verifier_${a}_seed$x/all_results.json" ] || touch "$CL/fail_$i" ;;
    e6) cd "$A"
        if [ "$a" = CPWF ]; then step exp6_CPWF${x}_train env CLEAN_INIT="$CJ42" ./6_from_scratch_pairwise_token/run.sh CPWF $x
        else step exp6_${a}${x}_train ./6_from_scratch_pairwise_token/run.sh $a $x; fi
        trim_work "$E6/outputs"; [ -f "$E6/outputs/verifier_${a}_seed$x/all_results.json" ] || touch "$CL/fail_$i"
        if [ "$a" = SPW ] && [ "$x" = 42 ]; then
          if [ -f "$CL/fail_$i" ]; then touch "$CL/gate_fail"; echo "[$(date '+%F %T')] GATE exp6 SPW42: no saved model -> from-scratch arms skipped" | tee -a "$STEPLOG"
          else
            step exp6_evaluate_gate flock "$ROOT/logs/exp6_evaluate.lock" ./6_from_scratch_pairwise_token/run.sh evaluate
            auc=$(awk -F, '$1=="SPW" && $2=="42" {print $3}' "$E6/results/acceptance_results.csv")
            if [ -n "$auc" ] && awk "BEGIN{exit !($auc >= 0.95)}"; then touch "$CL/gate_ok"; else touch "$CL/gate_fail"; fi
            echo "[$(date '+%F %T')] GATE exp6 SPW42: Injected AUC=${auc:-missing} -> $( [ -f "$CL/gate_ok" ] && echo GO || echo STOP)" | tee -a "$STEPLOG"
          fi
        fi ;;
  esac
  touch "$CL/done_$i"
  if group_done "$g" && mkdir "$CL/eval_$g" 2>/dev/null; then
    case "$g" in
      e5) cd "$M5"; step exp5_evaluate ./run.sh evaluate
          R="$ROOT/repo_M"; for t in TK_seed13 TKPW_seed13 TK_seed7 TKPW_seed7; do
            [ -f "$M5/outputs/verifier_$t/all_results.json" ] && step exp5_${t}_matched_fpr matched "$M5/outputs/verifier_$t" $t; done ;;
      e6) cd "$A"; step exp6_evaluate flock "$ROOT/logs/exp6_evaluate.lock" ./6_from_scratch_pairwise_token/run.sh evaluate
          R="$ROOT/repo_A"; for d in "$E6"/outputs/verifier_*_seed*; do t=${d##*/verifier_}; [ "$t" = CPWF_seed42 ] && continue
            [ -f "$d/all_results.json" ] && step exp6_${t}_matched_fpr matched "$d" $t; done ;;
    esac
  fi
done
kill $MON; echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
