#!/usr/bin/env bash
# Shared task list of the 39 exp 13 runs of RUN_26DEC.md (repo_M at 65a3723), for queues M5 and M6 (the two RTX 4090s).
# Usage: exp13_26dec_tasks.sh <queue name> <wait-for file> <wait-for text>. Each queue waits until its GPU is free (exp 12
# done), then claims tasks one at a time (mkdir lock), so the two GPUs share the list. The last queue to finish aggregates.
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"; cd "$G"
CL="$ROOT/logs/exp13_26dec_claims"; mkdir -p "$CL"
until grep -q "$3" "$2" 2>/dev/null; do sleep 60; done
echo "[$(date '+%F %T')] $Q: GPU free ($3), starting exp 13 runs of 26 Dec" | tee -a "$STEPLOG"
T=()
for s in 42 13 7; do for a in clean_cj clean_two_row clean_robust; do T+=("k6 $a $s"); done; done
for s in 42 13 7; do for a in clean_robust clean_robust_a clean_robust_b; do T+=("k3 $a $s"); done; done
for s in 42 13 7; do for a in clean_without_gender clean_without_tense clean_without_root; do T+=("k3 $a $s"); done; done
for s in 42 13 7; do for a in clean_cj clean_two_row clean_swap; do T+=("k3 $a $s"); done; done
fixup() {  # NFS "Directory not empty" after a finished run: remove the model again and mark done if step 3000 was scored
  local d="$1"; [ -f "$d/done" ] && return 0
  if grep -q '"step": 3000' "$d/log.jsonl" 2>/dev/null; then rm -rf "$d/model"; [ -d "$d/model" ] || { touch "$d/done"; echo "[$(date '+%F %T')] NOTE fixed $d (NFS rm after step 3000)" | tee -a "$STEPLOG"; }; fi; }
for i in "${!T[@]}"; do
  mkdir "$CL/$i" 2>/dev/null || continue
  set -- ${T[$i]}; k=$1 a=$2 s=$3
  if [ "$k" = k6 ]; then step exp13_k6_${a}_s$s env K=6 MAXLEN=768 DATA="$G/data_k6" OUT_ROOT="$G/outputs_k6" ./run.sh $a $s; fixup "$G/outputs_k6/${a}_seed$s"
  else step exp13_26dec_${a}_s$s env DATA="$G/data_26dec" OUT_ROOT="$G/outputs_26dec" ./run.sh $a $s; fixup "$G/outputs_26dec/${a}_seed$s"; fi
done
echo "[$(date '+%F %T')] $Q: no unclaimed task left" | tee -a "$STEPLOG"; touch "$CL/finished_$Q"
if [ -f "$CL/finished_M5" ] && [ -f "$CL/finished_M6" ] && [ -f "$CL/finished_M7" ] && mkdir "$CL/aggregate" 2>/dev/null; then
  step exp13_26dec_aggregate_k6 env K=6 MAXLEN=768 DATA="$G/data_k6" OUT_ROOT="$G/outputs_k6" RESULTS_TAG=_k6 ./run.sh aggregate
  step exp13_26dec_aggregate_k3 env DATA="$G/data_26dec" OUT_ROOT="$G/outputs_26dec" RESULTS_TAG=_26dec ./run.sh aggregate
fi
echo "[$(date '+%F %T')] QUEUE $Q DONE" | tee -a "$STEPLOG"
