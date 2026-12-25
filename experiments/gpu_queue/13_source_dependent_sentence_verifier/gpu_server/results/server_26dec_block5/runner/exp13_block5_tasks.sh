#!/usr/bin/env bash
# Shared task list for RUN_26DEC.md block 5 (repo_M at ade7148): every table row on the new real-error sets.
# Runs in data_26dec / outputs_26dec (the folder of the 26 Dec runs, which holds the second real pairs and the selected set).
# clean_two_row is not rerun: outputs_26dec/clean_two_row_seed* were trained on 25 Dec on this data and already score both new sets.
# The old outputs_26dec/clean_cj_seed* (no weights) were moved to outputs_26dec_clean_cj_noweights before this list started.
# Usage: exp13_block5_tasks.sh <queue name> <wait-for file> <wait-for text>. Claims by mkdir; the last worker aggregates.
set -u; Q="$1"; source "$(dirname "$(readlink -f "$0")")/common.sh" "$Q"
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"; cd "$G"
D3="$G/data_26dec" O3="$G/outputs_26dec"; D10="$G/data_k10" O10="$G/outputs_k10"
CL="$ROOT/logs/exp13_block5_claims"; mkdir -p "$CL"
until grep -q "$3" "$2" 2>/dev/null; do sleep 60; done
echo "[$(date "+%F %T")] $Q: GPU free ($3), starting exp 13 block 5" | tee -a "$STEPLOG"
(while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)" >> "$ROOT/logs/$Q.gpu.txt"; done) & MON=$!
T=("k3keep clean_cj 42" "k3keep clean_cj 13" "k3keep clean_cj 7" "prep10 - -" "k10 clean_cj 42" "k10 clean_cj 13" "k10 clean_cj 7" "score baselines -" "score qwen_zero -")
for a in clean_fam_generic clean_fam_hebrew clean_fam_both clean_fam_generic_two_row clean_fam_hebrew_two_row; do for s in 42 13 7; do T+=("k3 $a $s"); done; done
for a in four_row two_row nli_start nli_start_two_row; do for s in 42 13 7; do T+=("k3 $a $s"); done; done
fixup() { local d="$1"; [ -f "$d/done" ] && return 0
  if grep -q "\"step\": 3000" "$d/log.jsonl" 2>/dev/null; then [ "${2:-}" = keep ] || rm -rf "$d/model"; touch "$d/done"; echo "[$(date "+%F %T")] NOTE fixed $d (NFS rm after step 3000)" | tee -a "$STEPLOG"; fi; }
for i in "${!T[@]}"; do
  mkdir "$CL/$i" 2>/dev/null || continue
  set -- ${T[$i]}; k=$1 a=$2 s=$3
  case "$k" in
    k3keep) step exp13b5_${a}_keep_s$s env KEEP_MODEL=1 DATA="$D3" OUT_ROOT="$O3" ./run.sh $a $s; fixup "$O3/${a}_seed$s" keep ;;
    k3)     step exp13b5_${a}_s$s env DATA="$D3" OUT_ROOT="$O3" ./run.sh $a $s; fixup "$O3/${a}_seed$s" ;;
    prep10) step exp13b5_prepare_k10 env K=10 MAXLEN=1280 DATA="$D10" OUT_ROOT="$O10" ./run.sh prepare 2>&1 | tee "$ROOT/logs/exp13b5_prepare_k10.log"
            if grep -Eq "([0-9]+) of \1 checks passed" "$ROOT/logs/exp13b5_prepare_k10.log"; then touch "$CL/prep10_ok"; else touch "$CL/prep10_fail"; echo "[$(date "+%F %T")] k10 data checks failed: no k10 runs" | tee -a "$STEPLOG"; fi ;;
    k10)    until [ -f "$CL/prep10_ok" ] || [ -f "$CL/prep10_fail" ]; do sleep 30; done
            [ -f "$CL/prep10_ok" ] && { step exp13b5_k10_${a}_s$s env K=10 MAXLEN=1280 DATA="$D10" OUT_ROOT="$O10" ./run.sh $a $s; fixup "$O10/${a}_seed$s"; } ;;
    score)  if [ "$a" = qwen_zero ]; then step exp13b5_qwen_zero env PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" DATA="$D3" OUT_ROOT="$O3" ./run.sh qwen_zero
            else step exp13b5_baselines env DATA="$D3" OUT_ROOT="$O3" ./run.sh baselines; fi ;;
  esac
  touch "$CL/done_$i"
done
echo "[$(date "+%F %T")] $Q: no unclaimed task left" | tee -a "$STEPLOG"
all=1; for i in "${!T[@]}"; do [ -f "$CL/done_$i" ] || all=0; done
if [ $all = 1 ] && mkdir "$CL/aggregate" 2>/dev/null; then
  [ -f "$CL/prep10_ok" ] && step exp13b5_aggregate_k10 env K=10 MAXLEN=1280 DATA="$D10" OUT_ROOT="$O10" RESULTS_TAG=_k10 ./run.sh aggregate
  step exp13b5_aggregate_26dec env DATA="$D3" OUT_ROOT="$O3" RESULTS_TAG=_26dec ./run.sh aggregate
fi
kill $MON; echo "[$(date "+%F %T")] QUEUE $Q DONE" | tee -a "$STEPLOG"
