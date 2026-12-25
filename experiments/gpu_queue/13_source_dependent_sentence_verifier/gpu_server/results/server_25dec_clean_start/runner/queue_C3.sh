#!/usr/bin/env bash
# GPU C3 (RTX 6000 Ada, keeper, beside C1, job 25847885): experiment 13 clean-start controls added at 90066bd (the paper's main model is clean_cj).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" C3
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 42 13 7; do for a in clean_swap clean_swap_a clean_swap_b; do step exp13_${a}_s$s ./run.sh $a $s; done; done
echo "[$(date '+%F %T')] QUEUE C3 DONE" | tee -a "$STEPLOG"
