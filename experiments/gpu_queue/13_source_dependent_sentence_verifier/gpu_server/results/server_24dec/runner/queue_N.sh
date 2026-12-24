#!/usr/bin/env bash
# GPU N (RTX 6000 Ada, replacement job 25851059): experiment 13 priority 4, real errors of other articles added to training, 5 folds
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" N
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for k in 0 1 2 3 4; do step exp13_real_pairs_f$k ./run.sh real_pairs $k; done
for k in 0 1 2 3 4; do step exp13_real_sent_f$k ./run.sh real_sent $k; step exp13_real_both_f$k ./run.sh real_both $k; done
for k in 0 1 2 3 4; do step exp13_clean_cj_real_pairs_f$k ./run.sh clean_cj_real_pairs $k; done
step exp13_aggregate_N ./run.sh aggregate
echo "[$(date '+%F %T')] QUEUE N DONE" | tee -a "$STEPLOG"
