#!/usr/bin/env bash
# GPU F (RTX 4090, job 25844414, ~9 h left): exp 6 CPWF seed 42 (rerun) -> evaluate -> matched -> exp 9 RP seed 13 folds 0-4 -> exp 9 evaluate
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" F
LOCK="$ROOT/logs/exp9_evaluate.lock"
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; cd "$G"
step exp6_CPWF42_train      env CLEAN_INIT="$G/released_recipe/outputs/verifier_CJ_seed42" ./6_from_scratch_pairwise_token/run.sh CPWF 42
trim_work "$G/6_from_scratch_pairwise_token/outputs"
step exp6_evaluate          ./6_from_scratch_pairwise_token/run.sh evaluate
step exp6_CPWF42_matched_fpr matched "$G/6_from_scratch_pairwise_token/outputs/verifier_CPWF_seed42" CPWF_seed42
E9="$ROOT/repo_B/experiments/gpu_queue/9_train_on_real_errors"; cd "$E9"
for k in 0 1 2 3 4; do step exp9_RP_s13_fold$k ./run.sh RP $k 13; trim_work "$E9/outputs"; done
step exp9_evaluate_F        flock "$LOCK" ./run.sh evaluate
echo "[$(date '+%F %T')] QUEUE F DONE" | tee -a "$STEPLOG"
