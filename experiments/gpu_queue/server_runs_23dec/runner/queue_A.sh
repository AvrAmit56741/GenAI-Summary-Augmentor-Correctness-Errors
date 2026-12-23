#!/usr/bin/env bash
# GPU A (RTX 6000 Ada, long job): experiment 8 CJ seed 42 -> experiment 6 CPWF seed 42 -> experiment 4 PWF seed 42
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" A
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; cd "$G"
step exp8_CJ42_train        ./8_released_recipe_clean_seeds/run.sh CJ 42
trim_ckpt "$G/released_recipe/outputs/verifier_CJ_seed42"
step exp8_evaluate          ./8_released_recipe_clean_seeds/run.sh evaluate
step exp8_CJ42_matched_fpr  matched "$G/released_recipe/outputs/verifier_CJ_seed42" CJ_seed42
step exp6_CPWF42_train      env CLEAN_INIT="$G/released_recipe/outputs/verifier_CJ_seed42" ./6_from_scratch_pairwise_token/run.sh CPWF 42
trim_work "$G/6_from_scratch_pairwise_token/outputs"
step exp6_evaluate          ./6_from_scratch_pairwise_token/run.sh evaluate
step exp6_CPWF42_matched_fpr matched "$G/6_from_scratch_pairwise_token/outputs/verifier_CPWF_seed42" CPWF_seed42
step exp4_PWF42_train       ./4_pairwise_margin/run.sh PWF 42
trim_work "$G/4_pairwise_margin/outputs"
step exp4_evaluate          ./4_pairwise_margin/run.sh evaluate
step exp4_PWF42_matched_fpr matched "$G/4_pairwise_margin/outputs/verifier_PWF_seed42" PWF_seed42
echo "[$(date '+%F %T')] QUEUE A DONE" | tee -a "$STEPLOG"
