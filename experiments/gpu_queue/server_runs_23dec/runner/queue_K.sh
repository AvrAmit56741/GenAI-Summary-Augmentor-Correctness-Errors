#!/usr/bin/env bash
# GPU K (RTX 6000 Ada, job 25851647): waits for queue H (experiment 2), then experiment 4 PWF seed 13 -> evaluate -> matched
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" K
until grep -q "QUEUE H DONE" "$ROOT/logs/H.steps.log"; do sleep 60; done
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; cd "$G"
step exp4_PWF13_train       ./4_pairwise_margin/run.sh PWF 13
trim_work "$G/4_pairwise_margin/outputs"
step exp4_evaluate_K        ./4_pairwise_margin/run.sh evaluate
step exp4_PWF13_matched_fpr matched "$G/4_pairwise_margin/outputs/verifier_PWF_seed13" PWF_seed13
echo "[$(date '+%F %T')] QUEUE K DONE" | tee -a "$STEPLOG"
