#!/usr/bin/env bash
# GPU G (RTX 6000 Ada, keeper job 25847885): experiment 4 PWF seed 42 -> evaluate -> real errors at matched false alarms
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" G
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; cd "$G"
step exp4_PWF42_train       ./4_pairwise_margin/run.sh PWF 42
trim_work "$G/4_pairwise_margin/outputs"
step exp4_evaluate          ./4_pairwise_margin/run.sh evaluate
step exp4_PWF42_matched_fpr matched "$G/4_pairwise_margin/outputs/verifier_PWF_seed42" PWF_seed42
echo "[$(date '+%F %T')] QUEUE G DONE" | tee -a "$STEPLOG"
