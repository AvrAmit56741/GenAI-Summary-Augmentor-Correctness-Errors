#!/usr/bin/env bash
# GPU C (RTX 4090, ~15 h job): experiment 1, score the six first-design models; no training
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" C
R="$ROOT/repo_C"; G="$R/experiments/gpu_queue"; M="$HOME/verifier_retrain_sparse/outputs"; cd "$G"
step exp1_evaluate          env OUT_ROOT="$M" ./1_score_existing_models/run.sh
for m in R0_seed13 R1_seed42 R2_seed42 R2_seed13 R2_seed7 R3_seed42; do step exp1_${m}_matched_fpr matched "$M/verifier_$m" "$m"; done
echo "[$(date '+%F %T')] QUEUE C DONE" | tee -a "$STEPLOG"
