#!/usr/bin/env bash
# Queue C, second part (after the k-sensitivity fix): experiment 1 for R2 x3 and R3 (R0 and R1 were complete), then
# real errors at matched false alarms for R1 to R3 (R0 done). Steps are resumable from the cached scores.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" C
R="$ROOT/repo_C"; M="$HOME/verifier_retrain_sparse/outputs"; EVS="$R/experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh"; cd "$R/experiments/gpu_queue"
for p in R2 R3; do step exp1_evaluate_$p env OUT_ROOT="$M" "$EVS" $p; done
for m in R1_seed42 R2_seed42 R2_seed13 R2_seed7 R3_seed42; do step exp1_${m}_matched_fpr matched "$M/verifier_$m" "$m"; done
echo "[$(date '+%F %T')] QUEUE C DONE" | tee -a "$STEPLOG"
