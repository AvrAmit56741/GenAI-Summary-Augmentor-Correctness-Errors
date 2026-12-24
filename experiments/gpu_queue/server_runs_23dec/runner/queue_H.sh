#!/usr/bin/env bash
# GPU H (RTX 6000 Ada, job 25851647, ~17 h): experiment 2 pairwise ablation PA2 (Hebrew-specific), PA1 (generic), PA3 (both), seed 42 -> evaluate -> matched false alarms
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" H
R="$ROOT/repo_H"; G="$R/experiments/gpu_queue"; cd "$G/2_ablation_generic_vs_morph"
for a in PA2 PA1 PA3; do step exp2_${a}42_train ./run.sh pairwise $a 42; trim_work "$PWD/outputs"; done
step exp2_evaluate          ./run.sh pairwise-evaluate
for a in PA2 PA1 PA3; do step exp2_${a}42_matched_fpr matched "$PWD/outputs/verifier_${a}_seed42" ${a}_seed42; done
echo "[$(date '+%F %T')] QUEUE H DONE" | tee -a "$STEPLOG"
