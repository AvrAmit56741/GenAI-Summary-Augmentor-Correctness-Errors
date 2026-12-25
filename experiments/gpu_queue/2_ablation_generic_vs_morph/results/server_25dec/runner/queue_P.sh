#!/usr/bin/env bash
# GPU P (RTX 6000 Ada, job 25851059, beside exp 13 queues M2 and N): experiment 2 pairwise ablation, seed 13 (PA2, PA1, PA3)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" P
R="$ROOT/repo_H"; G="$R/experiments/gpu_queue"; cd "$G/2_ablation_generic_vs_morph"
for a in PA2 PA1 PA3; do step exp2_${a}13_train ./run.sh pairwise $a 13; trim_work "$PWD/outputs"; done
echo "[$(date +%F %T)] QUEUE P DONE" | tee -a "$STEPLOG"
