#!/usr/bin/env bash
# GPU D (RTX 4090, job 25844414, ~18 h): experiment 8 CJ seeds 13 and 7, then experiment 7 CI 42 and CN 42.
# Trains into repo_A's released_recipe/outputs, next to CJ seed 42 of queue A, so experiments 7 and 8 share one table.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" D
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; O="$G/released_recipe/outputs"; cd "$G"
for s in 13 7; do
  step exp8_CJ${s}_train ./8_released_recipe_clean_seeds/run.sh CJ $s; trim_ckpt "$O/verifier_CJ_seed$s"
done
step exp8_evaluate_seeds    ./8_released_recipe_clean_seeds/run.sh evaluate
for s in 13 7; do step exp8_CJ${s}_matched_fpr matched "$O/verifier_CJ_seed$s" CJ_seed$s; done
step exp7_CI42_train        ./7_single_part_training/run.sh CI 42; trim_ckpt "$O/verifier_CI_seed42"
step exp7_CN42_train        ./7_single_part_training/run.sh CN 42; trim_ckpt "$O/verifier_CN_seed42"
step exp7_evaluate          ./7_single_part_training/run.sh evaluate
for m in CI_seed42 CN_seed42; do step exp7_${m}_matched_fpr matched "$O/verifier_$m" $m; done
echo "[$(date '+%F %T')] QUEUE D DONE" | tee -a "$STEPLOG"
