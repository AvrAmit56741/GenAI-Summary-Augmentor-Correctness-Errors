#!/usr/bin/env bash
# GPU K2 (RTX 6000 Ada, job 25851647): experiment 4 evaluation again; in queue K it failed at 22:17 on "Disk quota exceeded".
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" K2
R="$ROOT/repo_A"; G="$R/experiments/gpu_queue"; cd "$G"
step exp4_evaluate_K2 ./4_pairwise_margin/run.sh evaluate
echo "[$(date '+%F %T')] QUEUE K2 DONE" | tee -a "$STEPLOG"
