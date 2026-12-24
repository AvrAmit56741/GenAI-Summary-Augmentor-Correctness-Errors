#!/usr/bin/env bash
# GPU M (RTX 2080 Ti, job 25852228): experiment 13, source-dependent sentence verifier, priorities 1-3 of gpu_server/README.md
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" M
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_queue ./run.sh queue
echo "[$(date '+%F %T')] QUEUE M DONE" | tee -a "$STEPLOG"
