#!/usr/bin/env bash
# GPU M3 (RTX 2080 Ti, job 25852228): experiment 13 baselines on the same evidence (scoring only, fits 11 GB)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" M3
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_baselines ./run.sh baselines
echo "[$(date '+%F %T')] QUEUE M3 DONE" | tee -a "$STEPLOG"
