#!/usr/bin/env bash
# GPU M4 (RTX 2080 Ti, job 25852228): experiment 13 NLI baselines rerun at 8bd21ac (adds the one-wrong-word test); scoring only, fits 11 GB.
# The 3ce6c74 baseline outputs were moved to outputs_superseded_3ce6c74.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" M4
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_baselines ./run.sh baselines
echo "[$(date "+%F %T")] QUEUE M4 DONE" | tee -a "$STEPLOG"
