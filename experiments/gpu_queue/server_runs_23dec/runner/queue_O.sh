#!/usr/bin/env bash
# GPU O (RTX 4090, replacement job 25851060): experiment 13 priority 5, two more seeds of the real-pairs runs, (clean_base_two_row dropped at 9179da8)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" O
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 13 7; do for k in 0 1 2 3 4; do step exp13_real_pairs_s${s}_f$k env SEED=$s ./run.sh real_pairs $k; done; done
step exp13_aggregate_O ./run.sh aggregate
echo "[$(date '+%F %T')] QUEUE O DONE" | tee -a "$STEPLOG"
