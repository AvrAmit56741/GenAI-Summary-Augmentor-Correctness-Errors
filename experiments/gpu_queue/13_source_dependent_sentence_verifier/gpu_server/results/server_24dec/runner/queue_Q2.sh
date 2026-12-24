#!/usr/bin/env bash
# GPU Q2 (RTX 2080 Ti 11 GB, job 25852228): experiment 13 four_row_long and evidence_only, moved from queue M2 on 24 Dec 20:40.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" Q2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_evidence_only_s42 ./run.sh evidence_only 42
step exp13_four_row_long_s42 ./run.sh four_row_long 42
echo "[$(date '+%F %T')] QUEUE Q2 DONE" | tee -a "$STEPLOG"
