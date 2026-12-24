#!/usr/bin/env bash
# GPU Q (RTX 2080 Ti 11 GB, job 25852228): experiment 13 family runs, moved from queue M2 on 24 Dec 18:35.
# Smoke test on this GPU: 60 steps of four_row peaked at 7.6 GB with expandable_segments.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" Q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 42 13 7; do for a in fam_generic fam_hebrew fam_both; do step exp13_${a}_s$s ./run.sh $a $s; done; done
# 24 Dec 20:10: retrieval rerun at 490c4d0 (adds the oracle-evidence row); four_row_keep_seed42 is done, so only the scoring runs
step exp13_retrieval_oracle ./run.sh retrieval
echo "[$(date '+%F %T')] QUEUE Q DONE" | tee -a "$STEPLOG"
