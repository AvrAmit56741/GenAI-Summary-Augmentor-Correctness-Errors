#!/usr/bin/env bash
# GPU Q3 (RTX 2080 Ti 11 GB, job 25852228): experiment 13 arms added at 0dea559, after queue Q2 (four_row_long).
# Baselines again (role-swap and real two-sources tests), then the NLI-start arms (ronke21/hebnli-neodictabert, entailment = class 0).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" Q3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "QUEUE Q2 DONE" "$ROOT/logs/Q2.steps.log" 2>/dev/null; do sleep 60; done
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_baselines_0dea559 ./run.sh baselines
for s in 42 13 7; do step exp13_nli_start_s$s ./run.sh nli_start $s; step exp13_nli_start_two_row_s$s ./run.sh nli_start_two_row $s; done
for s in 42 13 7; do for a in nli_fam_generic nli_fam_hebrew nli_fam_both; do step exp13_${a}_s$s ./run.sh $a $s; done; done
echo "[$(date '+%F %T')] QUEUE Q3 DONE" | tee -a "$STEPLOG"
