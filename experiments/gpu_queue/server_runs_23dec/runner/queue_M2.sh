#!/usr/bin/env bash
# GPU M2 (RTX 6000 Ada, job 25851059, beside queue N): experiment 13 priorities 1-3 in the order of run.sh at 9179da8
# (clean_base dropped; two_row_ce, four_row_long, evidence_only added). Baselines ran on the 2080 Ti (queue M3).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" M2
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 42 13 7; do step exp13_four_row_s$s ./run.sh four_row $s; step exp13_two_row_s$s ./run.sh two_row $s; done
for s in 42 13 7; do step exp13_clean_cj_s$s ./run.sh clean_cj $s; done
for s in 42 13 7; do for a in two_row_matched two_row_ce no_margin no_unrelated; do step exp13_${a}_s$s ./run.sh $a $s; done; done
step exp13_four_row_long_s42 ./run.sh four_row_long 42
step exp13_evidence_only_s42 ./run.sh evidence_only 42
for s in 42 13 7; do for a in fam_generic fam_hebrew fam_both; do step exp13_${a}_s$s ./run.sh $a $s; done; done
step exp13_aggregate_M2 ./run.sh aggregate
echo "[$(date +%F %T)] QUEUE M2 DONE" | tee -a "$STEPLOG"
