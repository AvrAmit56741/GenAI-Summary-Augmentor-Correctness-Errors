#!/usr/bin/env bash
# GPU M2 (RTX 6000 Ada, job 25851059, beside queue N): experiment 13 priorities 1-3 in the order of run.sh at 9179da8
# (clean_base dropped; two_row_ce, four_row_long, evidence_only added). Baselines ran on the 2080 Ti (queue M3).
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" M2
export CLEAN="$ROOT/repo_A/experiments/gpu_queue/released_recipe/outputs/verifier_CJ_seed42"
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 42 13 7; do step exp13_four_row_s$s ./run.sh four_row $s; step exp13_two_row_s$s ./run.sh two_row $s; done
for s in 42 13 7; do step exp13_clean_cj_s$s ./run.sh clean_cj $s; done
for s in 42 13 7; do for a in two_row_matched two_row_ce no_margin no_unrelated; do step exp13_${a}_s$s ./run.sh $a $s; done; done
# 24 Dec 20:40: four_row_long and evidence_only moved to queue Q2 (RTX 2080 Ti)
# 24 Dec 18:35: the 9 family runs moved to queue Q (RTX 2080 Ti, job 25852228)
# 24 Dec 21:00: reruns at 0dea559 for the role-swap and real two-sources tests (earlier outputs in outputs_superseded_8bd21ac)
for s in 42 13 7; do step exp13_four_row_s$s ./run.sh four_row $s; step exp13_two_row_s$s ./run.sh two_row $s; step exp13_clean_cj_s$s ./run.sh clean_cj $s; done
step exp13_aggregate_M2 ./run.sh aggregate
echo "[$(date +%F %T)] QUEUE M2 DONE" | tee -a "$STEPLOG"
