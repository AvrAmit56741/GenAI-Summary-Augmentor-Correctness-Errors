#!/usr/bin/env bash
# GPU O (RTX 4090, job 25844414 then replacement 25851060): experiment 13 priority 5 (two more seeds of the real-pairs runs;
# clean_base_two_row dropped at 9179da8), retrieval variants on the real pairs (3ce6c74), then experiment 2 seed 7, then evaluation of experiment 2 seeds 13 and 7 (seed 13: queue P)
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" O
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
for s in 13 7; do for k in 0 1 2 3 4; do step exp13_real_pairs_s${s}_f$k env SEED=$s ./run.sh real_pairs $k; done; done
step exp13_retrieval ./run.sh retrieval
step exp13_aggregate_O ./run.sh aggregate
R="$ROOT/repo_H"; G="$R/experiments/gpu_queue"; cd "$G/2_ablation_generic_vs_morph"
for a in PA2 PA1 PA3; do step exp2_${a}7_train ./run.sh pairwise $a 7; trim_work "$PWD/outputs"; done
until grep -q "QUEUE P DONE" "$ROOT/logs/P.steps.log" 2>/dev/null; do sleep 120; done
step exp2_evaluate_seeds ./run.sh pairwise-evaluate
for s in 13 7; do for a in PA2 PA1 PA3; do step exp2_${a}${s}_matched_fpr matched "$PWD/outputs/verifier_${a}_seed$s" ${a}_seed$s; done; done
echo "[$(date +%F %T)] QUEUE O DONE" | tee -a "$STEPLOG"
