#!/usr/bin/env bash
# GPU F (RTX 6000 Ada, keeper job 25847885, beside queue J): experiment 13 grammatical edited evidence (added at 0dea559).
# Waits until PWFR fold 2 (queue J) has ended, so that Qwen3-8B inference (~17 GB) has room; queue J then only waits and evaluates.
# 1) ./run.sh fluent with Qwen3-8B in envs/qwen -> data/evq_train_fluent.csv and fluent_sample_to_read.csv (40 repairs for a Hebrew reader)
# 2) four_row_fluent, 3 seeds, in the shared env. The result is to be read only after the 40 repairs have been checked.
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" F
until grep -q "END   PWFR_fold2" "$ROOT/logs/J.steps.log" 2>/dev/null; do sleep 60; done
cd "$ROOT/repo_M/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_fluent_generate env PYTHON="$ROOT/envs/qwen/bin/python" PATH="$ROOT/envs/qwen/bin:$PATH" ./run.sh fluent
for s in 42 13 7; do step exp13_four_row_fluent_s$s ./run.sh four_row_fluent $s; done
echo "[$(date '+%F %T')] QUEUE F DONE" | tee -a "$STEPLOG"
