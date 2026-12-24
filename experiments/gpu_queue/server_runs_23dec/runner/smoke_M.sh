#!/usr/bin/env bash
# experiment 13 setup on the RTX 2080 Ti: build dataset 9, the four data files, then a 20-step smoke run
set -u; source "$(dirname "$(readlink -f "$0")")/common.sh" smokeM
R="$ROOT/repo_M"; cd "$R/thesisdatasets/finetune_datasets/9_sentence_pairs"
cp build_report.txt build_report_git.txt
step build_dataset9 "$PYTHON" build_sentence_pairs.py
diff build_report_git.txt build_report.txt && echo "dataset 9 build report identical to git"
cd "$R/experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server"
step exp13_prepare ./run.sh prepare
step exp13_smoke   ./run.sh smoke
