#!/usr/bin/env bash
# Released recipe on dataset 7 (used by experiments 7 and 8; models and tables are shared so the arms sit in one table).
#   GPU=<id> ./run.sh <run> <seed>      run = CJ (joint), CI (Hebrew-article rows only), CN (translated rows only)
#   ./run.sh evaluate                   score every finished model (tables in ./results)
# EXTRA_ARGS is passed to the training script last (rehearsals).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; FT="$HERE/../../verifier_retrain_sparse_errors"
export OUT_ROOT="${OUT_ROOT:-$HERE/outputs}" PYTHON="${PYTHON:-python}"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
if [ "${1:-}" = "evaluate" ]; then
  RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" "$FT/evaluate/run_evaluation.sh" "C"; exit 0
fi
[ $# -eq 2 ] || { echo "usage: ./run.sh <CJ|CI|CN> <seed> | evaluate" >&2; exit 1; }
RUNS="$HERE/runs.tsv" HP="$HERE/hyperparameters_released_recipe.args" "$FT/finetune/run_finetune.sh" "$1" "$2"
