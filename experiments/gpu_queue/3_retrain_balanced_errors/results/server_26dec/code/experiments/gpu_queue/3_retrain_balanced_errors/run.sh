#!/usr/bin/env bash
# Balanced sparse-error retraining, second design.  ./run.sh stage1 | rest      (GPU=<id> to choose a GPU)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$HERE/../../verifier_retrain_sparse_errors"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
case "${1:-}" in
  stage1) "$EXP/finetune/run_v2.sh" B1 42; "$EXP/evaluate/run_evaluation.sh" B1 ;;
  rest)   "$EXP/finetune/run_v2.sh" priority 2; "$EXP/evaluate/run_evaluation.sh" B ;;
  *) echo "usage: ./run.sh stage1 | rest" >&2; exit 1 ;;
esac
