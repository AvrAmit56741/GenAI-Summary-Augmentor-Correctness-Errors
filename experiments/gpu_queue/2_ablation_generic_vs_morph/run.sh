#!/usr/bin/env bash
# Ablation, second design.  ./run.sh stage1 | rest | full      (GPU=<id> to choose a GPU)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$HERE/../../verifier_ablation_morph_vs_generic"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
case "${1:-}" in
  stage1) "$EXP/finetune/run_v2.sh" A2 42; "$EXP/evaluate/run_evaluation.sh" A2 ;;
  rest)   "$EXP/finetune/run_v2.sh" priority 1; "$EXP/evaluate/run_evaluation.sh" ;;
  full)   # the same tests as the other experiments (benchmark, edit curve, two sources, article dependence, real errors) on the nine arms
          OUT_ROOT="${OUT_ROOT:-$EXP/finetune/outputs}" PYTHON="${PYTHON:-python}" "$HERE/../../verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" A ;;
  *) echo "usage: ./run.sh stage1 | rest | full" >&2; exit 1 ;;
esac
