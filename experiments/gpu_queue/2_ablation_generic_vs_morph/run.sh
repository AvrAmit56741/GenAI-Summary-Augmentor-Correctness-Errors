#!/usr/bin/env bash
# Ablation, second design.  ./run.sh stage1 | rest      (GPU=<id> to choose a GPU)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$HERE/../../verifier_ablation_morph_vs_generic"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
case "${1:-}" in
  stage1) "$EXP/finetune/run_v2.sh" A2 42; "$EXP/evaluate/run_evaluation.sh" A2 ;;
  rest)   "$EXP/finetune/run_v2.sh" priority 1; "$EXP/evaluate/run_evaluation.sh" ;;
  *) echo "usage: ./run.sh stage1 | rest" >&2; exit 1 ;;
esac
