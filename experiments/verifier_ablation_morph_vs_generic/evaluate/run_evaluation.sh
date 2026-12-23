#!/usr/bin/env bash
# Evaluate every finished model of the second design, then build the tables and the stage-1 verdict.
#   ./run_evaluation.sh            all finished models under ../finetune/outputs
#   ./run_evaluation.sh A2         only runs whose name starts with A2
# PYTHON   = interpreter with torch + transformers (default: python)
# OUT_ROOT = where the models are (default: ../finetune/outputs); a model folder must contain all_results.json
# Every step is resumable. The released verifier is scored once on the same file as the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/../../.."
EVAL="$REPO/paper/results/eval"
PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/../finetune/outputs}"
HELD="$REPO/thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/eval_balanced_heldout.csv"
SC="$HERE/../results/scores"; mkdir -p "$SC"
P=ablation_v2
if [ ! -f "$SC/sparse_eval_${P}_released_seed0.jsonl" ]; then
  echo "=== released verifier on the held-out file"
  "$PYTHON" "$EVAL/exp_sparse_eval.py" "$HELD" NLI-hebrew-binary-correctness-metric "${P}_released_seed0" > /dev/null
  cp "$EVAL/sparse_eval_${P}_released_seed0.jsonl" "$SC/"
fi
for d in "$OUT_ROOT"/verifier_"${1:-}"*_seed*; do
  [ -f "$d/all_results.json" ] || continue
  name="$(basename "$d" | sed 's/^verifier_//')"; tag="${P}_$name"
  echo "=== $name"
  "$PYTHON" "$EVAL/exp_sparse_eval.py" "$HELD" "$d" "$tag" > /dev/null
  cp "$EVAL/sparse_eval_${tag}.jsonl" "$SC/"
  [ -f "$d/predictions.csv" ] && cp "$d/predictions.csv" "$SC/test_predictions_${tag}.csv"
done
"$PYTHON" "$HERE/collect_results.py"
