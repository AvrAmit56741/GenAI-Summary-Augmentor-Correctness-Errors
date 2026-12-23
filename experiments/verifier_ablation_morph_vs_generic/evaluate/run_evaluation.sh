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
HELD="${EVAL_CSV:-$REPO/thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/eval_balanced_heldout.csv}"   # EVAL_CSV: another file, for rehearsals; collect_results.py reads the same variable
export RESULTS_DIR="${RESULTS_DIR:-$HERE/../results}"   # RESULTS_DIR: another results folder, for rehearsals (no STAGE1_PASSED is written then)
SC="$RESULTS_DIR/scores"
mkdir -p "$SC"; export EVAL_CSV="$HELD"
# EVAL_MAXLEN: token limit of every scoring script. 4096 is the limit the models are trained with. On a machine that
# cannot hold 4,096 tokens set EVAL_MAXLEN=3072 (it shortens the article in 13 of 1,304 held-out rows, 24 of 4,024
# benchmark pairs and 14 of the 333 real summaries). Scores are cached per run name: do not mix the two limits in one
# results folder.
export EVAL_MAXLEN="${EVAL_MAXLEN:-4096}"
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
