#!/usr/bin/env bash
# Evaluate every finished model of the second design, then build the tables and the stage-1 verdict.
#   ./run_evaluation.sh            all finished models under ../finetune/outputs
#   ./run_evaluation.sh B1         only runs whose name starts with B1
# PYTHON   = interpreter with torch + transformers (default: python)
# OUT_ROOT = where the models are (default: ../finetune/outputs); a model folder must contain all_results.json
# QUICK=1  only the held-out file and the stage-1 verdict (about 10 minutes per model). The default also runs the
#          acceptance tests: benchmark, K-edit curve, two-source test, article dependence, real erroneous summaries.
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
P=retrain_v2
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
  [ "${QUICK:-0}" = "1" ] && continue
  [ -f "$EVAL/real_error_summaries.csv" ] || "$PYTHON" "$EVAL/build_real_error_summaries.py"   # not in git; built from repo files
  "$PYTHON" "$EVAL/exp_mfact_he.py" "$d" "$name" retrain_bench "$name" > /dev/null
  export VERIFIER_MODEL="$d" VERIFIER_TAG="$tag"
  "$PYTHON" "$EVAL/exp_k_sensitivity.py" > /dev/null
  "$PYTHON" "$EVAL/exp_two_sources.py" > /dev/null
  "$PYTHON" "$EVAL/exp_acceptance_tests.py" > /dev/null
  unset VERIFIER_MODEL VERIFIER_TAG
  cp "$EVAL/retrain_bench_${name}.jsonl" "$EVAL/k_sensitivity_summary_${tag}.csv" "$EVAL/two_sources_summary_${tag}.csv" "$EVAL/acceptance_${tag}.json" "$SC/"
done
"$PYTHON" "$HERE/collect_results.py"
"$PYTHON" "$HERE/acceptance_table.py"
