#!/usr/bin/env bash
# Run the acceptance tests on every finished model, then build the result tables.
#   ./run_evaluation.sh                 all finished models under ../finetune/outputs
#   ./run_evaluation.sh R2              only runs whose name starts with R2
# PYTHON   = interpreter with torch + transformers (default: python)
# OUT_ROOT = where the models are (default: ../finetune/outputs). A model copied from the server goes there as
#            verifier_<run>_seed<seed>/ and must contain all_results.json.
# QUICK=1  only the held-out sparse-error file (about 20 minutes per model on the Mac); the default also scores
#          the benchmark, the K-edit curve, the two-source test, article dependence and the real erroneous summaries.
# Every step is resumable: scores are appended to .jsonl files and finished rows are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/../../.."
EVAL="$REPO/paper/results/eval"
PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/../finetune/outputs}"
HELD="$REPO/thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv"
SC="$HERE/../results/scores"; mkdir -p "$SC"
[ -f "$EVAL/real_error_summaries.csv" ] || "$PYTHON" "$EVAL/build_real_error_summaries.py"   # not in git; built from repo files
# the released verifier on the held-out file, once (baseline of the comparisons)
if [ ! -f "$SC/sparse_eval_retrain_released_seed0.jsonl" ]; then
  echo "=== released verifier on the held-out file"
  "$PYTHON" "$EVAL/exp_sparse_eval.py" "$HELD" NLI-hebrew-binary-correctness-metric retrain_released_seed0 > /dev/null
  cp "$EVAL"/sparse_eval_retrain_released_seed0.jsonl "$EVAL"/sparse_eval_retrain_released_seed0_by_family.csv "$SC/"
fi
for d in "$OUT_ROOT"/verifier_"${1:-}"*_seed*; do
  [ -f "$d/all_results.json" ] || continue
  name="$(basename "$d" | sed 's/^verifier_//')"; tag="retrain_$name"
  echo "=== $name"
  "$PYTHON" "$EVAL/exp_sparse_eval.py" "$HELD" "$d" "$tag" > /dev/null
  cp "$EVAL/sparse_eval_${tag}.jsonl" "$EVAL/sparse_eval_${tag}_by_family.csv" "$SC/"
  [ "${QUICK:-0}" = "1" ] && continue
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
