#!/usr/bin/env bash
# Score every finished ablation model, then build the result tables.
#   ./run_evaluation.sh            all finished models under ../finetune/outputs
# PYTHON   = interpreter with torch + transformers (default: python)
# OUT_ROOT = where the models are (default: ../finetune/outputs)
# BENCH=1  also scores the 4,024-pair benchmark (secondary; about 15 minutes per model on a GPU)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/../../.."
EVAL="$REPO/paper/results/eval"
PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/../finetune/outputs}"
HELD="$REPO/thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv"
mkdir -p "$HERE/../results/scores"
for d in "$OUT_ROOT"/verifier_A*_seed*; do
  [ -f "$d/all_results.json" ] || continue
  tag="ablation_$(basename "$d" | sed 's/^verifier_//')"
  echo "=== $tag"
  "$PYTHON" "$EVAL/exp_sparse_eval.py" "$HELD" "$d" "$tag" > /dev/null
  cp "$EVAL/sparse_eval_${tag}.jsonl" "$EVAL/sparse_eval_${tag}_by_family.csv" "$HERE/../results/scores/"
  if [ "${BENCH:-0}" = "1" ]; then
    "$PYTHON" "$EVAL/exp_mfact_he.py" "$d" "${tag#ablation_}" ablation_bench "${tag#ablation_}" > /dev/null
    cp "$EVAL/ablation_bench_${tag#ablation_}.txt" "$HERE/../results/scores/"
  fi
done
"$PYTHON" "$HERE/collect_results.py"
