#!/usr/bin/env bash
# Scoring items on the real errors: baselines, open LLM judges, a summary-only encoder. Same table as experiment 9.
#   ./run.sh baselines                  HEntailment and HebNLI as they are, whole summary and sentence by sentence
#   ./run.sh judges                     open LLMs asked yes or no, no training. LLM_JUDGES="hub_id hub_id ..."
#   GPU=<id> ./run.sh summary-only [seed]      train the summary-only encoder (released recipe, no article)
#   ./run.sh summary-only-evaluate      score it
# Tables in ./results/<item>/. RELEASED=<folder of the released verifier> is read by the evaluation (default: ~/.cache/morphevalheb_models/...).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; PYTHON="${PYTHON:-python}"; EVAL="$HERE/../9_train_on_real_errors/evaluate_real_cv.py"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; RES="${RESULTS_DIR:-$HERE/results}"; mkdir -p "$OUT_ROOT"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
case "${1:-}" in
  baselines)
    mkdir -p "$OUT_ROOT/none"
    for sc in summary sentmin; do
      SCORER=$sc TITLE="Baselines on the real errors (no training on these data)" EXTRA_MODELS="${BASELINES:-HEntailment=ronke21/HEntailment-neodictabert:0,HebNLI=ronke21/hebnli-neodictabert:0}" \
        OUT_ROOT="$OUT_ROOT/none" RESULTS_DIR="$RES/baselines" "$PYTHON" "$EVAL"
    done ;;
  judges)
    for base in ${LLM_JUDGES:-dicta-il/DictaLM-3.0-1.7B-Instruct}; do
      out="$OUT_ROOT/judges/verifier_ZS-$(basename "$base")_foldall_seed0"
      [ -f "$out/all_results.json" ] || "$PYTHON" "$HERE/../common/llm_verifier.py" zero-shot "$out" "$base" "${LLM_MAXLEN:-6144}"
    done
    TITLE="Open LLMs as yes/no judges on the real errors (no training)" OUT_ROOT="$OUT_ROOT/judges" RESULTS_DIR="$RES/judges" "$PYTHON" "$EVAL" ;;
  summary-only)
    D7="$HERE/../../../thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean"
    [ -f "$D7/train_CJ_summary_only.csv" ] || "$PYTHON" "$HERE/build_summary_only.py"
    OUT_ROOT="$OUT_ROOT/summary_only" PYTHON="$PYTHON" RUNS="$HERE/runs.tsv" HP="$HERE/../released_recipe/hyperparameters_released_recipe.args" "$HERE/../../verifier_retrain_sparse_errors/finetune/run_finetune.sh" CS "${2:-42}" ;;
  summary-only-evaluate)
    m="$(ls -d "$OUT_ROOT"/summary_only/verifier_CS_seed* | head -1)"; [ -f "$m/all_results.json" ] || { echo "no finished summary-only model in $OUT_ROOT/summary_only" >&2; exit 1; }
    mkdir -p "$OUT_ROOT/none"
    TITLE="Summary-only encoder on the real errors (it never sees the article)" EXTRA_MODELS="summary-only=$m:1:noarticle" OUT_ROOT="$OUT_ROOT/none" RESULTS_DIR="$RES/summary_only" "$PYTHON" "$EVAL" ;;
  *) echo "usage: ./run.sh baselines | judges | summary-only [seed] | summary-only-evaluate" >&2; exit 1 ;;
esac
