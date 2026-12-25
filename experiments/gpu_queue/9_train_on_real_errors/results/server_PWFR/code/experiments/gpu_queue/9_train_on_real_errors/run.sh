#!/usr/bin/env bash
# Training on real LLM errors with their corrections, cross-validated by article.
#   RELEASED=/path/to/NLI-hebrew-binary-correctness-metric GPU=<id> ./run.sh <arm> <fold> [seed]
#   ./run.sh evaluate                 out-of-fold results of every finished arm (tables in ./results)
# Arms: RPI  600 injected pairs + the real pairs of the four training folds (each 4 times)     fold = 0..4
#       RP   the real pairs of the four training folds only (each 8 times)                     fold = 0..4
#       INJ  600 injected pairs only: the control, no real pair; one model serves all folds    fold = all
# Rehearsal on a small machine: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_MAXLEN=1024 PW_EXTRA_REPEAT=1 ./run.sh RPI 0
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
PAIRS_CSV="${REAL_PAIRS:-$REPO/thesisdatasets/finetune_datasets/8_real_error_pairs/real_pairs.csv}"
if [ "${1:-}" = "evaluate" ]; then
  OUT_ROOT="$OUT_ROOT" RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" REAL_PAIRS="$PAIRS_CSV" "$PYTHON" "$HERE/evaluate_real_cv.py"; exit 0
fi
ARM="${1:?arm}"; FOLD="${2:?fold (0-4, or all for INJ)}"; SEED="${3:-42}"; : "${RELEASED:?set RELEASED to the folder of the released verifier}"
[ -f "$PAIRS_CSV" ] || { echo "missing $PAIRS_CSV: run thesisdatasets/finetune_datasets/8_real_error_pairs/build_real_error_pairs.py" >&2; exit 1; }
case "$ARM" in
  RPI) N="${PAIRS:-600}"; REP="${PW_EXTRA_REPEAT:-4}"; export PW_EXTRA_PAIRS="$PAIRS_CSV" PW_FOLD="$FOLD" ;;
  RP)  N=0;               REP="${PW_EXTRA_REPEAT:-8}"; export PW_EXTRA_PAIRS="$PAIRS_CSV" PW_FOLD="$FOLD" ;;
  INJ) N="${PAIRS:-600}"; REP=1; [ "$FOLD" = "all" ] || { echo "INJ has no fold: ./run.sh INJ all" >&2; exit 1; } ;;
  *) echo "unknown arm: $ARM (RPI, RP, INJ)" >&2; exit 1 ;;
esac
case "$ARM-$FOLD" in RPI-[0-4]|RP-[0-4]|INJ-all) ;; *) echo "fold must be 0-4 for RPI and RP" >&2; exit 1 ;; esac
OUT="$OUT_ROOT/verifier_${ARM}_fold${FOLD}_seed${SEED}"
if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
WORK="$OUT_ROOT/work_${ARM}_fold${FOLD}_seed${SEED}"; rm -rf "$WORK"
# no gate and no checkpoint selection: the runs are short, and the model after the last step is the one evaluated,
# so nothing about the test fold or about injected validation pairs decides which model is kept
PW_INIT="$RELEASED" PW_SEED="$SEED" PW_PAIRWISE=1 PW_TOKEN=0 PW_FAITHFUL="${PW_FAITHFUL:-1}" PW_EXTRA_REPEAT="$REP" PW_HELD="${PW_HELD:-25}" PW_GATE_STEP=999999 PW_MAXLEN="${PW_MAXLEN:-4096}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-999999}" \
  "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "$N" "${EPOCHS:-2}" "${LR:-1e-5}" 2>&1 | tee "$OUT_ROOT/train_${ARM}_fold${FOLD}_seed${SEED}.log"
[ -f "$WORK/model/config.json" ] || { echo "no final model in $WORK" >&2; exit 2; }
mkdir -p "$OUT"; cp -r "$WORK/model/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"; tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"
echo "done: $OUT"
