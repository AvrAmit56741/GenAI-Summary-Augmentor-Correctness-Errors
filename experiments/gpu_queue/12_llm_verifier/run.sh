#!/usr/bin/env bash
# A Hebrew LLM fine-tuned as the verifier (low-rank adapters), same pairs and folds as experiment 9.
#   GPU=<id> ./run.sh <arm> <fold> [seed]        LLM_BASE=<hub id> (default dicta-il/DictaLM-3.0-1.7B-Instruct)
#   ./run.sh evaluate                             out-of-fold results (tables in ./results); the released encoder is included
# Arms: LZS   the LLM as it is, no training (an open LLM judge that answers yes or no)        fold = all
#       LINJ  600 injected pairs; no real pair; one model serves all folds                     fold = all
#       LRPI  600 injected pairs + the real pairs of the four training folds x4                fold = 0..4
# Needs: pip install peft. Rehearsal: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_MAXLEN=512 PW_EXTRA_REPEAT=1 PW_GATE_STEP=999999 ./run.sh LRPI 0
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"; BASE="${LLM_BASE:-dicta-il/DictaLM-3.0-1.7B-Instruct}"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
PAIRS_CSV="${REAL_PAIRS:-$REPO/thesisdatasets/finetune_datasets/8_real_error_pairs/real_pairs.csv}"
if [ "${1:-}" = "evaluate" ]; then
  TITLE="Experiment 12: a Hebrew LLM as the verifier, out-of-fold results" OUT_ROOT="$OUT_ROOT" RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" REAL_PAIRS="$PAIRS_CSV" "$PYTHON" "$HERE/../9_train_on_real_errors/evaluate_real_cv.py"; exit 0
fi
ARM="${1:?arm}"; FOLD="${2:?fold (0-4, or all for LZS and LINJ)}"; SEED="${3:-42}"
case "$ARM-$FOLD" in LRPI-[0-4]|LINJ-all|LZS-all) ;; *) echo "arms: LZS all | LINJ all | LRPI 0..4" >&2; exit 1 ;; esac
OUT="$OUT_ROOT/verifier_${ARM}_fold${FOLD}_seed${SEED}"
if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
if [ "$ARM" = "LZS" ]; then      # no training: a folder that names the base model is all the evaluation needs
  "$PYTHON" "$HERE/../common/llm_verifier.py" zero-shot "$OUT" "$BASE" "${PW_MAXLEN:-6144}"
  echo "done: $OUT"; exit 0
fi
case "$ARM" in
  LRPI) REP="${PW_EXTRA_REPEAT:-4}"; export PW_EXTRA_PAIRS="$PAIRS_CSV" PW_FOLD="$FOLD"; GATE="${PW_GATE_STEP:-999999}" ;;
  LINJ) REP=1; GATE="${PW_GATE_STEP:-300}" ;;      # the only arm with a gate: by step 300 the training pairs must have improved
esac
WORK="$OUT_ROOT/work_${ARM}_fold${FOLD}_seed${SEED}"; rm -rf "$WORK"
PW_BACKEND=llm PW_INIT="$BASE" PW_SEED="$SEED" PW_PAIRWISE=1 PW_TOKEN=0 PW_FAITHFUL="${PW_FAITHFUL:-1}" PW_EXTRA_REPEAT="$REP" PW_HELD="${PW_HELD:-25}" PW_GATE_STEP="$GATE" PW_MAXLEN="${PW_MAXLEN:-6144}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-999999}" \
  "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "${PAIRS:-600}" "${EPOCHS:-2}" "${LR:-1e-4}" 2>&1 | tee "$OUT_ROOT/train_${ARM}_fold${FOLD}_seed${SEED}.log"
[ -f "$WORK/model/llm_verifier.json" ] || { echo "no final model in $WORK" >&2; exit 2; }
mkdir -p "$OUT"; cp -r "$WORK/model/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"; tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"
echo "done: $OUT"
