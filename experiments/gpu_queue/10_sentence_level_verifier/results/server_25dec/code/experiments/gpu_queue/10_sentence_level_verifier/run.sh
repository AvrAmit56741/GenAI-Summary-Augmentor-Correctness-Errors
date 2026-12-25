#!/usr/bin/env bash
# Sentence-level verifier: trained on the changed sentence of each pair, scored sentence by sentence.
#   RELEASED=/path/to/NLI-hebrew-binary-correctness-metric GPU=<id> ./run.sh <arm> <fold> [seed]
#   ./run.sh evaluate                 out-of-fold results, twice: lowest sentence score, and whole summary (tables in ./results)
# Arms: SINJ  600 injected sentence pairs; no real pair; one model serves all folds                fold = all
#       SRPI  600 injected sentence pairs + the real sentence pairs of the four training folds x4  fold = 0..4
#       SRP   the real sentence pairs of the four training folds only, x8                          fold = 0..4
# The released verifier scored sentence by sentence needs no training: "evaluate" always includes it.
# Rehearsal on a small machine: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_MAXLEN=1024 PW_EXTRA_REPEAT=1 ./run.sh SRPI 0
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"; D9="$REPO/thesisdatasets/finetune_datasets/9_sentence_pairs"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
if [ "${1:-}" = "evaluate" ]; then
  for sc in sentmin summary; do
    SCORER=$sc TITLE="Experiment 10: sentence-level verifier, out-of-fold results" OUT_ROOT="$OUT_ROOT" RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" "$PYTHON" "$HERE/../9_train_on_real_errors/evaluate_real_cv.py"
  done; exit 0
fi
ARM="${1:?arm}"; FOLD="${2:?fold (0-4, or all for SINJ)}"; SEED="${3:-42}"; : "${RELEASED:?set RELEASED to the folder of the released verifier}"
[ -f "$D9/sent_train.csv" ] || { echo "missing $D9/sent_train.csv: run thesisdatasets/finetune_datasets/9_sentence_pairs/build_sentence_pairs.py" >&2; exit 1; }
case "$ARM" in
  SRPI) N="${PAIRS:-600}"; REP="${PW_EXTRA_REPEAT:-4}"; export PW_EXTRA_PAIRS="$D9/sent_real_pairs.csv" PW_FOLD="$FOLD" ;;
  SRP)  N=0;               REP="${PW_EXTRA_REPEAT:-8}"; export PW_EXTRA_PAIRS="$D9/sent_real_pairs.csv" PW_FOLD="$FOLD" ;;
  SINJ) N="${PAIRS:-600}"; REP=1 ;;
  *) echo "unknown arm: $ARM (SINJ, SRPI, SRP)" >&2; exit 1 ;;
esac
case "$ARM-$FOLD" in SRPI-[0-4]|SRP-[0-4]|SINJ-all) ;; *) echo "fold must be 0-4 for SRPI and SRP, and all for SINJ" >&2; exit 1 ;; esac
OUT="$OUT_ROOT/verifier_${ARM}_fold${FOLD}_seed${SEED}"
if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
WORK="$OUT_ROOT/work_${ARM}_fold${FOLD}_seed${SEED}"; rm -rf "$WORK"
# as in experiment 9: no gate and no checkpoint selection, the model after the last step is the one evaluated.
# Natural rows, dense negatives and the extra faithful rows stay whole summaries (from train_B2.csv), so the model
# keeps reading whole summaries too; the pairs and the wrong-article rows are single sentences.
PW_TRAIN_FILE="$D9/sent_train.csv" PW_SELECT_FILE="$D9/sent_validation.csv" PW_INIT="$RELEASED" PW_SEED="$SEED" PW_PAIRWISE=1 PW_TOKEN=0 PW_FAITHFUL="${PW_FAITHFUL:-1}" PW_EXTRA_REPEAT="$REP" PW_HELD="${PW_HELD:-25}" PW_GATE_STEP=999999 PW_MAXLEN="${PW_MAXLEN:-4096}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-999999}" \
  "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "$N" "${EPOCHS:-2}" "${LR:-1e-5}" 2>&1 | tee "$OUT_ROOT/train_${ARM}_fold${FOLD}_seed${SEED}.log"
[ -f "$WORK/model/config.json" ] || { echo "no final model in $WORK" >&2; exit 2; }
mkdir -p "$OUT"; cp -r "$WORK/model/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"; tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"
echo "done: $OUT"
