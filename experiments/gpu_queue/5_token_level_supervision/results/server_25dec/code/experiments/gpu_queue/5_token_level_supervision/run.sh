#!/usr/bin/env bash
# Token-level supervision, with and without the pairwise margin.
#   RELEASED=/path/to/NLI-hebrew-binary-correctness-metric ./run.sh <arm> <seed>     (GPU=<id> to choose a GPU)
#   ./run.sh evaluate                                                               score every finished model
# Rehearsal on a small machine: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_MAXLEN=3072 ./run.sh <arm> <seed>
# Arms: TK (token loss + cross-entropy), TKPW (token loss + pairwise margin + cross-entropy)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
if [ "${1:-}" = "evaluate" ]; then
  OUT_ROOT="$OUT_ROOT" PYTHON="$PYTHON" "$REPO/experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" "TK"; exit 0
fi
ARM="${1:?arm}"; SEED="${2:?seed}"; : "${RELEASED:?set RELEASED to the folder of the released verifier}"
case "$ARM" in
  TK)   INIT="$RELEASED"; LR=1e-5; PAIRWISE=0; TOKEN=1 ;;
  TKPW) INIT="$RELEASED"; LR=1e-5; PAIRWISE=1; TOKEN=1 ;;
  *) echo "unknown arm: $ARM" >&2; exit 1 ;;
esac
OUT="$OUT_ROOT/verifier_${ARM}_seed${SEED}"
if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
WORK="$OUT_ROOT/work_${ARM}_seed${SEED}"; rm -rf "$WORK"
PW_INIT="$INIT" PW_SEED="$SEED" PW_PAIRWISE="$PAIRWISE" PW_TOKEN="$TOKEN" PW_HELD="${PW_HELD:-100}" PW_GATE_STEP="${PW_GATE_STEP:-400}" PW_MAXLEN="${PW_MAXLEN:-4096}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-1000}" \
  "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "${PAIRS:-4000}" "${EPOCHS:-3}" "$LR" 2>&1 | tee "$OUT_ROOT/train_${ARM}_seed${SEED}.log"
# the evaluation expects the model at the top of a verifier_<name>_seed<k> folder, next to all_results.json
mkdir -p "$OUT"; cp -r "$WORK/model_best/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"
if [ -f "$WORK/token_head.pt" ]; then cp "$WORK/token_head.pt" "$OUT/"; fi
tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"
echo "done: $OUT"
