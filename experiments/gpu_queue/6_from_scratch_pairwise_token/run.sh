#!/usr/bin/env bash
# Pairwise and token-level training from the base encoder (no released verifier in the starting point).
#   GPU=<id> ./run.sh <arm> <seed>      one run
#   ./run.sh evaluate                   score every finished model (tables in ./results)
# Rehearsal on a small machine: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_MAXLEN=3072 ./run.sh <arm> <seed>
# Arms: SCE    cross-entropy only (the control: same data, same loop, no margin, no token loss)
#       SPW    + pairwise margin
#       SPWF   + pairwise margin + one more faithful summary per step
#       STKPWF + pairwise margin + faithful summary + token-level loss
#       CPWF   two stages: starts from the clean released-recipe model of experiment 8 (CLEAN_INIT=<.../verifier_CJ_seed42>),
#              then pairwise margin + faithful summary. No released verifier and no evaluation article anywhere.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
if [ "${1:-}" = "evaluate" ]; then
  RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" OUT_ROOT="$OUT_ROOT" PYTHON="$PYTHON" "$REPO/experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" "S"
  RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" OUT_ROOT="$OUT_ROOT" PYTHON="$PYTHON" "$REPO/experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" "CPWF"; exit 0
fi
ARM="${1:?arm}"; SEED="${2:?seed}"; FAITHFUL=0; INIT="${BASE:-dicta-il/neodictabert}"; LR_ARM=2e-5; GATE=2000; DENSE=2
case "$ARM" in
  SCE)    PAIRWISE=0; TOKEN=0 ;;
  SPW)    PAIRWISE=1; TOKEN=0 ;;
  SPWF)   PAIRWISE=1; TOKEN=0; FAITHFUL=1 ;;
  STKPWF) PAIRWISE=1; TOKEN=1; FAITHFUL=1 ;;
  CPWF)   PAIRWISE=1; TOKEN=0; FAITHFUL=1; INIT="${CLEAN_INIT:?set CLEAN_INIT to the folder of verifier_CJ_seed42 (experiment 8)}"; LR_ARM=1e-5; GATE=400; DENSE=4 ;;
  *) echo "unknown arm: $ARM (SCE, SPW, SPWF, STKPWF, CPWF)" >&2; exit 1 ;;
esac
OUT="$OUT_ROOT/verifier_${ARM}_seed${SEED}"
if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
WORK="$OUT_ROOT/work_${ARM}_seed${SEED}"; rm -rf "$WORK"
# the gate is later than in experiments 4 and 5 (step 2000 = 500 updates, after the warm-up of 300): a model that
# starts from the base encoder scores every summary near 0.5 at first
PW_INIT="$INIT" PW_DENSE_EVERY="${PW_DENSE_EVERY:-$DENSE}" PW_SEED="$SEED" PW_PAIRWISE="$PAIRWISE" PW_TOKEN="$TOKEN" PW_FAITHFUL="$FAITHFUL" PW_HELD="${PW_HELD:-100}" PW_GATE_STEP="${PW_GATE_STEP:-$GATE}" PW_MAXLEN="${PW_MAXLEN:-4096}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-1000}" \
  "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "${PAIRS:-4000}" "${EPOCHS:-3}" "${LR:-$LR_ARM}" 2>&1 | tee "$OUT_ROOT/train_${ARM}_seed${SEED}.log"
[ -d "$WORK/model_best" ] || { echo "no saved model (the gate stopped the run?): $WORK" >&2; exit 2; }
# the evaluation expects the model at the top of a verifier_<name>_seed<k> folder, next to all_results.json
mkdir -p "$OUT"; cp -r "$WORK/model_best/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"
if [ -f "$WORK/token_head.pt" ]; then cp "$WORK/token_head.pt" "$OUT/"; fi
tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"
echo "done: $OUT"
