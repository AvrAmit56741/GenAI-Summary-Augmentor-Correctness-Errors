#!/usr/bin/env bash
# Ablation.  (GPU=<id> to choose a GPU)
#   Pairwise design (run this first; it uses the only training recipe that has been seen to learn sparse errors):
#     RELEASED=/path/to/NLI-hebrew-binary-correctness-metric ./run.sh pairwise <PA1|PA2|PA3> <seed>
#     ./run.sh pairwise-evaluate            tables in ./results
#   Cross-entropy design from the base encoder:  ./run.sh stage1 | rest | full
# Rehearsal of a pairwise arm on a small machine: PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_MAXLEN=1024 ./run.sh pairwise PA1 42
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$HERE/../../verifier_ablation_morph_vs_generic"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
case "${1:-}" in
  stage1) "$EXP/finetune/run_v2.sh" A2 42; "$EXP/evaluate/run_evaluation.sh" A2 ;;
  rest)   "$EXP/finetune/run_v2.sh" priority 1; "$EXP/evaluate/run_evaluation.sh" ;;
  full)   # the same tests as the other experiments (benchmark, edit curve, two sources, article dependence, real errors) on the nine arms
          OUT_ROOT="${OUT_ROOT:-$EXP/finetune/outputs}" PYTHON="${PYTHON:-python}" "$HERE/../../verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" A ;;
  pairwise)
    REPO="$HERE/../../.."; PYTHON="${PYTHON:-python}"; OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$OUT_ROOT"
    ARM="${2:?arm}"; SEED="${3:?seed}"; : "${RELEASED:?set RELEASED to the folder of the released verifier}"
    case "$ARM" in PA1) F=train_A1_generic.csv ;; PA2) F=train_A2_morph.csv ;; PA3) F=train_A3_both.csv ;; *) echo "unknown arm: $ARM (PA1 generic, PA2 Hebrew-specific, PA3 both)" >&2; exit 1 ;; esac
    OUT="$OUT_ROOT/verifier_${ARM}_seed${SEED}"; if [ -f "$OUT/all_results.json" ]; then echo "already done: $OUT"; exit 0; fi
    WORK="$OUT_ROOT/work_${ARM}_seed${SEED}"; rm -rf "$WORK"
    PW_TRAIN_FILE="$F" PW_INIT="${INIT:-$RELEASED}" PW_SEED="$SEED" PW_PAIRWISE=1 PW_TOKEN=0 PW_FAITHFUL="${PW_FAITHFUL:-1}" PW_HELD="${PW_HELD:-100}" PW_GATE_STEP="${PW_GATE_STEP:-400}" PW_MAXLEN="${PW_MAXLEN:-4096}" PW_EVAL_EVERY="${PW_EVAL_EVERY:-1000}" \
      "$PYTHON" "$REPO/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py" "$WORK" "${PAIRS:-2000}" "${EPOCHS:-3}" "${LR:-1e-5}" 2>&1 | tee "$OUT_ROOT/train_${ARM}_seed${SEED}.log"
    [ -d "$WORK/model_best" ] || { echo "no saved model (the gate stopped the run?): $WORK" >&2; exit 2; }
    mkdir -p "$OUT"; cp -r "$WORK/model_best/." "$OUT/"; cp "$WORK/log.jsonl" "$OUT/training_log.jsonl"; tail -n 1 "$WORK/log.jsonl" > "$OUT/all_results.json"; echo "done: $OUT" ;;
  pairwise-evaluate)
    RESULTS_DIR="${RESULTS_DIR:-$HERE/results}" OUT_ROOT="${OUT_ROOT:-$HERE/outputs}" PYTHON="${PYTHON:-python}" "$HERE/../../verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" PA ;;
  *) echo "usage: ./run.sh pairwise <PA1|PA2|PA3> <seed> | pairwise-evaluate | stage1 | rest | full" >&2; exit 1 ;;
esac
