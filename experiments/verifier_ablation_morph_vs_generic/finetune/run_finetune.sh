#!/usr/bin/env bash
# Fine-tune runs of the ablation (see ../README.md and runs.tsv).
#   ./run_finetune.sh A2 42          one run, one seed
#   ./run_finetune.sh priority 1     every run with priority <= 1, all its seeds
#   ./run_finetune.sh all            every run in runs.tsv
# Runs whose output folder already holds all_results.json are skipped, so the command can be restarted.
# DATA_ROOT  = the finetune_datasets folder (default: the one in this repo)
# OUT_ROOT   = where models are written (default: ./outputs next to this script)
# PYTHON     = interpreter (default: python)
# EXTRA_ARGS = extra arguments appended last, so they override hyperparameters.args (used for dry runs)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="${DATA_ROOT:-$HERE/../../../thesisdatasets/finetune_datasets}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"
PYTHON="${PYTHON:-python}"
# RUNS / HP: run table and settings file (defaults: the first design). The second design uses run_v2.sh, which sets both.
RUNS="${RUNS:-$HERE/runs.tsv}"
HP="${HP:-$HERE/hyperparameters.args}"
TEST_FILE="$DATA_ROOT/1_binary_verifier_RELEASED_041225/test.csv"
# transformers renamed --evaluation_strategy to --eval_strategy (4.41); use whichever the installed version accepts
EVAL_ARG="$("$PYTHON" -c "from transformers import TrainingArguments as T; import inspect; print('--eval_strategy' if 'eval_strategy' in inspect.signature(T.__init__).parameters else '--evaluation_strategy')")"

run_one() {
  local run="$1" seed="$2" train val
  train="$(awk -F'\t' -v r="$run" '$1==r{print $2}' "$RUNS")"
  val="$(awk -F'\t' -v r="$run" '$1==r{print $3}' "$RUNS")"
  [ -n "$train" ] || { echo "unknown run: $run" >&2; exit 1; }
  for f in "$DATA_ROOT/$train" "$DATA_ROOT/$val" "$TEST_FILE"; do
    [ -f "$f" ] || { echo "missing file: $f" >&2; exit 1; }
  done
  local out="$OUT_ROOT/verifier_${run}_seed${seed}"
  if [ -f "$out/all_results.json" ]; then echo "=== $run seed $seed already done, skipping"; return 0; fi
  mkdir -p "$out"
  echo "=== $run seed $seed -> $out"
  # shellcheck disable=SC2046,SC2086
  "$PYTHON" "$HERE/finetune_binary_verifier.py" $(tr '\n' ' ' < "$HP") \
    --train_file "$DATA_ROOT/$train" --validation_file "$DATA_ROOT/$val" --test_file "$TEST_FILE" \
    "$EVAL_ARG" steps --seed "$seed" --output_dir "$out" ${EXTRA_ARGS:-} < /dev/null 2>&1 | tee "$out/train.log"
  # copy the log and metrics to ../logs without progress-bar lines and without local paths (user names stay out of git)
  mkdir -p "$HERE/../logs"; local root; root="$(cd "$HERE/../../.." && pwd)"
  for f in train.log training_info.txt all_results.json; do
    [ -f "$out/$f" ] || continue
    tr '\r' '\n' < "$out/$f" | grep -v 'it/s\]\|s/it\]' | sed -e "s#$root/##g" -e "s#$HOME#~#g" > "$HERE/../logs/${run}_seed${seed}.${f/train.log/train.txt}"
  done; true
}

run_many() {  # $1 = highest priority to include
  tail -n +2 "$RUNS" | while IFS=$'\t' read -r run _ _ seeds prio _; do
    [ "$prio" -le "$1" ] || continue
    for s in $seeds; do run_one "$run" "$s"; done
  done
}

if [ "${1:-}" = "all" ]; then run_many 99
elif [ "${1:-}" = "priority" ] && [ $# -eq 2 ]; then run_many "$2"
elif [ $# -eq 2 ]; then run_one "$1" "$2"
else echo "usage: $0 <run> <seed> | priority <n> | all" >&2; exit 1
fi
