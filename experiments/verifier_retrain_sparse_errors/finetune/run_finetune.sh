#!/usr/bin/env bash
# Fine-tune one run of the sparse-error verifier experiment.
#   ./run_finetune.sh R2 42        one run, one seed
#   ./run_finetune.sh all          all six runs, one after the other
# DATA_ROOT = the finetune_datasets folder (default: the one in this repo)
# OUT_ROOT  = where models are written (default: ./outputs next to this script)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="${DATA_ROOT:-$HERE/../../../thesisdatasets/finetune_datasets}"
OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"
TEST_FILE="$DATA_ROOT/1_binary_verifier_RELEASED_041225/test.csv"

run_one() {
  local run="$1" seed="$2" train val
  train="$(awk -F'\t' -v r="$run" '$1==r{print $2}' "$HERE/runs.tsv")"
  val="$(awk -F'\t' -v r="$run" '$1==r{print $3}' "$HERE/runs.tsv")"
  [ -n "$train" ] || { echo "unknown run: $run" >&2; exit 1; }
  for f in "$DATA_ROOT/$train" "$DATA_ROOT/$val" "$TEST_FILE"; do
    [ -f "$f" ] || { echo "missing file: $f" >&2; exit 1; }
  done
  local out="$OUT_ROOT/verifier_${run}_seed${seed}"
  mkdir -p "$out"
  echo "=== $run seed $seed -> $out"
  # shellcheck disable=SC2046
  python "$HERE/finetune_binary_verifier.py" $(tr '\n' ' ' < "$HERE/hyperparameters.args") \
    --train_file "$DATA_ROOT/$train" --validation_file "$DATA_ROOT/$val" --test_file "$TEST_FILE" \
    --seed "$seed" --output_dir "$out" < /dev/null 2>&1 | tee "$out/train.log"
}

if [ "${1:-}" = "all" ]; then
  tail -n +2 "$HERE/runs.tsv" | while IFS=$'\t' read -r run _ _ seeds _; do
    for s in $seeds; do run_one "$run" "$s"; done
  done
elif [ $# -eq 2 ]; then
  run_one "$1" "$2"
else
  echo "usage: $0 <R0|R1|R2|R3> <seed>   or   $0 all" >&2; exit 1
fi
