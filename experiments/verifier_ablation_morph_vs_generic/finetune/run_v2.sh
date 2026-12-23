#!/usr/bin/env bash
# Second design (23 Dec): run table runs_v2.tsv, settings hyperparameters_v2.args.
#   ./run_v2.sh A2 42        stage 1: ONE model. Evaluate it (../evaluate/run_evaluation.sh) before anything else.
#   ./run_v2.sh priority 1   every other run; refused until stage 1 has passed
# Stage 1 has passed when ../evaluate/run_evaluation.sh has written STAGE1_PASSED next to this script (it does so
# when A2 seed 42 meets the pass criteria of the README). To override by hand: touch STAGE1_PASSED.
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "$*" != "A2 42" ] && [ ! -f "$HERE/STAGE1_PASSED" ]; then
  echo "Refused: stage 1 (A2 seed 42) has not passed yet. Run './run_v2.sh A2 42', then ../evaluate/run_evaluation.sh." >&2; exit 1
fi
RUNS="$HERE/runs_v2.tsv" HP="$HERE/hyperparameters_v2.args" exec "$HERE/run_finetune.sh" "$@"
