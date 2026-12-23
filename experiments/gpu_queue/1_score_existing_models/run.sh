#!/usr/bin/env bash
# Score the six first-design models (R0, R1, R2 x3, R3) with the full evaluation. No training.
#   OUT_ROOT=/path/to/first_design/outputs PYTHON=python ./run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${OUT_ROOT:?set OUT_ROOT to the folder that holds verifier_R0_seed13, verifier_R1_seed42, ...}"
for r in R0 R1 R2 R3; do
  OUT_ROOT="$OUT_ROOT" PYTHON="${PYTHON:-python}" "$HERE/../../verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" "$r"
done
