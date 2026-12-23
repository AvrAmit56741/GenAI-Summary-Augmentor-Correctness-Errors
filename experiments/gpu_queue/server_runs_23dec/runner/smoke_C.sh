source "$(dirname "$(readlink -f "$0")")/smoke_common.sh"; cd "$G"
M="$HOME/verifier_retrain_sparse/outputs"
s "mem: R2 seed42, 4 longest benchmark pairs (RTX 4090 worst case)" bash -c "cd $EV && $PYTHON $ROOT/runner/smoke_mem.py $M/verifier_R2_seed42"
s "exp1 tiny evaluate R0 (QUICK, 10 longest held-out rows)" env QUICK=1 EVAL_CSV="$ROOT/smoke_held.csv" OUT_ROOT="$M" "$R/experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh" R0
echo SMOKE_C_FINISHED
