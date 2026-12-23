source "$(dirname "$(readlink -f "$0")")/smoke_common.sh"; cd "$G"
s "mem: released verifier, 4 longest benchmark pairs" bash -c "cd $EV && $PYTHON $ROOT/runner/smoke_mem.py $RELEASED"
s "exp8 CJ tiny train (4 steps)" env EXTRA_ARGS="--max_steps 4 --eval_steps 2 --save_steps 2 --warmup_steps 1 --logging_steps 1 --max_train_samples 64 --max_eval_samples 8 --max_predict_samples 8" ./8_released_recipe_clean_seeds/run.sh CJ 42
s "exp8 tiny evaluate (QUICK, 10 longest held-out rows)" env QUICK=1 EVAL_CSV="$ROOT/smoke_held.csv" ./8_released_recipe_clean_seeds/run.sh evaluate
s "exp6 CPWF tiny train" env CLEAN_INIT="$G/released_recipe/outputs/verifier_CJ_seed42" PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_EVAL_EVERY=4 ./6_from_scratch_pairwise_token/run.sh CPWF 42
s "exp4 PWF tiny train" env PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99 PW_EVAL_EVERY=4 ./4_pairwise_margin/run.sh PWF 42
s "list outputs" bash -c "ls released_recipe/outputs/verifier_CJ_seed42 6_from_scratch_pairwise_token/outputs/verifier_CPWF_seed42 4_pairwise_margin/outputs/verifier_PWF_seed42; cat released_recipe/outputs/verifier_CJ_seed42/all_results.json"
echo SMOKE_A_FINISHED
