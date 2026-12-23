source "$(dirname "$(readlink -f "$0")")/smoke_common.sh"; cd "$G/9_train_on_real_errors"
s "exp9 RPI fold 0 tiny" env PAIRS=8 EPOCHS=1 PW_HELD=2 PW_EXTRA_REPEAT=1 ./run.sh RPI 0
s "exp9 INJ tiny" env PAIRS=8 EPOCHS=1 PW_HELD=2 ./run.sh INJ all
s "exp9 tiny evaluate (partial)" env REQUIRE_ALL_FOLDS=0 SANITY_N=2 NBOOT=50 ./run.sh evaluate
s "results" bash -c "ls outputs results; head -40 results/real_cv_summary.md"
echo SMOKE_B_FINISHED
