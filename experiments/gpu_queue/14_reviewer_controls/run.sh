#!/usr/bin/env bash
# Experiment 14: controls asked for by reviewers. It reuses the data, training script and arms of experiment 13.
#   ./run.sh prepare            build the data of experiment 13 plus the tests of this experiment, and check them
#   ./run.sh cpu                the two CPU checks (source-free artifact, edit-status shortcut), minutes
#   ./run.sh identical          every model on identical input: NLI baselines, Qwen3 8B, two-row, four-row, main model
#   ./run.sh rewrites           Qwen3 8B rewrites both versions of every real pair, and the edited evidence (needs the GPU; read the sample before use)
#   ./run.sh controls           control items with one construction left out of training (10 arms x seeds)
#   ./run.sh families           injected training with one Hebrew-specific family left out (7 arms x seeds)
#   ./run.sh factorial          2x2x2: Hebrew-specific errors x counterfactual rows x control items (8 arms x seeds)
#   ./run.sh within             within-pair analysis of the real pairs for the runs of this folder (CPU)
#   ./run.sh score NAME DIR     score a kept model (folder with config.json) on every test, no training
#   ./run.sh aggregate          tables -> results/RESULTS${RESULTS_TAG}.md
# Settings: CLEAN=<clean-data checkpoint CJ_seed42>  K=<evidence sentences, default 6>  SEEDS="42 13 7"  PYTHON=<python>
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; X13="$HERE/../13_source_dependent_sentence_verifier"; PYTHON="${PYTHON:-python}"; export PYTHON
export K="${K:-6}"; export MAXLEN="${MAXLEN:-$([ "$K" -le 3 ] && echo 512 || { [ "$K" -le 6 ] && echo 768 || echo 1280; })}"
export DATA="${DATA:-$HERE/data_k$K}"; export OUT_ROOT="${OUT_ROOT:-$HERE/outputs_k$K}"; export RESULTS_TAG="${RESULTS_TAG:-_k$K}"; SEEDS="${SEEDS:-42 13 7}"
mkdir -p "$DATA" "$OUT_ROOT" "$HERE/results"
r13() { "$X13/gpu_server/run.sh" "$@"; }
case "${1:-}" in
  prepare) r13 prepare || { echo "experiment 13 prepare failed" >&2; exit 1; }
           ( cd "$DATA" && "$PYTHON" "$HERE/build_real_shared_test.py" && "$PYTHON" "$HERE/build_real_conditions.py" && "$PYTHON" "$HERE/build_structured_ood_test.py" && "$PYTHON" "$HERE/validate_data.py" ) ;;
  cpu)     ( cd "$DATA" && "$PYTHON" "$HERE/source_free_artifact.py" ${ENCODER:-} | tee "$HERE/results/SOURCE_FREE${RESULTS_TAG}.txt" && "$PYTHON" "$HERE/edit_status_baseline.py" ${ENCODER:-} | tee "$HERE/results/EDIT_STATUS${RESULTS_TAG}.txt" ) ;;
  rewrites) ( cd "$DATA" && "$PYTHON" "$HERE/make_qwen_rewrites.py" "${QWEN:-Qwen/Qwen3-8B}" ) ;;
  identical) : "${CLEAN:?set CLEAN}"; r13 baselines; r13 qwen_zero || echo "  -> qwen_zero failed, continuing"
           for s in $SEEDS; do for a in clean_cj clean_two_row clean_robust; do r13 "$a" "$s" || echo "  -> $a $s failed, continuing"; done; done ;;
  controls) : "${CLEAN:?set CLEAN}"; for s in $SEEDS; do for k in agent_patient direction_prefix gender_pronoun negation number tense mis_gender mis_tense mis_number mis_negation; do r13 "clean_robust_wo_$k" "$s" || echo "  -> $k $s failed, continuing"; done; done ;;
  families) : "${CLEAN:?set CLEAN}"; for s in $SEEDS; do for f in gender tense root pronoun construct direction connective; do r13 "clean_without_$f" "$s" || echo "  -> $f $s failed, continuing"; done; r13 clean_fam_both "$s"; r13 clean_fam_generic "$s"; done ;;
  factorial) : "${CLEAN:?set CLEAN}"; for s in $SEEDS; do for a in g2n g2c g4n g4c h2n h2c h4n h4c; do r13 "fx_$a" "$s" || echo "  -> fx_$a $s failed, continuing"; done; done ;;
  within)  ( cd "$DATA" && "$PYTHON" "$HERE/within_pair.py" Sent "Sent=$OUT_ROOT/clean_robust_seed*" "Two-row=$OUT_ROOT/clean_two_row_seed*" "Four-row_no_controls=$OUT_ROOT/clean_cj_seed*" "HebNLI=$OUT_ROOT/base_HebNLI" "HEntailment=$OUT_ROOT/base_HEntailment" "Qwen3_8B=$OUT_ROOT/qwen_zero" ) | tee "$HERE/results/WITHIN_PAIR${RESULTS_TAG}.md" ;;
  score)   n="${2:?name}"; m="${3:?model folder}"; [ -e "$m/config.json" ] || { echo "no config.json in $m" >&2; exit 2; }; out="$OUT_ROOT/score_$n"; mkdir -p "$out"
           ( cd "$DATA" && env SENT_TEST=1 EVAL_ONLY=1 INIT="$m" OUT="$out" "$PYTHON" "$X13/train.py" ) > "$out/console.log" 2>&1 && touch "$out/done" || { echo "FAILED: see $out/console.log" >&2; exit 1; } ;;
  aggregate) "$PYTHON" "$HERE/aggregate.py" "$OUT_ROOT" | tee "$HERE/results/RESULTS${RESULTS_TAG}.md" ;;
  *) sed -n 2,13p "$0" ;;
esac
