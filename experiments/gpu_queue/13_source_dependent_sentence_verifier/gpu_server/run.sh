#!/usr/bin/env bash
# Experiment 13 on a GPU: every arm of the source-dependent sentence verifier. See README.md in this folder.
#   ./run.sh prepare                  build the four data files in $DATA (needs datasets 8 and 9 and real_error_summaries.csv)
#   ./run.sh smoke                    20 steps of the main arm, to check the machine
#   ./run.sh <arm> [seed-or-fold]     one run; skipped if already done
#   ./run.sh queue [priority|all]     runs in the order of README.md
#   ./run.sh baselines | retrieval | reworded | fluent | speed     NLI baselines on the same input; reworded evidence; time and memory
#   ./run.sh aggregate                table of every finished arm -> results/RESULTS.md
# Settings: RELEASED=<released verifier folder>  CLEAN=<clean-data checkpoint CJ_seed42>  GPU=<id>  PYTHON=<python>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; EXP="$HERE/.."; PYTHON="${PYTHON:-python}"
DATA="${DATA:-$HERE/data}"; OUT_ROOT="${OUT_ROOT:-$HERE/outputs}"; mkdir -p "$DATA" "$OUT_ROOT" "$HERE/results"
[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES="$GPU"
SEEDS="${SEEDS:-42 13 7}"; FOLDS="${FOLDS:-0 1 2 3 4}"

train() {   # train <name> <env assignments...>
  local name="$1"; shift; local out="$OUT_ROOT/$name"
  if [ -f "$out/done" ]; then echo "already done: $name"; return 0; fi
  for f in evq_train.csv evq_validation.csv evq_real_pairs.csv real_sent_test.csv; do [ -f "$DATA/$f" ] || { echo "missing $DATA/$f: run ./run.sh prepare, or copy the data bundle there" >&2; exit 2; }; done
  rm -rf "$out"; mkdir -p "$out"; echo "== $name  $(date '+%d %b %H:%M')"
  local rf=(); [ -f "$DATA/real_folds.csv" ] && rf=(REAL_FOLDS="$DATA/real_folds.csv")
  ( cd "$DATA" && env SENT_TEST=1 OUT="$out" ${rf[@]+"${rf[@]}"} "$@" "$PYTHON" "$EXP/train.py" ) > "$out/console.log" 2>&1 || { echo "FAILED: $name (see $out/console.log)" >&2; return 1; }
  [ "${KEEP_MODEL:-0}" = 1 ] || rm -rf "$out/model"; touch "$out/done"
}
released() { echo "${RELEASED:-}"; }
need_released() { [ -n "${RELEASED:-}" ] && [ -e "$RELEASED/config.json" ] || { echo "set RELEASED to the folder of the released verifier (NLI-hebrew-binary-correctness-metric); no config.json found" >&2; exit 2; }; }

arm() {
  local a="$1" x="${2:-42}"
  case "$a" in clean_base*|qwen*|nli_*) ;; *) need_released ;; esac
  case "$a" in
    four_row_keep) train "four_row_keep_seed$x" INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 ;;                                   # the same run with the weights kept, for the reworded-evidence test
    four_row)     train "four_row_seed$x"      INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 ;;                                   # the main method
    two_row)      train "two_row_seed$x"       INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 TWO_ROW=1 ;;                         # ablation: no counterfactual-evidence rows, same items and steps
    two_row_matched) train "two_row_matched_seed$x" INIT="$(released)" SEED="$x" STEPS=4760 EVERY=4760 TWO_ROW=1 ;;                    # the same with more steps, so that the number of training rows equals the four-row run
    evidence_only) train "evidence_only_seed$x" INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 EVIDENCE_ONLY=1 ;;                  # probe: a classifier of the evidence against its edited copy, with no sentence (0.5 on held-out items = the edit leaves no trace)
    two_row_ce)   train "two_row_ce_seed$x" INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 TWO_ROW=1 NO_PAIR_LOSS=1 ;;      # sentence-level training with cross-entropy only: no edited evidence, no margin
    four_row_long) train "four_row_long_seed$x" INIT="$(released)" SEED="$x" STEPS=7500 EVERY=1500 ;;                         # convergence: the whole item list once, evaluated every 1,500 steps
    no_margin)    train "no_margin_seed$x"     INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 NO_PAIR_LOSS=1 ;;                      # ablation: no ranking loss between the rows of an item
    no_unrelated) train "no_unrelated_seed$x"  INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 NO_UNRELATED=1 ;;                      # ablation: no rows with unrelated evidence
    clean_base)   train "clean_base_seed$x"    INIT="${BASE:-dicta-il/neodictabert}" SEED="$x" LR="${LR:-2e-5}" STEPS="${STEPS:-8000}" EVERY=2000 ;;   # start: base encoder
    clean_base_two_row) train "clean_base_two_row_seed$x" INIT="${BASE:-dicta-il/neodictabert}" SEED="$x" LR="${LR:-2e-5}" STEPS="${STEPS:-8000}" EVERY=2000 TWO_ROW=1 ;;
    four_row_fluent) [ -f "$DATA/evq_train_fluent.csv" ] || { echo "no evq_train_fluent.csv: run ./run.sh fluent first" >&2; return 1; }
                  train "four_row_fluent_seed$x" INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 TRAIN_FILE=evq_train_fluent.csv ;;      # the edited evidence repaired to be grammatical by an LLM
    nli_fam_generic|nli_fam_hebrew|nli_fam_both) f="${a#nli_fam_}"
                  train "${a}_seed$x" INIT="${NLI:-ronke21/hebnli-neodictabert}" ENTAIL_INDEX="${NLI_ENTAIL:-0}" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="$f" N_QUADS=400 N_PAIRS=500 ;;      # the family comparison from a start that never saw injected data
    nli_start)    train "nli_start_seed$x"     INIT="${NLI:-ronke21/hebnli-neodictabert}" ENTAIL_INDEX="${NLI_ENTAIL:-0}" SEED="$x" STEPS=3000 EVERY=3000 ;;      # start: a Hebrew NLI model on the same encoder (never saw the benchmark or the real-error articles)
    nli_start_two_row) train "nli_start_two_row_seed$x" INIT="${NLI:-ronke21/hebnli-neodictabert}" ENTAIL_INDEX="${NLI_ENTAIL:-0}" SEED="$x" STEPS=3000 EVERY=3000 TWO_ROW=1 ;;
    clean_cj)     : "${CLEAN:?set CLEAN to the clean-data checkpoint (experiment 8, CJ_seed42)}"
                  train "clean_cj_seed$x"      INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 ;;                                        # start: whole-summary model that never saw the real-error articles
    clean_two_row) : "${CLEAN:?set CLEAN}"; train "clean_two_row_seed$x" INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 TWO_ROW=1 ;;      # the two-row control from the clean start (the main model's own ablation)
    clean_fam_generic|clean_fam_hebrew|clean_fam_both) : "${CLEAN:?set CLEAN}"
                  train "${a}_seed$x" INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="${a#clean_fam_}" N_QUADS=400 N_PAIRS=500 ;;      # the family comparison from the clean start
    clean_without_gender|clean_without_tense|clean_without_root|clean_without_pronoun|clean_without_construct|clean_without_direction|clean_without_connective) : "${CLEAN:?set CLEAN}"      # held-out family: as clean_fam_both, with no training row of the named Hebrew-specific families
                  case "$a" in *gender) h="verb_gender_swap+noun_gender_swap+homographic_gender_errors";; *tense) h="verb_tense_swap";; *root) h="hebrew_root_pattern_confusion";; *pronoun) h="pronoun_reference_errors";; *construct) h="construct_state_confusion";; *direction) h="directional_preposition_swap";; *) h="morphological_connective_confusion";; esac
                  train "${a}_seed$x" INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="without:$h" N_QUADS=400 N_PAIRS=500 ;;
    fx_g2n|fx_g2c|fx_g4n|fx_g4c|fx_h2n|fx_h2c|fx_h4n|fx_h4c) : "${CLEAN:?set CLEAN}"      # experiment 14 factorial: g = generic errors only, h = generic + Hebrew-specific; 2 = two rows, 4 = four rows; c = with word-matching control items, n = without
                  c="${a#fx_}"; case "$c" in g*) f=generic;; *) f=both;; esac; t=0; case "$c" in ?2?) t=1;; esac; k=0; case "$c" in ??c) k=1;; esac
                  train "${a}_seed$x" INIT="${FX_INIT:-$CLEAN}" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="$f" N_QUADS=400 N_PAIRS=500 TWO_ROW="$t" ADD_CONTROLS="$k" ;;
    clean_fam_generic_two_row|clean_fam_hebrew_two_row) : "${CLEAN:?set CLEAN}"; f="${a#clean_fam_}"; f="${f%_two_row}"
                  train "${a}_seed$x" INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="$f" N_QUADS=400 N_PAIRS=500 TWO_ROW=1 ;;      # the 2x2: kind of injected error x edited-evidence rows
    clean_swap|clean_swap_a|clean_swap_b|clean_robust|clean_robust_a|clean_robust_b|clean_robust_wo_*) : "${CLEAN:?set CLEAN}"; t="evq_train_${a#clean_}.csv"; [ -f "$DATA/$t" ] || { echo "no $t: run ./run.sh prepare" >&2; return 1; }
                  train "${a}_seed$x" INIT="$CLEAN" SEED="$x" STEPS=3000 EVERY=3000 TRAIN_FILE="$t" ;;      # four-row training plus same-words items (all kinds; _a and _b: three kinds each, the other three unseen in the test)
    fam_generic|fam_hebrew|fam_both)
                  train "${a}_seed$x"          INIT="$(released)" SEED="$x" STEPS=3000 EVERY=3000 FAMILY_SET="${a#fam_}" N_QUADS=400 N_PAIRS=500 ;;   # same number of distinct items in the three arms
    real_pairs)   train "real_pairs${SEED:+_s$SEED}_fold$x"    INIT="$(released)" SEED="${SEED:-42}" STEPS=4000 EVERY=4000 HOLD_FOLD="$x" REAL_REP=4 ;;
    real_sent)    train "real_sent${SEED:+_s$SEED}_fold$x"     INIT="$(released)" SEED="${SEED:-42}" STEPS=4000 EVERY=4000 HOLD_FOLD="$x" REAL_SENT=3 ;;
    real_both)    train "real_both${SEED:+_s$SEED}_fold$x"     INIT="$(released)" SEED="${SEED:-42}" STEPS=4000 EVERY=4000 HOLD_FOLD="$x" REAL_REP=4 REAL_SENT=3 ;;
    clean_cj_real_pairs) : "${CLEAN:?set CLEAN}"; train "clean_cj_real_pairs_fold$x" INIT="$CLEAN" SEED="${SEED:-42}" STEPS=4000 EVERY=4000 HOLD_FOLD="$x" REAL_REP=4 ;;
    qwen_zero)    train "qwen_zero"            BACKEND=llm DTYPE=bf16 INIT="${QWEN:-Qwen/Qwen3-8B}" EVAL_ONLY=1 ;;                     # the LLM as it is, same input
    qwen_four_row) train "qwen_four_row_seed$x" BACKEND=llm DTYPE=bf16 INIT="${QWEN:-Qwen/Qwen3-8B}" SEED="$x" LR="${LR:-5e-5}" STEPS="${STEPS:-3000}" EVERY=1000 ;;   # four-row training with adapters (untested on a GPU: run smoke_qwen first)
    *) echo "unknown arm: $a" >&2; exit 1 ;;
  esac
}

case "${1:-}" in
  prepare) cd "$DATA"; "$PYTHON" "$EXP/build_evidence_rows.py"; "$PYTHON" "$EXP/build_real_sentence_test.py"; cp "$EXP/../../../thesisdatasets/finetune_datasets/8_real_error_pairs/real_folds.csv" "$DATA/"
    for b in build_real_pairs_articles build_faithful_sentence_test build_single_edit_test build_role_swap_test build_real_new_test build_real_four_row_test build_misleading_overlap_test build_same_words_train; do "$PYTHON" "$EXP/$b.py" || echo "  -> $b failed: its test is skipped by the runs"; done      # extra test files (retrieval, summary level, one wrong word)
    ls -la "$DATA"; "$PYTHON" "$HERE/validate_data.py" "$DATA" "$EXP" ;;
  validate) "$PYTHON" "$HERE/validate_data.py" "$DATA" "$EXP" ;;
  smoke)      need_released; rm -rf "$OUT_ROOT/smoke"; train "smoke" INIT="$(released)" STEPS=20 EVERY=20; rm -f "$OUT_ROOT/smoke/done"; tail -n 2 "$OUT_ROOT/smoke/console.log" ;;
  smoke_qwen) train "smoke_qwen" BACKEND=llm DTYPE=bf16 INIT="${QWEN:-Qwen/Qwen3-8B}" STEPS=20 EVERY=20 LR=5e-5; rm -f "$OUT_ROOT/smoke_qwen/done"; tail -n 2 "$OUT_ROOT/smoke_qwen/console.log" ;;
  queue)
    run() { arm "$@" || echo "  -> continuing with the next run"; }      # one failed run does not stop the queue
    # 1 and 2: the two runs every review asks for
    for s in $SEEDS; do run four_row "$s"; run two_row "$s"; done
    # clean start: from the clean-data checkpoint. (clean_base is not in the queue: in a 1,500-step test the base encoder did not start to learn.)
    if [ -n "${CLEAN:-}" ]; then for s in $SEEDS; do run clean_cj "$s"; run clean_two_row "$s"; done; for s in $SEEDS; do run clean_fam_generic "$s"; run clean_fam_hebrew "$s"; run clean_fam_both "$s"; done
      for s in $SEEDS; do run clean_swap "$s"; run clean_swap_a "$s"; run clean_swap_b "$s"; run clean_robust "$s"; run clean_robust_a "$s"; run clean_robust_b "$s"; run clean_fam_generic_two_row "$s"; run clean_fam_hebrew_two_row "$s"; run clean_without_gender "$s"; run clean_without_tense "$s"; run clean_without_root "$s"; done
    else echo "WARNING: CLEAN is not set, so the clean-start runs (clean_cj) are skipped. Set CLEAN=<folder of verifier_CJ_seed42> to run them."; fi
    for s in $SEEDS; do run two_row_matched "$s"; run two_row_ce "$s"; run no_margin "$s"; run no_unrelated "$s"; done
    for s in $SEEDS; do run nli_start "$s"; run nli_start_two_row "$s"; done
    for s in $SEEDS; do run nli_fam_generic "$s"; run nli_fam_hebrew "$s"; run nli_fam_both "$s"; done
    run four_row_long 42
    run evidence_only 42
    "$0" baselines || echo "  -> baselines failed, continuing"
    # 3: does the Hebrew-specific part of the injected data matter?
    for s in $SEEDS; do run fam_generic "$s"; run fam_hebrew "$s"; run fam_both "$s"; done
    if [ "${2:-priority}" = all ]; then
      for k in $FOLDS; do run real_pairs "$k"; run real_sent "$k"; run real_both "$k"; done
      if [ -n "${CLEAN:-}" ]; then for k in $FOLDS; do run clean_cj_real_pairs "$k"; done; fi
      for s in 13 7; do for k in $FOLDS; do SEED=$s run real_pairs "$k"; done; done        # two more seeds of the runs with real pairs
      "$0" retrieval || echo "  -> retrieval failed, continuing"; "$0" speed || echo "  -> speed failed, continuing"; "$0" reworded || echo "  -> reworded failed, continuing"
      "$0" fluent || echo "  -> fluent failed, continuing"; for s in $SEEDS; do run four_row_fluent "$s"; done
      run qwen_zero; for s in $SEEDS; do run qwen_four_row "$s"; done
    fi
    "$0" aggregate ;;
  baselines)  # existing NLI models on the same evidence and sentence, no training. BASELINES="name=hub_id:index_of_the_entailment_class ..."
    ( cd "$DATA" && "$PYTHON" "$HERE/baselines_same_evidence.py" "$OUT_ROOT" ${BASELINES:-HEntailment=ronke21/HEntailment-neodictabert:0 HebNLI=ronke21/hebnli-neodictabert:0 mDeBERTa-XNLI=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli:0} ) ;;
  reworded)   # the evidence rewritten in other words by an LLM, then the verifier scored on it
    need_released; KEEP_MODEL=1 arm four_row_keep 42
    ( cd "$DATA" && { [ -f evq_validation_reworded.csv ] || "$PYTHON" "$HERE/make_reworded_evidence.py" "${QWEN:-Qwen/Qwen3-8B}"; } && "$PYTHON" "$HERE/score_reworded.py" "Sent=$OUT_ROOT/four_row_keep_seed42/model" "Doc_sentence_input=$RELEASED" ) | tee "$HERE/results/REWORDED.md" ;;
  retrieval)  # the real pairs with other retrieval (dense, hybrid), scored by the four-row verifier and by the start checkpoint
    need_released; KEEP_MODEL=1 arm four_row_keep 42
    ( cd "$DATA" && "$PYTHON" "$HERE/retrieval_variants.py" "${DENSE:-BAAI/bge-m3}" "Sent=$OUT_ROOT/four_row_keep_seed42/model" "Doc_sentence_input=$RELEASED" ) | tee "$HERE/results/RETRIEVAL.md" ;;
  fluent)     ( cd "$DATA" && { [ -f evq_train_fluent.csv ] || "$PYTHON" "$HERE/make_fluent_evidence.py" "${QWEN:-Qwen/Qwen3-8B}"; } ) ;;      # grammatical edited evidence for the four_row_fluent arm
  speed)      need_released; ( cd "$DATA" && "$PYTHON" "$HERE/speed.py" "encoder=$RELEASED" "llm=${QWEN:-Qwen/Qwen3-8B}" ) | tee "$HERE/results/SPEED.md" ;;
  aggregate) "$PYTHON" "$HERE/aggregate_arms.py" "$OUT_ROOT" "$EXP/results/real_pair_reading.json" | tee "$HERE/results/RESULTS${RESULTS_TAG:-}.md"
              "$PYTHON" "$HERE/summary_level.py" "$OUT_ROOT" | tee "$HERE/results/SUMMARY_LEVEL${RESULTS_TAG:-}.md"
              q="$OUT_ROOT/qwen_zero/real_scores_step0.csv"; ( cd "$DATA" && "$PYTHON" "$HERE/scope_and_ensemble.py" "$OUT_ROOT" "$EXP/results/real_pair_reading.json" $([ -f "$q" ] && echo "Qwen3-8B_zero-shot=$q") ) | tee "$HERE/results/SCOPE${RESULTS_TAG:-}.md" ;;      # real pairs by kind of error, and combinations
  "") sed -n 2,9p "$0" ;;
  *) arm "$@" ;;
esac
