# Baseline, ablation and generalization training files (built 2026-12-22)

Built by `build_ablation_generalization.py` (seed 13, no LLM) from the files of
`../4_verifier_retrain_sparse_errors/` and the single corrupted claims of
`../2_article_level_detector_RELEASED_041225/`. Counts: `build_report.txt`. CSV files are git-ignored; rebuild
with the script (run the builder of folder 4 first). Experiment design, launcher and run table:
`experiments/verifier_retrain_sparse_errors/`.

| Run | Train file | Rows | What it answers |
|---|---|---|---|
| M1 | `train_M1_mfact_only.csv` | 10,000 | The mFACT-He baseline: the same encoder trained on the Natural rows alone |
| A1 | `train_A1_generic.csv` | 15,857 | Faithful + 2,416 one-claim negatives from the 9 generic families + Natural |
| A2 | `train_A2_morph.csv` | 15,857 | Same, negatives from the 11 Hebrew-specific families |
| A3 | `train_A3_both.csv` | 15,857 | Same budget, half generic and half Hebrew-specific |
| S_Knesset, S_Weizmann, S_Wikipedia, S_Israel_Hayom | `train_S_<source>.csv` | 16,611–21,221 | `train_R2` without every MAFAT row of that source |
| F_construct_state_confusion, F_hebrew_root_pattern_confusion, F_pronoun_reference_errors, F_verb_tense_swap, F_sentence_negation | `train_F_<family>.csv` | 19,972–21,184 | `train_R2` without every row whose error list contains that family |

Each S and F run has a `validation_...csv` with the same rows removed, so checkpoint selection never sees the
held-out source or family. M1 has `validation_M1_mfact_only.csv` (the 1,050 Natural validation rows). A1–A3 use
`validation_sparse.csv`.

## Choices fixed before any run

- **Ablation budget:** 2,416 negatives per arm, the number of usable Hebrew-specific one-claim negatives. A
  negative is a reference summary with one corrupted claim whose families (at most three) all belong to the arm.
  Negation is capped at 15% of the generic arm. Faithful and Natural rows are identical in the three arms.
- **Key comparison:** A1 against A3 (same size; does adding Hebrew-specific errors help?), and A2 against A3.
- **Held-out families:** the four Hebrew-specific families with the most evaluation examples, plus negation as a
  generic control.
- **Evaluation:** `paper/results/eval/exp_sparse_eval.py` on
  `../4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv` (A and S runs) and on
  `eval_sparse_all_validation_docs.csv` (F runs: the held-out family's rows), plus the benchmark.

## Limits

- The ablation uses sparse negatives (one corrupted claim), not the dense negatives of the released model,
  because the dense negatives mix generic and Hebrew-specific families in one summary and cannot be separated.
- F runs lose most dense negatives (a dense negative has a median of seven families), so they differ from R2 in
  more than the held-out family: 474–916 dense rows remain of 1,500.
- S and F files are not size-matched to R2.
- M1 is the mFACT-only model at our Natural budget (10,000 rows), not a model trained on all of mFACT.

## Added 22 Dec, before any ablation run: A2b

`train_A2b_morph_no_construct.csv` (15,093 rows) repeats A2 without construct-state confusion. Reason: 35% of that
family's injections replace a word by an unrelated word inside an intact construct and 29% delete a noun
(`paper/results/eval/injection_edit_kind.csv`), so its place in the morphological arm is open to question. A1, A2
and A3 are unchanged (checked by checksum) and remain the main comparison. Limit: without construct state only
1,652 one-claim negatives exist, against 2,416 in the other arms, so A2b has 32% fewer negatives and is a
sensitivity analysis, not a matched arm.

`train_A1b_generic_matched.csv` (15,093 rows, added the same day) is A1 cut to 1,652 negatives, the matched control for A2b.
The ablation's design, launcher and evaluation are in `experiments/verifier_ablation_morph_vs_generic/`.
