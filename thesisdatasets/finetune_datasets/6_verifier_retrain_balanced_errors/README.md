# Retraining data, second design: one to four errors in equal numbers

Built on 23 Dec 2026 by `build_balanced_error_dataset.py` (no LLM calls, seed 13). Counts: `build_report.txt`.
CSV files are not in git; run the builder to create them.

**Why.** The first design (`../4_verifier_retrain_sparse_errors`) had 68% one-error rows among its sparse negatives
and no four-error rows. The models trained on it did not learn. Real erroneous summaries carry a median of two errors.

**What an error is here.** One corrupted claim of one error family. A k-error summary is the article's reference
summary with k different claims replaced (k = 1, 2, 3, 4). Nobody checked the corrupted claims by hand.

**Every negative has its own positive.** A sparse negative stores its reference in `original_hypothesis`, and that
reference is a faithful row of the same file (100% in every file). This is what the paired measure uses.

| File | Rows | Content |
|---|---|---|
| `train_B1.csv` | 18,941 | 3,441 faithful, 1,000 each with 1, 2, 3, 4 errors, 1,500 dense, 10,000 Natural. Hebrew-article part 38.5% faithful |
| `train_B2.csv` | 19,941 | B1 + 1,000 wrong-article rows |
| `train_A1_generic.csv` | 15,441 | 3,441 faithful, 500 each with 1-4 errors from generic families only, 10,000 Natural |
| `train_A2_morph.csv` | 15,441 | the same from Hebrew-specific families only |
| `train_A3_both.csv` | 15,441 | the same from both kinds |
| `validation_pairs.csv` | 971 | checkpoint selection: 100 each with 1-4 errors on 49 validation articles, their 71 faithful rows, 200 dense, 300 Natural |
| `eval_balanced_heldout.csv` | 1,344 | evaluation only: 628 one-error, 200 each with 2-4 errors, 116 faithful, on 78 other validation articles |

- Sentence negation is capped at 15% of the claims a file draws from.
- The ablation arms have no dense rows, because dense rows mix all families.
- The same claim can appear in several rows (alone and inside combinations); sparse negatives sit on 375 to 550 of
  the 1,563 training articles, because only 588 articles have usable corrupted claims.
- No training file has a pair in the test split or the benchmark; no evaluation article feeds `validation_pairs.csv`.
  The evaluation articles are the same as in the first design's `eval_sparse_heldout.csv`.
