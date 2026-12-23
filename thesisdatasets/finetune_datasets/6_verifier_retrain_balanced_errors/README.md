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
| `train_B1.csv` | 18,766 | 3,266 faithful, 1,000 each with 1, 2, 3, 4 errors, 1,500 dense, 10,000 Natural. Hebrew-article part 37.3% faithful |
| `train_B2.csv` | 19,766 | B1 + 1,000 wrong-article rows |
| `train_A1_generic.csv` | 15,266 | 3,266 faithful, 500 each with 1-4 errors from generic families only, 10,000 Natural |
| `train_A2_morph.csv` | 15,266 | the same from Hebrew-specific families only |
| `train_A3_both.csv` | 15,266 | the same from both kinds |
| `validation_pairs.csv` | 972 | checkpoint selection: 100 each with 1-4 errors on 46 validation articles, their 72 faithful rows, 200 dense, 300 Natural |
| `eval_balanced_heldout.csv` | 1,304 | evaluation only: 599 one-error, 200 each with 2-4 errors, 105 faithful, on 75 other validation articles |

- Sentence negation is capped at 15% of the claims a file draws from.
- The ablation arms have no dense rows, because dense rows mix all families.
- The same claim can appear in several rows (alone and inside combinations); sparse negatives sit on 375 to 550 of
  the 1,563 training articles, because only 588 articles have usable corrupted claims.
- No training file has a pair in the test split or the benchmark; no evaluation article feeds `validation_pairs.csv`.
  The evaluation articles are the same as in the first design's `eval_sparse_heldout.csv`.

## Rebuilt on 23 Dec 2026 (evening), after the checks of `experiments/gpu_queue/validate_data.py`

Three changes to the builder, then a rebuild (the numbers above are the new ones):

1. **No article of the real erroneous summaries.** 74 articles (59 by exact text; 74 when whitespace differences are ignored) of the 333 real erroneous LLM summaries
   (`paper/results/eval/real_error_summaries.csv`) are training articles of the released verifier and were in every
   training file here (457 rows of `train_B2.csv`). They are now excluded from every file, so the share of real
   erroneous summaries that a new model flags is measured on unseen articles.
2. **Dense validation rows moved off the held-out articles.** 103 of the 200 dense rows of `validation_pairs.csv` were
   on 62 articles of `eval_balanced_heldout.csv`. The paired rows were never shared. Now no article is shared.
3. **No training article in the validation file** (3 were shared through dense rows).

`validate_data.py` now reports no failure: labels agree with the construction, every copy has its original in the same
file, the number of changed words grows with the number of errors (median 1, 2, 4, 5), the three ablation arms share
their faithful and Natural rows, and no file shares an article with the held-out file, the benchmark, the released
test split or the real erroneous summaries.

Known differences between the ablation arms that remain (they come from where each kind of error can be injected):
generic negatives sit more on Knesset text and Hebrew-specific ones more on Weizmann text; the generic arm's
summaries are longer (median 176 words against 156) and its edits change more words (4.0 against 3.3 on average); and
a summary-only n-gram classifier separates the generic arm's negatives a little better (AUC 0.67 against 0.61 on the
held-out file). Compare the arms on the paired measure, which is not affected by the article or the source.
