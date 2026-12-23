# 1. Score the six existing retrained models on real errors and the diagnostic tests

## Goal

Measure the six models of the first retraining (R0, R1, R2 with three seeds, R3) on everything beyond the test split.
They were trained on 23 Dec and have test-split numbers only.

## Gap it closes

Every review since 23 Dec says the claim "retraining on sparser errors did not help" is untested, because R1 to R3
were never scored on real errors, on the corrected pairs or on the source-use tests. A model that loses accuracy on
the dense test split could still be better on real errors.

## Models

Already on the server, from `experiments/verifier_retrain_sparse_errors/finetune/run_finetune.sh`:
`verifier_R0_seed13`, `verifier_R1_seed42`, `verifier_R2_seed42`, `verifier_R2_seed13`, `verifier_R2_seed7`,
`verifier_R3_seed42`. Each folder must hold the model and `all_results.json`. No training.

## Data

- `thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/eval_balanced_heldout.csv` (1,304 rows: 599
  one-error, 200 each of two, three and four errors, 105 faithful; 75 articles; no article shared with any training file of dataset 6).
  Checked: no article of this file is in `train_R1`, `train_R2`, `train_R3` or the released training file.
  Caution on real errors: the released training file, and so the six models' data, contains 74 of the 209 real-error
  articles (128 of the 333 summaries). The evaluation therefore also reports the flagged rate on the other articles
  (`real_flagged_article_not_in_released_training`); use that number when comparing with models of experiments 2 to 5,
  whose data excludes all of them.
- The benchmark (4,024 pairs), the edit-curve and two-source test files, and the 333 real erroneous summaries, all
  read by the scripts in `paper/results/eval/`.

## Design

`run.sh` calls the common evaluation on the folder that holds the six models. Per model: held-out pairs, benchmark
AUC per part, flagged rate by number of edits, two-source AUC, no-article AUC, share of the 333 real erroneous
summaries flagged, false alarms on faithful rewrites.

## Requirements

- One GPU with 24 GB or more per run (RTX 4090 or RTX 6000 Ada were used before). Runs are independent, so use one GPU per run.
- The Python environment of the earlier server runs (torch, transformers, datasets, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- The dataset CSV files are not in git. Copy the `thesisdatasets/finetune_datasets/` folders named below to the same path on the server.
- `paper/results/eval/real_error_summaries.csv` is not in git; the evaluation builds it from repository files when it is missing.
- The released verifier at `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric` (the evaluation scripts load it from there).
- Before the first run: `python ../validate_data.py` must end with `total FAIL lines: 0`.

## Command

```bash
OUT_ROOT=/path/to/first_design/outputs PYTHON=python ./run.sh
```

About 1 hour per model; resumable.

## Expected results

Honest expectation: no model reaches a useful rate on real errors. R2 flagged 36% of faithful test summaries, so its
rate on real errors will probably rise together with its false alarms. The released verifier is the reference:

| Measure | Released |
|---|---|
| Benchmark AUC, Injected / Natural | 0.995 / 0.995 |
| Real erroneous summaries flagged (333) | 7.5% |
| Two-source AUC | 0.56 |
| AUC with no article, Injected | 0.950 |
| One-error copies scored lower by more than 0.05 (150 held-out pairs) | 31% |

## Two rules for reading the results

1. **Real errors are judged at a matched false-alarm rate**, not only at threshold 0.5. A model that distrusts
   everything flags more real errors and more faithful summaries alike: the Mac pilot of experiment 4 went from 7.5%
   to 19.5% at threshold 0.5, and from 18.0% to 18.3% at 5% false alarms. After the evaluation run, for each model,
   `python paper/results/eval/exp_real_errors_matched_fpr.py <model dir> <tag> paper/results/eval/retrain_bench_<run>_seed<seed>.jsonl`.
2. **Paired results are read on the groups without inserted negation** (`all_no_negation`, `k1_no_negation`,
   `hebrew_specific`, `generic`). A summary-only n-gram classifier, which never sees the article, scores the copy below
   its original in 75% of one-error negation pairs, against 6% for the other generic families and 2% for
   Hebrew-specific ones. Negation is 30% of the held-out one-error pairs, so the groups `all` and `k1` overstate use of
   the article.

## How to read the outcome

- A model flags clearly more real errors than the released verifier at the same false-alarm rate (5%): a positive
  result; the paper's "retraining did not help" must change.
- Real-error rate rises only together with false alarms: the model distrusts everything; the paper's claim stands and
  is now measured.
- No change: the claim stands.

## What to send back

`experiments/verifier_retrain_sparse_errors/results/` (scores and the two summary tables).
