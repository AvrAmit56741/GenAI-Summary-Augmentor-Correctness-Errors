# 8. Released recipe on clean data, three seeds

## Goal

Retrain the released recipe on its own training data with every evaluation article removed, three times with
different seeds, and report the paper's headline numbers with a spread over seeds.

## Gap it closes

- The released verifier's training file contains 74 of the 209 articles of the real erroneous summaries (128 of the
  333 summaries), 6 articles of the benchmark's Injected part (34 pairs) and 3 articles of its own test split.
  Reviews ask for all main numbers on a leak-free split.
- Every headline number comes from one training run (the reproduction R0 is one more seed, on the same data).
- It is the control of experiment 7.

## Data

`thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/train_CJ.csv`: the released training file minus
471 rows (2.6%): 453 rows on 74 real-error articles, 18 rows on 6 benchmark articles, 6 rows on 3 test-split
articles (some rows fall in two groups). 17,767 rows remain (7,767 Hebrew-article, 10,000 translated).
`validation_CJ.csv`: 1,546 rows; articles of the evaluation sets and of the training file removed.
Build: `python thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/build_clean_released_dataset.py`.

## Models

| Run | Seeds |
|---|---|
| `CJ` | 42, 13, 7 |

## Design

Settings in `../released_recipe/README.md`: the released recipe with 1,140 optimizer steps (the released run had
1,139). The evaluation is the common one: held-out pairs, benchmark,
edit curve, matched-source test, article dependence, the 333 real erroneous summaries.

## Requirements

- One GPU with 24 GB or more per run (RTX 4090 or RTX 6000 Ada were used before). Runs are independent, so use one GPU per run.
- The Python environment of the earlier server runs (torch, transformers, datasets, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- The dataset CSV files are not in git. Copy the `thesisdatasets/finetune_datasets/` folders named below to the same path on the server.
- `paper/results/eval/real_error_summaries.csv` is not in git; the evaluation builds it from repository files when it is missing.
- The released verifier at `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric` (the evaluation scripts load it from there).
- Before the first run: `python ../validate_data.py` must end with `total FAIL lines: 0`.

For this experiment the data folders are `1_binary_verifier_RELEASED_041225` (test split) and
`7_verifier_released_recipe_clean`.

## Command

```bash
GPU=0 ../released_recipe/run.sh CJ 42;  GPU=1 ../released_recipe/run.sh CJ 13;  GPU=2 ../released_recipe/run.sh CJ 7
../released_recipe/run.sh evaluate         # tables in ../released_recipe/results
```

About 2.5 hours per run plus about 1 hour of evaluation per model.

## Expected results

Close to the released verifier, because only 2.6% of the rows are removed: benchmark AUC about 0.995 on both parts,
Injected AUC without the article about 0.95, about 5 to 10% of the 333 real erroneous summaries flagged at threshold
0.5. The released verifier flags 4.7% of the 128 real erroneous summaries whose article it saw in training and 9.3%
of the other 205, so removing the articles is not expected to lower the rate.

## Two rules for reading the results

1. **Real errors are judged at a matched false-alarm rate**, not only at threshold 0.5. A model that distrusts
   everything flags more real errors and more faithful summaries alike: the Mac pilot of experiment 4 went from 7.5%
   to 19.5% at threshold 0.5, and from 18.0% to 18.3% at 5% false alarms. After the evaluation run, for each model,
   `python paper/results/eval/exp_real_errors_matched_fpr.py <model dir> <tag> paper/results/eval/retrain_bench_<run>_seed<seed>.jsonl`.
2. **Paired results are read on the groups without inserted negation** (`all_no_negation`, `k1_no_negation`,
   `hebrew_specific`, `generic`). A summary-only n-gram classifier, which never sees the article, scores the copy below
   its original in 75% of one-error negation pairs, against 6% for the other generic families and 2% for
   Hebrew-specific ones.

## How to read the outcome

- The three seeds agree with the released verifier within their spread: the paper reports the mean and the range of
  the three clean runs next to the released numbers, and the overlap and one-seed objections are closed.
- The clean runs differ clearly from the released verifier on a headline number (more than the spread between the
  three seeds): that number in the paper depended on the overlap or on the seed, and must be replaced by the clean one.
- Seeds disagree with each other by more than 0.02 AUC on the benchmark: the recipe is unstable; report the range.
