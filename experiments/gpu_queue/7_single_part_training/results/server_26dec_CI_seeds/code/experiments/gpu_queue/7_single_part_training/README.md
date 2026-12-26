# 7. Released recipe on one part of the data at a time

## Goal

Train the released recipe on the Hebrew-article rows only (`CI`) and on the translated mFACT rows only (`CN`), and
compare each with the joint model `CJ` of experiment 8 on the source-use tests.

## Gap it closes

Reviews: "training a single classifier jointly on two wildly different distributions (142-word native summaries
against 16-word translated ones) likely induced a domain-routing shortcut: the verifier rejects 99.7% of faithful
Natural summaries given a wrong article and accepts 99.0% of faithful Injected summaries given a wrong article. An
Injected-only training ablation is needed to disentangle this effect."

## Data

`thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/` (build: `build_clean_released_dataset.py`):

| File | Rows | Content |
|---|---|---|
| `train_CI.csv` | 7,767 (4,499 unfaithful, 3,268 faithful; 1,490 articles) | Hebrew-article rows of the released training file |
| `train_CN.csv` | 10,000 (5,000 / 5,000) | translated mFACT rows of the released training file |
| `train_CJ.csv` | 17,767 | both (experiment 8; the control here) |
| `validation_CI.csv` / `validation_CN.csv` | 496 / 1,050 | checkpoint selection, the matching part only |

No training row is on an article of the 333 real erroneous summaries, the benchmark, the released test split or the
held-out pairs of dataset 6.

## Models

| Run | Training rows | Seeds |
|---|---|---|
| `CI` | Hebrew-article rows only | 42, 13, 7 |
| `CN` | translated rows only | 42 |
| `CJ` (from experiment 8) | both | 42, 13, 7 |

## Design

Settings in `../released_recipe/README.md`: the released recipe, 1,140 optimizer steps for every arm. `CN` is close to
the paper's mFACT-He baseline (same data source, different length and warm-up); it is run once, to have the
translated-only model under exactly these settings.

Tests that answer the question (all in the common evaluation, `acceptance_summary.md`):

- Injected AUC with the right article, with another article, with no article;
- share of faithful Injected summaries accepted with another article (released verifier: 99.0%);
- matched source edit (AUC 0.556 for the released verifier);
- the 333 real erroneous summaries at a matched false-alarm rate.

## Requirements

- One GPU with 24 GB or more per run (RTX 4090 or RTX 6000 Ada were used before). Runs are independent, so use one GPU per run.
- The Python environment of the earlier server runs (torch, transformers, datasets, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- The dataset CSV files are not in git. Copy the `thesisdatasets/finetune_datasets/` folders named below to the same path on the server.
- `paper/results/eval/real_error_summaries.csv` is not in git; the evaluation builds it from repository files when it is missing.
- The released verifier at `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric` (the evaluation scripts load it from there).
- Before the first run: `python ../validate_data.py` must end with `total FAIL lines: 0`.

For this experiment the data folders are `1_binary_verifier_RELEASED_041225` (test split) and
`7_verifier_released_recipe_clean`. Run experiment 8's `CJ` seed 42 first or in parallel: it is the control.

## Command

```bash
GPU=0 ../released_recipe/run.sh CI 42      # then 13 and 7
GPU=1 ../released_recipe/run.sh CN 42
../released_recipe/run.sh evaluate         # tables in ../released_recipe/results
```

Time (estimates from token counts; the reproduction R0 took 2 h 33 min for 1,139 steps on the joint file): `CI` about
5 hours, because every row is a long Hebrew article (median 1,547 tokens against 321 for a translated row, so about
twice the tokens of the joint run); `CN` about 1 hour. Plus about 1 hour of evaluation per model.

## Expected results

Not known. Two outcomes are plausible and both are usable:

- `CI` behaves like the joint model on Injected (AUC with another article stays near 0.96): joint training is not the
  cause; the summary-only signal is in the injected data.
- `CI` uses the article more than the joint model (the AUC with another article falls clearly, fewer faithful
  summaries accepted under a wrong article): joint training contributed, and the paper should say so.

`CI` cannot be scored meaningfully on Natural and `CN` on Injected; expect near-chance there (mFACT-He: 0.575 on Injected).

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

Compare `CI` with `CJ` over three seeds each on: Injected AUC with another article, share of faithful Injected
summaries accepted with another article, matched-source AUC. A difference counts only if it has the same sign in all
three seeds and is larger than the spread between seeds of `CJ`. Report `CN` as one run, without a seed spread.
