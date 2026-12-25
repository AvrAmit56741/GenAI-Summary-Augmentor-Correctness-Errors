# 5. Token-level supervision: tell the model which words were edited

## Goal

Add a second training signal that marks the edited words of each erroneous copy, so the summary-level decision is
tied to the words that carry the error and not to the overall look of the summary.

## Gap it closes

Reviews: "token or span-level supervision, which the injection pipeline produces for free through exact edit diffs,
is left untested". Also the advisor's request to show that the model attends to the error tokens.

## Data

The same as experiment 4 (`train_B2.csv`, 4,000 pairs with `original_hypothesis`). Token labels need no new file:
the script tokenizes the copy and the original and marks every copy token that a diff of the two token sequences
reports as replaced or inserted; a deletion marks the token after the gap. Faithful summaries have no marked token.

## Models

| Arm | Losses | Seeds |
|---|---|---|
| `TK` | cross-entropy + token loss | 42, 13, 7 |
| `TKPW` | cross-entropy + token loss + pairwise margin | 42, 13, 7 |

Both start from the released verifier, learning rate 1e-5.

## Design

Same script and schedule as experiment 4, with `PW_TOKEN=1`. A linear head on the encoder's last layer classifies
each summary token as edited or not (cross-entropy, edited tokens weighted 5 to 1), added to the losses of
experiment 4; arm `TK` switches the margin term off (`PW_PAIRWISE=0`). The head is saved as `token_head.pt` and is
used only in training: the saved model is an ordinary sequence classifier, so every evaluation script works unchanged.

Status of the code: smoke-tested on four pairs on a CPU (trains, saves, reloads as a classifier). Not yet run at any
real size, so watch the first 400 steps: the run stops by itself if the training pairs do not improve.

Known limits of the labels: a diff on sub-word tokens can mark a neighbouring token when an edit changes how a word
is split, and an edit that moves words marks both positions.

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
RELEASED=/path/to/NLI-hebrew-binary-correctness-metric GPU=0 ./run.sh TK 42
RELEASED=... GPU=1 ./run.sh TKPW 42
# then seeds 13 and 7 of the better arm, or of both
./run.sh evaluate
```

About 6 hours per run (an estimate), plus about 1 hour of evaluation per model.

## Expected results

Unknown; there is no pilot. Compare with experiment 4: `TKPW` against `PW` shows what the token signal adds to the
pairwise loss, and `TK` against the released verifier shows what it does alone.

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

- `TKPW` above `PW` on one-error pairs and on real errors: token supervision helps; worth a paragraph and a table row.
- No difference from `PW`: the token signal adds nothing beyond the pairwise loss; one sentence in the paper.
- A further check for the positive case, not yet scripted: apply `token_head.pt` to real erroneous summaries and see
  whether the marked tokens are the erroneous words.

## What to send back

`outputs/verifier_TK*_seed*/training_log.jsonl`, `outputs/train_*.log`, and
`experiments/verifier_retrain_sparse_errors/results/`.
