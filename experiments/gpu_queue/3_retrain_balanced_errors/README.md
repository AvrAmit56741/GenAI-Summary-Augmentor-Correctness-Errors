# 3. Retrain the verifier on balanced sparse errors, with a schedule that trains past warm-up

## Goal

Find out whether the first retraining failed because of the idea (sparse errors) or because of the training (one
epoch, 500 warm-up steps of about 1,100, checkpoint chosen by F1).

## Gap it closes

Reviews: "all retraining runs keep the same one-epoch setup and two stopped right after warm-up"; the conclusion
"retraining on sparser errors did not close the gap" rests on under-trained models.

## Data

`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/`:

| File | Rows | Content |
|---|---|---|
| `train_B1.csv` | 18,766 | 10,000 Natural, 3,266 faithful, 1,500 dense negatives, 1,000 copies each with one, two, three and four errors |
| `train_B2.csv` | 19,766 | B1 + 1,000 faithful summaries paired with a wrong article |
| `validation_pairs.csv` | 972 | paired validation |
| `eval_balanced_heldout.csv` | 1,304 | held-out test |

Every sparse negative has its own faithful original in the same file.

## Models

Base encoder `dicta-il/neodictabert`. B1 with seeds 42, 13, 7; B2 with seed 42.

## Design

Settings `experiments/verifier_retrain_sparse_errors/finetune/hyperparameters_v2.args`: 3 epochs, warm-up 10%,
learning rate 2e-5, batch 1 with accumulation 16, no padding to the maximum length, checkpoint by paired AUC on
`validation_pairs.csv`. Stage 1 is B1 seed 42; the other runs are refused until it passes.
The evaluation then runs the full set of tests on each model.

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
./run.sh stage1        # B1 seed 42 + evaluation
./run.sh rest          # B1 seeds 13 and 7, B2 seed 42 + evaluation
```

About 4 hours per run, plus about 1 hour of evaluation per model.

## Expected results

Unknown. Reference points from the Mac on 23 Dec, fine-tuning the released verifier on 240 one-error pairs:
one-error copies scored lower 43% (from 40%), but Natural errors flagged fell from 96.9% to 78.4% and real errors
from 7.5% to 5.1%. So a gain on synthetic pairs does not by itself mean a gain on real errors.

## How to read the outcome

Acceptance criteria (`experiments/verifier_retrain_sparse_errors/README.md`): one-error detection clearly above the
released verifier, benchmark AUC not lower by more than 0.01, false alarms on faithful rewrites at most 5%, and a
higher share of real erroneous summaries flagged.

- All met: a positive result; the paper gains a model that reacts to single errors.
- One-error detection rises and real errors do not: synthetic sparse errors do not transfer either; this
  strengthens the paper's main finding and removes the "under-trained" objection.
- Stage 1 fails: the encoder does not learn sparse errors with cross-entropy; experiments 4 and 5 are the answer.

## What to send back

`experiments/verifier_retrain_sparse_errors/results/` and `finetune/outputs/*/train.log`.
