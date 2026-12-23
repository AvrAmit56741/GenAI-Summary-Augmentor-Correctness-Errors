# 4. Pairwise-margin training: a faithful summary must score above its own erroneous copy

## Goal

Train the verifier with a loss that compares each faithful summary directly with its copy that has one to four
errors, on the same article, at full size and with three seeds.

## Gap it closes

Reviews: "contrastive or pairwise ranking losses over (A, S+) against (A, S- with one edit) are left untested", so
the title and conclusion may over-generalize a failure of dense cross-entropy training to error injection as a whole.

## Data

`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/train_B2.csv`:
4,000 pairs (1,000 for each of one to four errors) with the faithful original in `original_hypothesis`; 10,000
Natural rows and 1,500 dense negatives used as replay. Held-out: `eval_balanced_heldout.csv` (100 pairs per number
of errors are scored during training; the evaluation uses the whole file).

## Models

| Arm | Starts from | Learning rate | Seeds |
|---|---|---|---|
| `PW` | the released verifier | 1e-5 | 42, 13, 7 |
| `PWbase` (optional) | `dicta-il/neodictabert` | 2e-5 | 42 |

## Design

Script: `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`. Per training pair:

- cross-entropy on (article, faithful) and on (article, erroneous copy);
- margin loss max(0, 2 - (z(faithful) - z(copy))), z = logit(faithful) - logit(unfaithful);
- the faithful summary under the article of another pair, labelled unfaithful (forces use of the article);
- one Natural row, and one dense negative every fourth step (keeps the benchmark skills).

4,000 pairs, 3 epochs, accumulation 4, warm-up 10% then linear decay, gradient clipping 1.0. The run stops at step
400 if the training pairs have not improved. The saved model is the checkpoint with the best paired AUC on the
held-out pairs scored during training, which makes those 400 pairs a selection set: treat the benchmark and the
real-error numbers as the test.

## Requirements

- One GPU with 24 GB or more per run (RTX 4090 or RTX 6000 Ada were used before). Runs are independent, so use one GPU per run.
- The Python environment of the earlier server runs (torch, transformers, datasets, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- The dataset CSV files are not in git. Copy the `thesisdatasets/finetune_datasets/` folders named below to the same path on the server.
- `paper/results/eval/real_error_summaries.csv` is not in git; the evaluation builds it from repository files when it is missing.
- The released verifier as a local folder named `NLI-hebrew-binary-correctness-metric` (the evaluation scripts look for that name).

## Command

```bash
RELEASED=/path/to/NLI-hebrew-binary-correctness-metric GPU=0 ./run.sh PW 42
RELEASED=... GPU=1 ./run.sh PW 13
RELEASED=... GPU=2 ./run.sh PW 7
./run.sh evaluate
```

About 6 hours per run (12,000 steps of about five passes each; an estimate, not measured on the server), plus about
1 hour of evaluation per model.

## Expected results

From the Mac pilot of 23 Dec (600 pairs, 2 epochs, one seed, from the released verifier), held-out pairs where the
copy scores lower by more than 0.05:

| Errors in the copy | Released | Pilot at step 600 of 1,200 |
|---|---|---|
| One | 45% | 65% |
| Two | 60% | 83% |
| Three | 80% | 88% |
| Four | 85% | 98% |

So the paired measure should improve clearly. What is not known is the cost on the benchmark and the effect on real
errors; the pilot's checks were not finished when this file was written (see `docs/experiments.md`).

## How to read the outcome

- Paired detection up, benchmark AUC within 0.01, faithful false alarms at most 5%, and more real errors flagged:
  the positive result the paper lacks.
- Paired detection up, real errors unchanged: the model learns injected single edits and they do not transfer; the
  main finding holds for a contrastive objective too, and the title needs no softening.
- Benchmark or faithful summaries damaged: report the trade-off.

## What to send back

`outputs/verifier_PW*_seed*/training_log.jsonl`, `outputs/train_*.log`, and
`experiments/verifier_retrain_sparse_errors/results/`.
