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
Natural rows and 1,500 dense negatives used as replay. Pairs scored during training and used to pick the saved
checkpoint: `validation_pairs.csv` (100 per number of errors). `eval_balanced_heldout.csv` is read only by the
final evaluation.

## Models

| Arm | Starts from | Learning rate | Seeds |
|---|---|---|---|
| `PW` | the released verifier | 1e-5 | 42 (then 13, 7 if it beats `PWF` on any measure) |
| `PWF` | the released verifier; `PW` plus one more faithful summary per step | 1e-5 | 42, 13, 7 |
| `PWbase` (optional; experiment 6 runs it in full) | `dicta-il/neodictabert` | 2e-5 | 42 |

Run `PWF` first: it is the primary arm. In `PW` each step has 1.5 faithful examples against 2.75 unfaithful ones
(faithful summary, half a Natural row; against the erroneous copy, the summary under a wrong article, half a
Natural row and a quarter of a dense negative), which pushes every score down. `PWF` has 2.5 against 2.75.

`PWF` exists because the pilot of `PW` flagged 6.1% of the benchmark's faithful summaries (released verifier: 0.5%;
references 8.6%, paraphrases 5.6%, back-translations 4.2%), and at the same false-alarm rate it flagged no more real
errors than the released verifier. Each step of `PWF` adds cross-entropy on one faithful summary that is not the
original of a training pair (2,661 rows: 1,295 paraphrases, 1,295 back-translations, 71 references).

## Design

Script: `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`. Per training pair:

- cross-entropy on (article, faithful) and on (article, erroneous copy);
- margin loss max(0, 2 - (z(faithful) - z(copy))), z = logit(faithful) - logit(unfaithful);
- the faithful summary under the article of another pair, labelled unfaithful (forces use of the article);
- one Natural row, and one dense negative every fourth step (keeps the benchmark skills).

4,000 pairs, 3 epochs, accumulation 4, warm-up 10% then linear decay, gradient clipping 1.0. The run stops at step
400 if the training pairs have not improved. The saved model is the checkpoint with the best paired AUC on the
400 validation pairs (scored every 1,000 steps). Inputs are truncated at 4,096 tokens, as in the released verifier.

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
RELEASED=/path/to/NLI-hebrew-binary-correctness-metric GPU=0 ./run.sh PW 42
RELEASED=... GPU=1 ./run.sh PW 13
RELEASED=... GPU=2 ./run.sh PW 7
RELEASED=... GPU=3 ./run.sh PWF 42      # then seeds 13 and 7
./run.sh evaluate
```

About 6 hours per run (12,000 steps of about five passes each; an estimate, not measured on the server), plus about
1 hour of evaluation per model.

## Expected results

From the Mac pilot of 23 Dec (600 pairs, 2 epochs, one seed, from the released verifier; full table in `../VALIDATION.md`):

| Measure | Released | Pilot |
|---|---|---|
| Copy scored below its original, one / two / three / four errors | 31 / 53 / 71 / 78% | 52 / 75 / 86 / 94% |
| Benchmark AUC, Injected / Natural | 0.995 / 0.995 | 0.997 / 0.994 |
| Real erroneous summaries flagged (333) | 7.5% | 19.5% |
| Faithful summaries flagged, Injected / held-out | 0.5% / 0% | 6.1% / 9.5% |
| Two-source test AUC | 0.556 | 0.593 |

So expect: clearly better detection of sparse errors, the benchmark AUC kept, more real errors flagged, and more
false alarms on faithful summaries. The open questions are whether the full-size run keeps the gain with fewer false
alarms, and whether the gain on real errors holds on articles the model never saw (the pilot's training data still
contained 74 real-error articles; the rebuilt data does not).

At a matched false-alarm rate the pilot's gain on real errors mostly disappears (5% false alarms: released 18.0%,
pilot 18.3%; on human references 11.1% and 15.0%). After the evaluation, run for each model
`python paper/results/eval/exp_real_errors_matched_fpr.py <model dir> <tag> paper/results/eval/retrain_bench_<run>_seed<seed>.jsonl` and judge the
real-error result on that table.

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

- Paired detection up, benchmark AUC within 0.01, faithful false alarms at most 5%, and more real errors flagged:
  the positive result the paper lacks.
- Paired detection up, real errors unchanged: the model learns injected single edits and they do not transfer; the
  main finding holds for a contrastive objective too, and the title needs no softening.
- Benchmark or faithful summaries damaged: report the trade-off.

## What to send back

`outputs/verifier_PW*_seed*/training_log.jsonl`, `outputs/train_*.log`, and
`experiments/verifier_retrain_sparse_errors/results/`.
