# 6. Pairwise and token-level training from the base encoder

## Goal

Train the verifier from `dicta-il/neodictabert` (not from the released verifier) with the pairwise margin, with and
without the token-level loss and the faithful replay, next to a cross-entropy control in the same loop and data.

## Gap it closes

- Reviews: the conclusion "error injection does not transfer" rests on one-epoch cross-entropy; "a clean, multi-epoch
  contrastive retraining baseline" is missing.
- Experiments 4 and 5 start from the released verifier, which already scores Injected summaries without the article
  (AUC 0.950 with no article). A reviewer can say their result is a property of that starting point. This experiment
  removes it: no model here has seen the dense training file of the released verifier.
- It is also free of both overlaps: `train_B2.csv` contains no article of the real erroneous summaries, the
  benchmark's Injected part, or the held-out pairs (checked by `../validate_data.py`).

## Data

`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/train_B2.csv`, as in experiment 4:
4,000 pairs (1,000 for each of one to four errors, made from 515 reference summaries), 10,000 Natural rows,
1,500 dense negatives, and for the faithful replay 2,661 faithful rows that are not the original of a pair
(1,295 paraphrases, 1,295 back-translations, 71 references). Checkpoint selection: `validation_pairs.csv`.
`eval_balanced_heldout.csv` is read only by the final evaluation.

## Models

| Arm | Loss terms per training pair | Seeds |
|---|---|---|
| `SCE` | cross-entropy on (article, faithful), (article, copy), (other article, faithful), one Natural row, a dense negative every 4th step | 42, 13, 7 |
| `SPW` | `SCE` + margin max(0, 2 - (z(faithful) - z(copy))) | 42, 13, 7 |
| `SPWF` | `SPW` + cross-entropy on one more faithful summary | 42, 13, 7 |
| `STKPWF` | `SPWF` + token-level loss (which summary tokens are not in the faithful original; edited tokens weighted 5:1) | 42, 13, 7 |
| `CPWF` | two stages: start from `verifier_CJ_seed42` of experiment 8 (released recipe on clean data), then the `SPWF` loss at learning rate 1e-5 | 42, 13, 7 |

`CPWF` is the arm with the best chance: every run that learned sparse errors so far started from a model that
already had the dense skill, and `CJ` is that model without any evaluation article in its data. It needs
`CLEAN_INIT=<path to verifier_CJ_seed42>`, so experiment 8 seed 42 runs first (2.5 hours).

The four arms see the same pairs in the same order for a given seed; only the loss terms differ. `SCE` against the
others isolates the objective. `SPW` against `SPWF` isolates the faithful replay.

## Design

Script: `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py` with `PW_INIT=dicta-il/neodictabert`.
4,000 pairs, 3 epochs (12,000 steps, 3,000 updates of 4 steps), learning rate 2e-5 (the rate of the released run),
warm-up 10% then linear decay, weight decay 0.01, gradient clipping 1.0, inputs truncated at 4,096 tokens.
The from-scratch arms take a dense negative every second step (6,000 over the run; experiments 4 and 5 every fourth),
because the released run needed about 16,000 examples before it had learned the dense task (accuracy 0.82 at step
500, 0.97 at step 1,000).
Every report in the training log also has `faithful_flagged` and `natural_accuracy` on validation rows; they are
logged only and do not choose the model.
The run stops at step 2,000 if the training pairs have not improved (paired AUC +0.03 or share scored lower +0.05).
The saved model is the checkpoint with the best paired AUC on the 400 validation pairs, scored every 1,000 steps.
That rule looks only at the pairs, as in experiments 4 and 5; it does not look at Natural rows or false alarms, so
the benchmark AUC and the false-alarm rate of the saved model must be read from the evaluation, not assumed.

Order of runs (each run is about 6 hours, so start with the gate):

0. `CPWF` seed 42 as soon as `CJ` seed 42 of experiment 8 exists.
1. `SPW` seed 42 alone. If it stops at the gate or its benchmark AUC on Injected is below 0.95, stop and read the log.
2. `SCE`, `SPWF`, `STKPWF` seed 42.
3. Seeds 13 and 7 of all four arms.

## Requirements

- One GPU with 24 GB or more per run (RTX 4090 or RTX 6000 Ada were used before). Runs are independent, so use one GPU per run.
- The Python environment of the earlier server runs (torch, transformers, datasets, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- The dataset CSV files are not in git. Copy the `thesisdatasets/finetune_datasets/` folders named below to the same path on the server.
- `paper/results/eval/real_error_summaries.csv` is not in git; the evaluation builds it from repository files when it is missing.
- The released verifier at `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric` (the evaluation scripts load it from there).
- Before the first run: `python ../validate_data.py` must end with `total FAIL lines: 0`.

For this experiment the data folder is `6_verifier_retrain_balanced_errors`. The released verifier is used only as
the reference row of the result tables, never as a starting point.

## Command

```bash
CLEAN_INIT=../released_recipe/outputs/verifier_CJ_seed42 GPU=3 ./run.sh CPWF 42
GPU=0 ./run.sh SPW 42
GPU=0 ./run.sh SCE 42;  GPU=1 ./run.sh SPWF 42;  GPU=2 ./run.sh STKPWF 42
# then seeds 13 and 7
./run.sh evaluate            # tables in ./results
```

About 6 hours per run (an estimate from the step count, not measured on the server) plus about 1 hour of evaluation
per model: 15 runs, about 105 GPU-hours in total.

## Expected results

Not known; nothing here has been run at full size. What the local evidence suggests:

- From the released verifier, the pairwise pilot (600 pairs) raised the share of held-out copies scored below their
  original from 25% to 49% (pairs without negation). A from-scratch model has less to start from, so `SPW` may land
  lower on the benchmark than the released verifier (0.995): it sees 1,500 dense negatives, the released run saw
  about 4,800 Hebrew-article negatives.
- With plain cross-entropy the base encoder did not learn one-error pairs from 240 pairs (23 Dec). `SCE` tests the
  same thing with 4,000 pairs and three epochs; it may still fail, and that would be a result.
- The pilot's wrong-article term did not make it depend on the article on Injected (AUC with another article 0.949,
  released 0.960). This experiment uses the same term for 12,000 steps from the base encoder; whether that is enough
  is open.
- Result of the local learning gate for this experiment (base encoder, margin loss, small size): `../VALIDATION.md`.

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

- `SPW` or `SPWF` above `SCE` on the paired groups without negation, in all three seeds: the objective matters, not
  only the data. This goes in the paper as the properly trained contrastive baseline.
- Any arm flags clearly more of the 333 real erroneous summaries than the released verifier at the same false-alarm
  rate (5%): a positive result; the title and the conclusion must change.
- No arm does, although the paired measure on injected errors improves: the paper's claim holds with a model that
  was trained from scratch, for three epochs, with a contrastive objective and without the dense training file.
- Without the article (table of acceptance tests): if the Injected AUC of these models stays near the released
  verifier's 0.950, the summary-only signal comes from the injected text itself and not from the dense recipe.
- A run stopped by the gate, or a benchmark AUC on Injected below 0.95: the model did not train properly; report it
  as such and do not read its real-error numbers.
