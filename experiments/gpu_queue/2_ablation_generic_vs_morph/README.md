# 2. Generic-only against Hebrew-specific against both: does morphology-aware injection add anything?

## Goal

Train the same encoder three times on data that differs only in the kind of injected error: generic families (A1),
Hebrew-specific families (A2), both (A3). Three seeds each.

## Gap it closes

Reviews: "the contribution of morphology-aware supervision is not isolated"; the mFACT-He comparison changes size,
domain, length and error density at once. The first attempt (23 Dec) is void: those models stopped at the end of
warm-up and had not learned the edit (`experiments/verifier_ablation_morph_vs_generic/results/failed_run_23dec`).

## Data

`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/`:

| File | Rows | Negatives |
|---|---|---|
| `train_A1_generic.csv` | 15,266 | 2,000 copies with one to four generic errors (500 each) + 5,000 Natural |
| `train_A2_morph.csv` | 15,266 | the same numbers with Hebrew-specific errors |
| `train_A3_both.csv` | 15,266 | the same numbers, both kinds |
| `validation_pairs.csv` | 972 | paired validation, used to pick the checkpoint |
| `eval_balanced_heldout.csv` | 1,304 | held-out test; no shared article with the training files |

All three arms share the same 3,266 faithful and 10,000 Natural rows.

## Models

Base encoder `dicta-il/neodictabert`. Nine runs: A1, A2, A3 with seeds 42, 13 and 7.

## Design

Settings of the second design (`experiments/verifier_ablation_morph_vs_generic/finetune/hyperparameters_v2.args`):
3 epochs, warm-up 10%, learning rate 2e-5, batch 1 with accumulation 16, no padding to the maximum length, evaluation every 250 steps, checkpoint
chosen by paired AUC on the validation pairs.

Two stages. Stage 1 is A2 seed 42 alone; it passes if the share of one-error Hebrew-specific pairs whose copy scores
below its original is at least 0.10 above the released verifier's, and the article explains less than 90% of the
score variance. Start it after stage 1 of experiment 3 has passed, since that run tests the same recipe with more data. The other eight runs are refused until stage 1 has passed, so a design that
does not learn costs one run and not nine.

## Pairwise design (added 23 Dec, night; run this first)

The cross-entropy arms above keep a flaw that was documented for the first design: the training mix is dominated by
easy rows. Each A file has 10,000 Natural rows (66%), 3,266 faithful Hebrew-article rows and only 2,000 sparse
negatives (13%); the failed first design had 63% and 15%. Every run that has been seen to learn sparse errors used
the pairwise loss from the released verifier (pilot of experiment 4: copies scored below their original 25% to 49%).
So the ablation is also defined with that recipe:

| Arm | Pairs (2,000 each, 500 per number of errors) | Starts from | Seeds |
|---|---|---|---|
| `PA1` | `train_A1_generic.csv`: generic families only (499 pairs contain an inserted negation) | released verifier | 42, 13, 7 |
| `PA2` | `train_A2_morph.csv`: Hebrew-specific families only | released verifier | 42, 13, 7 |
| `PA3` | `train_A3_both.csv`: both (617 generic only, 740 Hebrew-specific only, 643 mixed) | released verifier | 42, 13, 7 |

Same script, loss, replay rows (Natural, dense and faithful rows of `train_B2.csv`), learning rate 1e-5, 3 epochs and
selection rule for the three arms; they differ only in which file the pairs come from. The released verifier has seen
both kinds of error in dense form, so the question this design answers is: which kind of sparse pair, added by
pairwise training, improves detection of Hebrew-specific and of generic errors, and of real errors.

```bash
RELEASED=~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric GPU=0 ./run.sh pairwise PA1 42   # PA2, PA3; seeds 13, 7
./run.sh pairwise-evaluate          # tables in ./results, with PA2 minus PA1 and PA3 minus PA1 per family group
```

About 3 hours per run (6,000 steps; an estimate). Read `PA2 minus PA1` on `hebrew_specific` and on `generic`, and the
333 real erroneous summaries at a matched false-alarm rate. H1 (morphology-specific pairs help Hebrew-specific
errors) holds when `PA2 minus PA1` on `hebrew_specific` has an interval above zero in the table.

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
./run.sh stage1        # A2 seed 42, then its evaluation; writes STAGE1_PASSED when it passes
./run.sh rest          # the other eight runs, then evaluation
./run.sh full          # benchmark, edit curve, two-source test, article dependence and real errors for the nine arms (about 1 hour per model)
```

To use several GPUs for the eight runs, start single runs by hand, one per GPU:
`CUDA_VISIBLE_DEVICES=1 ../../verifier_ablation_morph_vs_generic/finetune/run_v2.sh A1 42`, and so on.
About 3 to 4 hours per run.

## Expected results

Unknown, and both outcomes are usable. Known from the Mac gate tests of 23 Dec: the base encoder did not learn
one-error pairs from 240 pairs; this design has 2,000 sparse negatives and three epochs, which is why stage 1 exists.

## Known differences between the arms

The arms cannot be made identical in everything but the kind of error: generic negatives sit more on Knesset text
and Hebrew-specific ones more on Weizmann text, the generic arm's summaries are longer (median 176 words against
156), its edits change more words (4.0 against 3.3 on average), and a summary-only n-gram classifier separates its
negatives a little better (AUC 0.67 against 0.61). The comparison is therefore made on the paired measure (each copy
against its own original on the same article), which these differences do not enter, and negation is reported
separately from the other generic families because it is 30% of the held-out one-error pairs.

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

Compare on the held-out file, split by generic and Hebrew-specific errors, with the seed spread as noise:

- A2 or A3 clearly above A1 on Hebrew-specific errors, and not below it on generic ones: morphology-aware injection
  adds something; the paper can say so with a controlled result.
- No difference beyond the seed spread: the paper must say that morphology-aware injection gave no measurable
  benefit over generic injection.
- Stage 1 fails: report that the encoder does not learn sparse errors with this recipe; go to experiments 4 and 5.

## What to send back

`experiments/verifier_ablation_morph_vs_generic/results/` and `finetune/outputs/*/train.log`.
