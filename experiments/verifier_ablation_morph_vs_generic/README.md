# Ablation: Hebrew-specific vs. generic error injection

Status (22 Dec 2026): designed, data built, scripts tested on stand-in scores. **No model trained yet.**

## Why

Three reviews and the advisor ask the same question: does injecting Hebrew-specific (morphological) errors help the
verifier more than injecting generic errors (entities, numbers, negation), on the same model and the same budget?
The paper has no such comparison. The released verifier was trained on all 20 families together.

## Hypotheses, fixed before any run

- **H1 (main):** a verifier trained with Hebrew-specific negatives (A2) flags more summaries with one
  Hebrew-specific error than one trained with the same number of generic negatives (A1).
- **H2:** A1 flags more summaries with one generic error than A2 (each arm is best on its own kind).
- **H3:** the mixed arm (A3) is at least as good as each single arm on the other arm's kind
  (A3 vs. A1 on Hebrew-specific; A3 vs. A2 on generic).

**Measure (amended 23 Dec, before any ablation model had finished training):** each comparison is reported on
two measures, the AUC of the faithful summaries against the group (threshold-free) and the flagged rate at 5% false
alarms. The reason: the evaluation file has 118 faithful summaries, so the 5% threshold rests on about six of them.
Intervals resample articles and set the threshold again in every resample.
A result is reported as supporting a hypothesis only if the 95% interval of the AUC difference excludes zero and the flagged-rate difference has the same sign. If H1
fails, the paper says so: the injected Hebrew-specific families then add no measurable detection over generic ones
at this budget.

## Design

| Run | Negatives in the injected part | Seeds | Rows | Role |
|---|---|---|---|---|
| A1 | 2,416 from the 9 generic families | 42, 13, 7 | 15,857 | generic arm |
| A2 | 2,416 from the 11 Hebrew-specific families | 42, 13, 7 | 15,857 | Hebrew-specific arm |
| A3 | 1,208 + 1,208 | 42, 13, 7 | 15,857 | mixed arm |
| A2b | 1,652 Hebrew-specific without construct state | 42 | 15,093 | sensitivity |
| A1b | 1,652 generic (A1 cut down) | 42 | 15,093 | matched control for A2b |

Everything else is equal across A1–A3: the same 3,441 faithful summaries, the same 10,000 Natural (translated
mFACT) rows, the same validation file, the same hyperparameters, the same number of rows. Only the families of the
negatives differ. Each negative is a reference summary in which **one claim** is replaced by its corrupted version
(one to three families in that claim, all from the arm's group), so the arms train on sparse errors, not on the
dense corruption of the released data.

Choices made in advance:
- Negation is capped at 15% of the generic arm. It is by far the easiest family (86% flagged by the released
  verifier), and without a cap it would be 39% of the generic negatives.
- The budget (2,416) is the number of usable Hebrew-specific one-claim negatives; the generic pool is larger and
  is sampled down to it.
- **A2b and A1b** exist because 35% of construct-state injections replace a word by an unrelated word and 29%
  delete a noun (`paper/results/eval/injection_edit_kind.csv`), so that family's place in the Hebrew-specific arm
  is open to question. They were added on 22 Dec, before any run. They have fewer negatives, so they are compared
  only with each other.
- Seeds were raised from one to three for A1–A3 on 22 Dec, before any run.

## Data

Built by `thesisdatasets/finetune_datasets/5_verifier_ablation_generalization/build_ablation_generalization.py`
(seed 13; see its README and `build_report.txt` for counts per family and source). The CSV files are not in git;
copy them to the server or rebuild them there.

| File | Used as |
|---|---|
| `5_verifier_ablation_generalization/train_A1_generic.csv`, `train_A2_morph.csv`, `train_A3_both.csv`, `train_A2b_morph_no_construct.csv`, `train_A1b_generic_matched.csv` | training |
| `4_verifier_retrain_sparse_errors/validation_sparse.csv` (2,758 rows) | checkpoint selection, same for all runs |
| `1_binary_verifier_RELEASED_041225/test.csv` (2,918 rows) | prediction pass of the training script |
| `4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv` (1,135 rows, 80 articles) | **evaluation** |

Checked: no training file shares an article with the evaluation file; no training file has a pair that is in the
test split or the 4,024-pair benchmark.

The evaluation file holds 118 faithful summaries, 628 with one corrupted claim (251 Hebrew-specific, 174 generic
without negation, 203 negation), 193 with two and 196 with three. Its articles come from the validation split;
40% of the validation articles feed `validation_sparse.csv` and the other 60% are these, so no evaluation article
took part in checkpoint selection.

## Training

`finetune/finetune_binary_verifier.py` is the script that trained the released verifier, with four small changes
(custom model code allowed without a prompt; server address line removed; only the three used columns are read;
on an Apple GPU the allocator cache is released after every batch, which has no effect on CUDA or on results).
`finetune/hyperparameters.args` holds the released settings:

| Setting | Value |
|---|---|
| Model | `dicta-il/neodictabert` |
| Learning rate | 2e-5 |
| Batch | 2, gradient accumulation 8 (effective 16) |
| Epochs | 1 |
| Maximum length | 4,096 tokens |
| Warmup | 500 steps |
| Weight decay | 0.01 |
| Evaluation and checkpoint | every 500 steps; best by validation F1 |

```
cd finetune
./run_finetune.sh priority 1     # A1, A2, A3 with three seeds: 9 trainings
./run_finetune.sh priority 2     # also A2b and A1b: 11 trainings
./run_finetune.sh A2 42          # one run
```

Environment variables: `PYTHON`, `DATA_ROOT`, `OUT_ROOT`, `EXTRA_ARGS`. Finished runs are skipped, so the command
can be restarted. Estimated time: about 2 hours per training on the server (extrapolated from the released run),
about 2.5 hours on the Mac.

On the Mac (48 GB) the released settings run out of memory; use

```
EXTRA_ARGS="--pad_to_max_length False --per_device_train_batch_size 1 --gradient_accumulation_steps 16 --max_seq_length 3072 --report_to none"
```

All arms of one comparison must be trained with the same settings. Do not mix Mac and server models in one table.

## Evaluation

```
cd evaluate
./run_evaluation.sh              # scores every finished model, then builds the tables
BENCH=1 ./run_evaluation.sh      # also scores the 4,024-pair benchmark (secondary)
```

For each model, the threshold is set so that 5% of the faithful summaries in the evaluation file are flagged; the
flagged rate is then measured on each group of corrupted summaries. Measures and planned comparisons are listed in
`evaluate/collect_results.py` and in `results/README.md`. Differences between runs come with a 95% interval from
2,000 bootstrap resamples of articles, with flags averaged over seeds.

Primary measure: flagged rate on summaries with one Hebrew-specific error (n = 251). The benchmark AUC is
secondary: its Injected part is dense corruption, which these models were not trained on.

## Where things are written

| Folder | Content | In git |
|---|---|---|
| `finetune/outputs/verifier_<run>_seed<seed>/` | model, checkpoints, `train.log`, `all_results.json`, `predictions.csv` | no |
| `logs/` | per run: training log, `all_results.json`, `training_info.txt` (copied by the launcher) | yes |
| `results/scores/` | row scores and per-family tables per model | yes |
| `results/ablation_results.csv`, `results/ablation_summary.md` | the result tables | yes |

## Limits

- The corrupted claims were produced by the pipeline and were not checked by a person.
- The evaluation is on injected single-claim errors, not on real LLM errors. A gain here does not show a gain on
  real errors; the real-error and annotation sets are scored separately (`../verifier_retrain_sparse_errors`).
- Group sizes in the evaluation file are modest (251, 174), and five Hebrew-specific families have fewer than 20
  examples, so per-family differences between arms will mostly be inconclusive.
- Construct state is 38% of the Hebrew-specific evaluation examples (95 of 251) and 32% of that arm's training
  negatives, so H1 leans on a family whose injections are often lexical. The A2b/A1b pair and the
  `hebrew_specific_no_construct` measure (n = 156) address this.
- Three seeds give a range, not a variance estimate.
